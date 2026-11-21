"""CPU Mesa rendering of the bound USD visual links at recorded world poses."""

import json
import os
from contextlib import contextmanager
from ctypes import byref, c_void_p
from itertools import product
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 960, 540
VIEWPORT = HEIGHT - 86
FOV_TAN = np.tan(np.deg2rad(34) / 2)

VERTEX = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 base;
uniform mat4 model;
uniform mat4 view_projection;
out vec3 p, n, c;
void main() {
    vec4 world = model * vec4(position,1.0);
    p = world.xyz;
    n = mat3(model) * normal;
    c = base;
    gl_Position = view_projection * world;
}
"""

FRAGMENT = """#version 330 core
in vec3 p, n, c;
uniform vec3 eye;
uniform vec2 center;
uniform int floor_layer;
out vec4 frag;
float grid(vec2 xy, float step) {
    vec2 q = xy / step;
    vec2 d = abs(fract(q - 0.5) - 0.5) / max(fwidth(q),vec2(0.0001));
    return 1.0 - min(min(d.x,d.y),1.0);
}
void main() {
    if (floor_layer == 1) {
        vec3 rgb = vec3(0.905,0.931,0.956);
        float distance_to_robot = length(p.xy-center);
        float visible = 1.0-smoothstep(0.8,2.0,distance_to_robot);
        rgb -= visible * (0.065*grid(p.xy,0.05)+0.065*grid(p.xy,0.20));
        rgb -= 0.15*exp(-12.0*distance_to_robot*distance_to_robot);
        frag = vec4(rgb,1.0);
    } else {
        vec3 N = normalize(n);
        vec3 L = normalize(vec3(-0.55, -0.28, 1.0));
        vec3 V = normalize(eye-p);
        float key = max(dot(N,L),0.0);
        float fill = max(dot(N,normalize(vec3(0.65,0.55,0.5))),0.0);
        float spec = pow(max(dot(N,normalize(L+V)),0.0),28.0);
        vec3 rgb = c*(0.38+0.56*key+0.17*fill)+vec3(0.018+0.095*spec);
        frag = vec4(pow(clamp(rgb,0.0,1.0),vec3(1.0/2.2)),1.0);
    }
}
"""


@contextmanager
def _context():
    # This module is used by the offline CLI, before importing any GL runtime.
    os.environ.update(
        PYOPENGL_PLATFORM="egl", EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1"
    )
    os.environ.setdefault("LP_NUM_THREADS", "2")
    # GLVND may pick the NVIDIA vendor even when Mesa's software flag is set.
    for root in (Path("/etc/glvnd/egl_vendor.d"), Path("/usr/share/glvnd/egl_vendor.d")):
        vendors = [
            p
            for p in sorted(root.glob("*.json"))
            if "libEGL_mesa" in json.loads(p.read_text()).get("ICD", {}).get("library_path", "")
        ]
        if vendors:
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(vendors[0])
            break
    else:
        raise ValueError("Install Mesa EGL (GLVND vendor manifest not found)")
    try:
        from OpenGL import EGL, GL
        from OpenGL.GL import shaders
    except ImportError as exc:
        raise ValueError("Install the video extra and Mesa EGL for CPU recording") from exc

    def attrs(*values):
        return (EGL.EGLint * len(values))(*values)

    display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    EGL.eglInitialize(display, EGL.EGLint(), EGL.EGLint())
    surface, context = EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT
    try:
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        config, count = (EGL.EGLConfig * 1)(), EGL.EGLint()
        EGL.eglChooseConfig(
            display,
            attrs(
                EGL.EGL_SURFACE_TYPE,
                EGL.EGL_PBUFFER_BIT,
                EGL.EGL_RENDERABLE_TYPE,
                EGL.EGL_OPENGL_BIT,
                EGL.EGL_RED_SIZE,
                8,
                EGL.EGL_GREEN_SIZE,
                8,
                EGL.EGL_BLUE_SIZE,
                8,
                EGL.EGL_DEPTH_SIZE,
                24,
                EGL.EGL_NONE,
            ),
            config,
            1,
            byref(count),
        )
        if not count.value:
            raise ValueError("Mesa EGL did not provide an offscreen RGB/depth surface")
        surface = EGL.eglCreatePbufferSurface(
            display, config[0], attrs(EGL.EGL_WIDTH, WIDTH, EGL.EGL_HEIGHT, VIEWPORT, EGL.EGL_NONE)
        )
        context = EGL.eglCreateContext(display, config[0], EGL.EGL_NO_CONTEXT, attrs(EGL.EGL_NONE))
        EGL.eglMakeCurrent(display, surface, surface, context)
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        if not any(name in renderer.lower() for name in ("llvmpipe", "softpipe", "swrast")):
            raise ValueError("Offline recording requires a CPU Mesa renderer, got " + renderer)
        yield GL, shaders, renderer
    finally:
        EGL.eglMakeCurrent(display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
        if context != EGL.EGL_NO_CONTEXT:
            EGL.eglDestroyContext(display, context)
        if surface != EGL.EGL_NO_SURFACE:
            EGL.eglDestroySurface(display, surface)
        EGL.eglTerminate(display)


def _upload(gl, vertices, normals, colors):
    array = np.ascontiguousarray(np.column_stack((vertices, normals, colors)), dtype=np.float32)
    vao, vbo = gl.glGenVertexArrays(1), gl.glGenBuffers(1)
    gl.glBindVertexArray(vao)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
    gl.glBufferData(gl.GL_ARRAY_BUFFER, array.nbytes, array, gl.GL_STATIC_DRAW)
    for i in range(3):
        gl.glEnableVertexAttribArray(i)
        gl.glVertexAttribPointer(i, 3, gl.GL_FLOAT, False, 36, c_void_p(12 * i))
    return vao, len(vertices)


def _mesh_data(asset, body_names):
    try:
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    except ImportError as exc:
        raise ValueError("Install the video extra to read the original USD") from exc
    stage = Usd.Stage.Open(asset)
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("Expected an original meter-scale USD")
    by_name = {name: i for i, name in enumerate(body_names)}
    cache = UsdGeom.XformCache()

    def color(prim, default):
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if material:
            shader = UsdShade.Shader(material.GetPrim().GetChild("PreviewSurface"))
            if shader:
                value = shader.GetInput("diffuseColor").Get()
                if value is not None:
                    return np.asarray(value, dtype=float)
        return default

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputePurpose() == UsdGeom.Tokens.guide or (
            imageable.ComputeVisibility() == UsdGeom.Tokens.invisible
        ):
            continue
        body = prim.GetParent()
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            continue
        name = body.GetName()
        if name not in by_name:
            raise ValueError("Missing recorded USD visual link: " + name)
        mesh = UsdGeom.Mesh(prim)
        if any(n != 3 for n in mesh.GetFaceVertexCountsAttr().Get()):
            raise ValueError("Recorded USD visuals must use triangulated rigid meshes")
        ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.intp)
        matrix = np.asarray(
            cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse()
        )
        vertices = np.asarray(mesh.GetPointsAttr().Get())[ids] @ matrix[:3, :3] + matrix[3, :3]
        raw_normals = mesh.GetNormalsAttr().Get()
        if (
            mesh.GetNormalsInterpolation() == UsdGeom.Tokens.vertex
            and raw_normals is not None
            and len(raw_normals)
        ):
            normals = np.asarray(raw_normals)[ids] @ np.linalg.inv(matrix[:3, :3]).T
        else:
            face = vertices.reshape(-1, 3, 3)
            normals = np.repeat(
                np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]), 3, axis=0
            )
        default = np.array([0.16, 0.22, 0.29])
        fill = color(prim, default)
        colors = np.broadcast_to(fill, vertices.shape).copy().reshape(-1, 3, 3)
        for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            colors[np.asarray(subset.GetIndicesAttr().Get(), dtype=np.intp)] = color(
                subset.GetPrim(), fill
            )
        yield by_name[name], vertices, normals, colors.reshape(-1, 3)


def _box_mesh(center, size):
    corners = (
        np.asarray([(a, b, c) for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)])
        * size
        + center
    )
    faces = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    p = np.array([corners[[a, b, c, a, c, d]] for a, b, c, d in faces])
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return p.reshape(-1, 3), np.repeat(n, 6, axis=0), np.tile([0.23, 0.40, 0.46], (36, 1))


def _normalize(x):
    return x / np.linalg.norm(x)


def _camera(eye, target, near, far):
    forward = _normalize(target - eye)
    right = _normalize(np.cross(forward, [0, 0, 1]))
    view = np.eye(4)
    view[:3, :3] = np.array([right, np.cross(right, forward), -forward])
    view[:3, 3] = -view[:3, :3] @ eye
    s = 1 / FOV_TAN
    projection = np.array(
        [
            [s * VIEWPORT / WIDTH, 0, 0, 0],
            [0, s, 0, 0],
            [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
            [0, 0, -1, 0],
        ]
    )
    return projection @ view


def _rotations_and_positions(pose, ticks):
    from scipy.spatial.transform import Rotation, Slerp

    source = pose["ticks"].astype(float)
    right = np.searchsorted(source, ticks, side="right").clip(1, len(source) - 1)
    left = right - 1
    mix = ((ticks - source[left]) / (source[right] - source[left]))[:, None, None]
    raw = pose["body_position_m"]
    pos = (1 - mix) * raw[left] + mix * raw[right]
    matrices = np.stack(
        [
            Slerp(source, Rotation.from_quat(col))(ticks).as_matrix()
            for col in pose["body_quaternion_xyzw"].transpose(1, 0, 2)
        ],
        axis=1,
    )
    observed = np.searchsorted(source, ticks, side="right").clip(1, len(source)) - 1
    return pos, matrices, observed


def _overlay(img, spec, pose, tick, observed, speed, final, fonts):
    from PIL import ImageDraw

    title, small = fonts
    d = ImageDraw.Draw(img)
    update = spec.get("checkpoint_update")
    text = spec["task"].upper() if update is None else f"{spec['task'].upper()}  |  u{update}"
    d.text((22, 11), text, font=title, fill="#142838")
    d.text(
        (WIDTH - 22, 15),
        f"{speed:g}x speed   |   recorded poses",
        font=small,
        fill="#405A70",
        anchor="ra",
    )
    seconds = (tick - pose["ticks"][0]) * spec["physics_dt_s"]
    label = f"Sim {seconds:.3f} s"
    if "C_phase" in pose and spec["task"] == "jump":
        phases = (
            "IDLE",
            "CROUCH",
            "PUSH",
            "FLIGHT",
            "LAND",
            "SETTLE",
            "CONFIRM",
            "COOLDOWN",
            "FAULT",
            "BALANCE",
        )
        phase = int(pose["C_phase"][observed])
        label += f"    |    {phases[phase] if 0 <= phase < len(phases) else phase}"
    if final:
        end = spec.get("terminal") or {}
        if end.get("success"):
            label += "    |    Complete"
        elif end.get("failure_kind"):
            label += f"    |    {end['failure_kind']}"
        elif end.get("course_success"):
            label += "    |    Lesson passed"
        else:
            label += "    |    End of recording"
    d.text((22, HEIGHT - 25), label, font=small, fill="#142838")
    if "clearance_m" in pose:
        gap = 1000 * pose["clearance_m"][observed].min()
        d.text(
            (WIDTH - 22, HEIGHT - 25),
            f"Wheel clearance {gap:+.1f} mm",
            font=small,
            fill="#405A70",
            anchor="ra",
        )


def _framing(names, root, pos, rotation, mesh_bounds, ground, camera):
    up = np.array([0, 0, 1])
    side = np.array([1.0, 0.0, 0.0])
    if "left_wheel" in names and "right_wheel" in names:
        axle = pos[0, names.index("left_wheel")] - pos[0, names.index("right_wheel")]
        if np.linalg.norm(axle[:2]) > 0.01:
            side = _normalize(np.r_[axle[:2], 0.0])
    direction = _normalize(0.63 * side + 0.69 * np.cross(side, up) + 0.24 * up)
    right = _normalize(np.cross(up, direction))
    vertical = np.cross(direction, right)
    corners = [
        np.einsum("tij,kj->tki", rotation[:, i], bounds) + pos[:, i, None, :]
        for i, bounds in mesh_bounds
    ]
    points = np.concatenate(corners, axis=1)
    lo, hi = points.min(axis=(0, 1)), points.max(axis=(0, 1))
    lo[2] = min(ground, lo[2])
    center = (lo + hi) * 0.5
    targets = np.broadcast_to(center, root.shape).copy()
    if camera == "follow":
        targets[:, :2] = root[:, :2]
    relative = points - targets[:, None, :]
    # Solve perspective framing from the visible rigid mesh bounds across the clip.
    normalized = np.maximum(
        np.abs(relative @ right) * VIEWPORT / WIDTH, np.abs(relative @ vertical)
    )
    distance = max(1.1, float((relative @ direction + normalized / (0.86 * FOV_TAN)).max()) + 0.02)
    return targets, direction, distance


@contextmanager
def render(spec, pose, ticks, *, camera, speed):
    """Yield encoded RGB frames, without changing or advancing any simulator."""
    from PIL import Image, ImageFont

    pos, rotation, observed = _rotations_and_positions(pose, ticks)
    names = pose["body_names"].tolist()
    root = pos[:, names.index(spec["root_body"])]
    ground_z = spec["ground_z_m"]
    fonts = (ImageFont.load_default(size=24), ImageFont.load_default(size=15))
    with _context() as (gl, shaders, renderer):
        program = shaders.compileProgram(
            shaders.compileShader(VERTEX, gl.GL_VERTEX_SHADER),
            shaders.compileShader(FRAGMENT, gl.GL_FRAGMENT_SHADER),
        )
        gl.glUseProgram(program)
        uniforms = {
            name: gl.glGetUniformLocation(program, name)
            for name in ("model", "view_projection", "floor_layer", "eye", "center")
        }
        gl.glViewport(0, 0, WIDTH, VIEWPORT)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glClearColor(0.905, 0.931, 0.956, 1)
        rig, bounds = [], []
        for i, p, n, c in _mesh_data(spec["original_usd"]["path"], names):
            rig.append((i, _upload(gl, p, n, c)))
            bounds.append(
                (i, np.array(list(product(*zip(p.min(axis=0), p.max(axis=0), strict=True)))))
            )
        if not rig:
            raise ValueError("USD has no visible rigid-link meshes for the bound poses")
        targets, direction, distance = _framing(
            names, root, pos, rotation, bounds, ground_z, camera
        )
        span = max(20, 2 * distance, np.ptp(targets[:, :2], axis=0).max() + 10)
        floor = np.asarray([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) * span
        floor = np.column_stack((floor + targets[0, :2], np.full(6, ground_z)))
        ground = _upload(gl, floor, [[0, 0, 1]] * 6, [[1, 1, 1]] * 6)
        boxes = [
            _upload(gl, *_box_mesh(b["center_m"], b["size_m"])) for b in spec.get("scene_boxes", [])
        ]
        identity = np.eye(4)

        def matrix(name, value):
            gl.glUniformMatrix4fv(
                uniforms[name], 1, gl.GL_TRUE, np.asarray(value, dtype=np.float32)
            )

        def draw(mesh, transform):
            matrix("model", transform)
            gl.glBindVertexArray(mesh[0])
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, mesh[1])

        def stream():
            for i, tick in enumerate(ticks):
                target = targets[i]
                eye = target + direction * distance
                gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
                matrix("view_projection", _camera(eye, target, 0.02, max(50, 3 * distance)))
                gl.glUniform3f(uniforms["eye"], *eye)
                gl.glUniform2f(uniforms["center"], *root[i, :2])
                gl.glUniform1i(uniforms["floor_layer"], 1)
                draw(ground, identity)
                gl.glUniform1i(uniforms["floor_layer"], 0)
                for mesh in boxes:
                    draw(mesh, identity)
                for body, mesh in rig:
                    transform = identity.copy()
                    transform[:3, :3] = rotation[i, body]
                    transform[:3, 3] = pos[i, body]
                    draw(mesh, transform)
                raw = gl.glReadPixels(0, 0, WIDTH, VIEWPORT, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
                image = Image.new("RGB", (WIDTH, HEIGHT), "#f6f9fc")
                view = Image.frombytes("RGB", (WIDTH, VIEWPORT), raw)
                image.paste(view.transpose(Image.Transpose.FLIP_TOP_BOTTOM), (0, 44))
                _overlay(image, spec, pose, tick, observed[i], speed, i + 1 == len(ticks), fonts)
                yield image.tobytes()

        yield stream(), renderer
