"""Flat-plane support height from all Jump link colliders and visible CAD."""

import numpy as np
import torch
import warp as wp

KINDS = ("Sphere", "Cube", "Cylinder", "Capsule")


def _contained(points, kind, frame, shape):
    # Only discard points strictly inside an analytic collider on the same
    # link; the margin keeps float32 round-off from trimming the envelope.
    margin = 1e-7
    local = (points - frame[:3, 3]) @ frame[:3, :3]
    if kind == "Cube":
        return (np.abs(local) < np.asarray(shape["half_size"]) - margin).all(1)
    if kind == "Sphere":
        return np.linalg.norm(local, axis=1) < shape["radius"] - margin
    axis = shape["axis"]
    height = np.abs(local[:, axis])
    radius2 = np.square(np.delete(local, axis, 1)).sum(1)
    cap = (shape["radius"] - margin) ** 2
    if kind == "Cylinder":
        return (height < shape["half_height"] - margin) & (radius2 < cap)
    return radius2 + np.maximum(height - shape["half_height"], 0) ** 2 < cap


def _pack(names, description, visual):
    from scipy.spatial import ConvexHull

    groups = {name: [] for name in names}
    for shape in description["collision_shapes"]:
        groups[shape["body"]].append(shape)
    if any(not shapes for shapes in groups.values()):
        raise ValueError("Jump whole height needs collision geometry on every rigid body")
    vertices, elements, kinds, spans = [], [], [], []
    for index, shapes in enumerate(groups.values()):
        shape_start, vertex_start = len(kinds), len(vertices)
        points = visual.get(index)
        if points is not None:
            points = np.unique(np.concatenate(points), axis=0)
            points = points[ConvexHull(points).vertices]
        for s in shapes:
            kind = s["kind"]
            frame = np.asarray(s["body_frame"], dtype=np.float64)
            kinds.append(KINDS.index(kind))
            elements.extend(
                (
                    frame[:3, 3],
                    frame[:3, 0],
                    frame[:3, 1],
                    frame[:3, s.get("axis", 2)],
                    np.asarray(
                        s.get("half_size", (s.get("radius", 0), s.get("half_height", 0), 0))
                    ),
                )
            )
            if points is not None:
                points = points[~_contained(points, kind, frame, s)]
        if points is not None:
            vertices.extend(points)
        spans.append((shape_start, len(kinds), vertex_start, len(vertices)))
    return (
        np.asarray(elements, dtype=np.float32),
        np.asarray(kinds, dtype=np.int32),
        np.asarray(vertices, dtype=np.float32).reshape(-1, 3),
        np.asarray(spans, dtype=np.int32),
    )


@wp.kernel
def _support(
    pos: wp.array2d(dtype=wp.vec3),
    quat: wp.array2d(dtype=wp.vec4),
    elements: wp.array(dtype=wp.vec3),
    kinds: wp.array(dtype=wp.int32),
    vertices: wp.array(dtype=wp.vec3),
    spans: wp.array(dtype=wp.vec4i),
    collision: wp.array2d(dtype=wp.float32),
    whole: wp.array2d(dtype=wp.float32),
):
    body, env = wp.tid()
    q = quat[env, body]
    x, y, z, w = q[0], q[1], q[2], q[3]
    norm2 = wp.dot(q, q)
    if not wp.isfinite(norm2) or norm2 <= 1.0e-12:
        collision[body, env] = wp.nan
        whole[body, env] = wp.nan
        return
    k = 2.0 / norm2
    up = wp.vec3(k * (x * z - y * w), k * (y * z + x * w), 1.0 - k * (x * x + y * y))
    span = spans[body]
    bottom = float(1.0e20)  # noqa: UP018 - Warp needs a mutable loop accumulator.
    for j in range(span[0], span[1]):
        i = j * 5
        axis_z = wp.min(1.0, wp.abs(wp.dot(up, elements[i + 3])))
        size = elements[i + 4]
        kind = kinds[j]
        extent = size[0]
        if kind == 1:
            extent = (
                size[0] * wp.abs(wp.dot(up, elements[i + 1]))
                + size[1] * wp.abs(wp.dot(up, elements[i + 2]))
                + size[2] * axis_z
            )
        elif kind == 2:
            extent = axis_z * size[1] + size[0] * wp.sqrt(wp.max(0.0, 1.0 - axis_z * axis_z))
        elif kind == 3:
            extent = axis_z * size[1] + size[0]
        bottom = wp.min(bottom, wp.dot(up, elements[i]) - extent)
    height = pos[env, body][2]
    collision[body, env] = height + bottom
    for j in range(span[2], span[3]):
        bottom = wp.min(bottom, wp.dot(up, vertices[j]))
    whole[body, env] = height + bottom


class BodyClearance:
    """Persistent small outputs, no world-by-vertex tensor and no device readback."""

    def __init__(self, names, description, visual, *, rows, device):
        elements, kinds, vertices, spans = _pack(names, description, visual)
        self.parameters = (
            wp.array(elements, dtype=wp.vec3, device=device),
            wp.array(kinds, dtype=wp.int32, device=device),
            wp.array(vertices, dtype=wp.vec3, device=device),
            wp.array(spans, dtype=wp.vec4i, device=device),
        )
        self.extent = (len(names), rows)
        self.device = device
        self.collision = torch.empty(self.extent, device=device, dtype=torch.float32)
        self.whole = torch.empty_like(self.collision)
        self.outputs = (wp.from_torch(self.collision), wp.from_torch(self.whole))
        self.coverage = dict(
            rigid_bodies=len(names),
            colliders=len(kinds),
            CAD_links=len(visual),
            CAD_support_vertices=len(vertices),
        )

    def __call__(self, pos, quat):
        wp.launch(
            _support,
            dim=self.extent,
            inputs=[
                wp.from_torch(pos, dtype=wp.vec3),
                wp.from_torch(quat, dtype=wp.vec4),
                *self.parameters,
            ],
            outputs=list(self.outputs),
            device=self.device,
        )
        return self.collision, self.whole


def load_clearance(asset, description, names, *, rows, device):
    from .usd_visual import mesh_data

    visual = {}
    for body, points, _, _ in mesh_data(str(asset), names):
        visual.setdefault(body, []).append(points)
    return BodyClearance(names, description, visual, rows=rows, device=device)
