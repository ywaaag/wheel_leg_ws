"""Authored Motion slope and curb collisions, with a matching triangle query."""

from __future__ import annotations

import math
from collections import Counter

import torch

from native_stand.artifacts.io import json_digest
from native_stand.tasks.motion import complete_matrix as m

CURB_HALF_WIDTH_M = 1.5


def grid(family, grade, *, subdivide=True):
    t = math.tan(math.radians(grade))
    edge = m.ROAD_HALF
    if family == "grade":
        return [-edge, edge], [-edge, edge], [[-edge * t] * 2, [edge * t] * 2]
    if family != "single_side":
        raise ValueError("Unknown Motion slope")

    # The left lane is flat; the right climbs and descends. The cross-lane
    # bevel is continuous and narrow enough that the two wheels straddle it.
    def split(knots):
        fine = []
        for lo, hi in zip(knots, knots[1:], strict=False):
            n = math.ceil((hi - lo) / m.SINGLE_SIDE_MAX_CELL_M)
            fine.extend(lo + (hi - lo) * i / n for i in range(n))
        return [*fine, knots[-1]]

    # Avoid long narrow triangles on the flat approach. The ramp and lateral
    # bevel share their grid edges; each interior triangle has local support.
    x = [-4.0, 0.0, 0.55, 4.0]
    y = [-edge, -1.3, -0.75, 0.75, 1.3, edge]
    if subdivide:
        x, y = split(x), split(y)
    # Both gradients coexist on one triangle: cap their vector magnitude,
    # rather than accidentally creating a much steeper diagonal face.
    lift = 0.55 * t / math.sqrt(2)

    # Piecewise planar slopes. For cells varying in both x and y, build the
    # original SE--NW triangles exactly before subdividing their planes.
    def value(ax, ay):
        fx = max(0.0, min(1.0, ax / 0.55))
        rise = max(0.0, min(1.0, (1.3 - abs(ay)) / 0.55))
        if -1.3 <= ay <= -0.75:
            return lift * max(0.0, fx + rise - 1.0)
        if 0.75 <= ay <= 1.3:
            return lift * min(fx, rise)
        return lift * fx * rise

    return x, y, [[value(ax, ay) for ax in x] for ay in y]


def curb_profile(family, rise=m.CURB_RISE):
    if family == "threshold005":
        return [(-4.0, 0.0), (0.0, rise), (m.CURB_WIDTH, 0.0), (6.0, 0.0)]
    if family == "step005":
        return [(-4.0, 0.0), (0.0, rise), (6.0, rise)]
    raise ValueError("Unknown Motion curb")


def curb_solid(family, rise=m.CURB_RISE):
    """The raised part of the same watertight slab used by the collision mesh."""
    (_, _), (start, top), (end, _) = curb_profile(family, rise=rise)[:3]
    return (-CURB_HALF_WIDTH_M, start, 0.0), (CURB_HALF_WIDTH_M, end, top)


def mesh(family, grade=0, rise=m.CURB_RISE):
    points, indices, seen = [], [], {}

    def polygon(vertices, reverse=False):
        if len(vertices) > 4:
            centroid = tuple(sum(col) / len(vertices) for col in zip(*vertices, strict=True))
            for a, b in zip(vertices, (*vertices[1:], vertices[0]), strict=True):
                polygon((centroid, a, b), reverse)
            return
        ids = []
        for p in vertices:
            if p not in seen:
                seen[p] = len(points)
                points.append(p)
            ids.append(seen[p])
        for j in range(1, len(ids) - 1):
            a, b, c = ids[0], ids[j], ids[j + 1]
            indices.extend((a, c, b) if reverse else (a, b, c))

    if family in m.FAMILIES[:2]:
        x, y, z = grid(family, grade)
        bottom = min(h for line in z for h in line) - 0.20
        for j in range(len(y) - 1):
            for i in range(len(x) - 1):
                sw, se, nw, ne = a, b, c, d = [
                    (x[k], y[line], z[line][k])
                    for k, line in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))
                ]
                # Same SE--NW diagonal as the Torch height query.
                polygon((sw, se, nw))
                polygon((se, ne, nw))
                low = [(v[0], v[1], bottom) for v in (a, b, c, d)]
                polygon(low[:3], True)
                polygon((low[1], low[3], low[2]), True)
                for edge, sides, low_sides in (
                    (i == 0, (a, c), (low[0], low[2])),
                    (i == len(x) - 2, (d, b), (low[3], low[1])),
                    (j == 0, (b, a), (low[1], low[0])),
                    (j == len(y) - 2, (c, d), (low[2], low[3])),
                ):
                    if edge:
                        polygon((*sides, *reversed(low_sides)))
    else:
        profile = curb_profile(family, rise=rise)
        bottom, left, right = -0.20, -CURB_HALF_WIDTH_M, CURB_HALF_WIDTH_M
        for i, ((lo, h), (hi, hn)) in enumerate(zip(profile, profile[1:], strict=False)):
            prev = profile[i - 1][1] if i else h
            for z, reversed_face in ((h, False), (bottom, True)):
                polygon(
                    [(left, lo, z), (right, lo, z), (right, hi, z), (left, hi, z)], reversed_face
                )
            for x, rev in ((left, True), (right, False)):
                wall = [(x, lo, bottom), (x, hi, bottom)]
                if hn < h:
                    wall.append((x, hi, hn))
                wall.extend(((x, hi, h), (x, lo, h)))
                if prev < h:
                    wall.append((x, lo, prev))
                polygon(wall, rev)
            if h != hn and i < len(profile) - 2:
                polygon([(left, hi, h), (right, hi, h), (right, hi, hn), (left, hi, hn)])
        for y, z, rev in (
            (profile[0][0], profile[0][1], True),
            (profile[-1][0], profile[-2][1], False),
        ):
            polygon([(left, y, z), (right, y, z), (right, y, bottom), (left, y, bottom)], rev)
    edges = Counter(
        (t[j], t[(j + 1) % 3])
        for i in range(0, len(indices), 3)
        for t in [indices[i : i + 3]]
        for j in range(3)
    )
    if not all(a != b and n == 1 and edges[b, a] == 1 for (a, b), n in edges.items()):
        raise ValueError(
            "Motion matrix mesh is not a consistently wound watertight surface: " + family
        )
    return points, indices


class Surface:
    def __init__(self, base, origins, family, grades, *, available_grades=m.GRADES):
        self.base, self.origins = base, origins
        self.rows = family > 0
        self.family_ids = torch.where(self.rows, 6 + family, base.family_ids)
        self.groups = []
        for index, name in enumerate(m.FAMILIES, 1):
            if index < 3:
                for grade in available_grades:
                    ids = ((family == index) & (grades == grade)).nonzero().flatten()
                    if len(ids):
                        samples = tuple(
                            origins.new_tensor(q).contiguous() for q in grid(name, grade)
                        )
                        self.groups.append((ids, name, samples, 0.0))
            else:
                curb_ids = (family == index).nonzero().flatten()
                if len(curb_ids):
                    for mm in sorted({int(x) for x in grades[curb_ids].tolist()}):
                        ids = ((family == index) & (grades == mm)).nonzero().flatten()
                        rise = mm / 1000.0 if mm > 0 else m.CURB_RISE
                        self.groups.append((ids, name, None, rise))

    def _local(self, xy, ids):
        shape = (len(ids),) + (1,) * (xy.ndim - 2) + (2,)
        return xy[ids] - self.origins[ids, :2].reshape(shape)

    def contains(self, xy, *, margin=0.0):
        valid = self.base.contains(xy, margin=margin)
        for ids, name, samples, _ in self.groups:
            del name
            x, y = self._local(xy, ids).unbind(-1)
            xmin, xmax, ymin, ymax = (-CURB_HALF_WIDTH_M, CURB_HALF_WIDTH_M, -4.0, 6.0)
            if samples is not None:
                xs, ys, _ = samples
                xmin, xmax, ymin, ymax = xs[0], xs[-1], ys[0], ys[-1]
            valid[ids] = (
                (x >= xmin + margin)
                & (x <= xmax - margin)
                & (y >= ymin + margin)
                & (y <= ymax - margin)
            )
        return valid

    def sample(self, xy, *, check=True):
        if check and not bool(self.contains(xy).all()):
            raise ValueError("Motion matrix query outside actual terrain")
        h, slope = self.base.sample(xy, check=False)
        for ids, name, samples, rise in self.groups:
            x, y = self._local(xy, ids).unbind(-1)
            if samples is None:
                top = y >= 0
                if name == "threshold005":
                    top &= y < m.CURB_WIDTH
                h[ids] = top * rise
                slope[ids] = 0
                continue
            gx, gy, z = samples
            x, y = x.contiguous(), y.contiguous()
            i = (torch.searchsorted(gx, x, right=True) - 1).clamp(0, len(gx) - 2)
            j = (torch.searchsorted(gy, y, right=True) - 1).clamp(0, len(gy) - 2)
            dx, dy = gx[i + 1] - gx[i], gy[j + 1] - gy[j]
            u, v = (x - gx[i]) / dx, (y - gy[j]) / dy
            a, b, c, d = z[j, i], z[j, i + 1], z[j + 1, i], z[j + 1, i + 1]
            first = u + v <= 1
            h[ids] = torch.where(
                first, a + u * (b - a) + v * (c - a), d + (1 - u) * (c - d) + (1 - v) * (b - d)
            )
            if name == "grade":
                origin_z = self.origins[ids, 2]
                h[ids] += origin_z.reshape((len(ids),) + (1,) * (xy.ndim - 2))
            slope[ids] = torch.stack(
                (torch.where(first, b - a, d - c) / dx, torch.where(first, c - a, d - b) / dy), -1
            )
        return h, slope

    def curb_gaps(self, env, points, gaps, inverse, apply):
        from ..terrain_geometry import primitive_box_gaps

        for ids, name, samples, rise in self.groups:
            if samples is not None:
                continue
            o = self.origins[ids]
            lower, upper = (o + o.new_tensor(p) for p in curb_solid(name, rise=rise))
            data = env.robot.data
            separation = primitive_box_gaps(
                env.DR_geometry_support,
                data.body_pos_w.torch[ids],
                data.body_quat_w.torch[ids],
                lower,
                upper,
                inverse,
                apply,
            )
            gaps[ids] = torch.minimum(points[ids, :, 2] - o[:, None, 2], separation)
        return gaps


def collider(row):
    return f"/World/MotionMatrix/row_{row}/terrain"


def articulation_solver(env, row, *, override=None):
    from pxr import Usd, UsdPhysics

    stage = env.sim.stage
    robot = stage.GetPrimAtPath(f"/World/envs/env_{row}/Robot")
    roots = [p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise RuntimeError("Motion matrix did not find one articulation root per environment")
    scene = stage.GetPrimAtPath(env.sim.cfg.physics_prim_path)
    if scene.GetAttribute("physxScene:solverType").Get() != "TGS":
        raise RuntimeError("Motion matrix requires the frozen TGS scene")
    values = []
    for i, axis in enumerate(("Position", "Velocity")):
        attribute = roots[0].GetAttribute(f"physxArticulation:solver{axis}IterationCount")
        if override is not None:
            attribute.Set(override[i])
        lo = scene.GetAttribute(f"physxScene:min{axis}IterationCount").Get()
        hi = scene.GetAttribute(f"physxScene:max{axis}IterationCount").Get()
        values.append(max(lo, min(hi, attribute.Get())))
    if override is not None and tuple(values) != override:
        raise RuntimeError("Scoped Motion TGS readback differs")
    return values


def grade_box(grade):
    """Explicit finite slab: exact sloped top and the original XY top extent."""
    angle = math.radians(grade)
    half_depth = 0.10
    return {
        "shape": "native_box_v1",
        "local_center_m": (0.0, half_depth * math.sin(angle), -half_depth * math.cos(angle)),
        "half_dimensions_m": (m.ROAD_HALF, m.ROAD_HALF / math.cos(angle), half_depth),
        "rotation_x_deg": grade,
    }


def shared_grade_frames(origins, keys):
    """Place each regular grade row on z = y tan(grade), without moving other rows."""
    if any(f not in (0, 1) for f, _ in keys):
        raise ValueError("Motion shared grade planes only support regular slopes")
    rows = {i: g for i, (f, g) in enumerate(keys) if f == 1}
    if rows:
        ids = torch.tensor(tuple(rows), device=origins.device)
        angles = origins.new_tensor(tuple(rows.values())).deg2rad()
        origins[ids, 2] = origins[ids, 1] * angles.tan()
    return {i: f"/World/MotionMatrix/shared_grade_{g}/terrain" for i, g in rows.items()}


def setup(env, config):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    if config not in (
        *m.scene_configurations(),
        m.maneuver_scene(),
        m.maneuver_scene(compact_grid=True),
        m.maneuver_scene(compact_grid=True, grade_impact_repair=True),
        m.maneuver_scene(compact_grid=True, shared_grade_plane=True),
    ):
        raise ValueError("Motion matrix collision declaration differs")
    grade_contact = config.get("grade_contact")
    stage = env.sim.stage
    values = env.stage_spec
    slots = torch.as_tensor(values["sampling_slots"], device=env.device)
    family = slots.new_tensor(
        [m.FAMILIES.index(f) + 1 if f in m.FAMILIES else 0 for f in values["terrain_families"]]
    )[slots]
    families = config.get("families", m.FAMILIES)
    if any(f in m.FAMILIES and f not in families for f in values["terrain_families"]):
        raise ValueError("Terrain cohort is outside the declared Motion scene")
    table = config["grades_deg"]
    grades = slots.new_tensor(
        [
            table[i]
            if f in m.FAMILIES[:2]
            else round(m.curb_rise_for_level(i) * 1000)
            if f in m.FAMILIES[2:]
            else 0
            for i, f in zip(values["unified_levels"], values["terrain_families"], strict=True)
        ]
    )[slots]
    live = family > 0
    origins = env.scene.env_origins
    origins[live, 2] = 0
    env.DR_static_ground_angle[live] = 0
    env.DR_static_ground_normal[live] = origins.new_tensor([0, 0, 1])
    planes = [
        UsdPhysics.CollisionGroup(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.CollisionGroup)
        and str(p.GetPath()).startswith("/World/collisions/plane_")
    ]
    binding = UsdShade.Material.Get(stage, env.cfg.ground_material_path)
    keys = list(zip(family.tolist(), grades.tolist(), strict=True))
    grade_collider = config.get("regular_grade_collider", "triangle_mesh")
    using_planes = grade_collider == "shared_plane_v1"
    row_colliders = shared_grade_frames(origins, keys) if using_planes else {}
    geometry = {
        (f, g): {"shape": grade_collider, "axis": "Z", "rotation_x_deg": g}
        if using_planes
        else grade_box(g)
        if f == 1 and grade_collider == "native_box_v1"
        else mesh(
            m.FAMILIES[f - 1],
            grade=g if f < 3 else 0,
            rise=g / 1000.0 if f >= 3 and g > 0 else m.CURB_RISE,
        )
        for f, g in set(keys)
        if f
    }
    reference = next(i for i, (f, _) in enumerate(keys) if not f)
    baseline = articulation_solver(env, reference)
    matrix_iterations = (config["solver_position_iterations"], config["solver_velocity_iterations"])
    grade_iterations = tuple(config.get("grade_impact_iterations", matrix_iterations))
    grade_planes = {}
    for row, ((f, g), o) in enumerate(zip(keys, origins.tolist(), strict=True)):
        if not f:
            continue
        articulation_solver(env, row, override=grade_iterations if f == 1 else matrix_iterations)
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{row}")
        path = collider(row)
        group_path = group.GetPath()
        for plane in planes:
            plane.GetFilteredGroupsRel().RemoveTarget(group_path)
            group.GetFilteredGroupsRel().RemoveTarget(plane.GetPath())
        if using_planes:
            path = row_colliders[row]
            if g not in grade_planes:
                shape = geometry[f, g]
                surface = UsdGeom.Plane.Define(stage, path)
                surface.CreateAxisAttr(shape["axis"])
                surface.CreateWidthAttr(500.0)
                surface.CreateLengthAttr(500.0)
                angle = shape["rotation_x_deg"]
                rotation = surface.AddRotateXOp()
                rotation.Set(angle)
                if rotation.Get() != angle or surface.GetAxisAttr().Get() != shape["axis"]:
                    raise RuntimeError("Motion shared grade plane angle readback differs")
                prim = surface.GetPrim()
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(binding, materialPurpose="physics")
                pair = UsdPhysics.CollisionGroup.Define(stage, path + "_group")
                Usd.CollectionAPI.Apply(pair.GetPrim(), "colliders").CreateIncludesRel().AddTarget(
                    Sdf.Path(path)
                )
                grade_planes[g] = pair
            pair = grade_planes[g]
            pair.CreateFilteredGroupsRel().AddTarget(group_path)
            group.CreateFilteredGroupsRel().AddTarget(pair.GetPath())
            if set(group.GetFilteredGroupsRel().GetTargets()) != {
                group_path,
                pair.GetPath(),
            } or any(group_path in p.GetFilteredGroupsRel().GetTargets() for p in planes):
                raise RuntimeError("Motion shared plane collision readback differs")
            continue
        shape = geometry[f, g]
        if f == 1 and grade_collider == "native_box_v1":
            solid = UsdGeom.Cube.Define(stage, path)
            center = Gf.Vec3d(*(a + b for a, b in zip(o, shape["local_center_m"], strict=True)))
            dimensions = Gf.Vec3d(*shape["half_dimensions_m"])
            solid.CreateSizeAttr(2.0)
            translate = solid.AddTranslateOp()
            rotation = solid.AddRotateXOp()
            scale = solid.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
            translate.Set(center)
            rotation.Set(g)
            scale.Set(dimensions)
            if translate.Get() != center or rotation.Get() != g or scale.Get() != dimensions:
                raise RuntimeError("Motion native grade slab readback differs")
            prim = solid.GetPrim()
        else:
            points, indices = shape
            usdm = UsdGeom.Mesh.Define(stage, path)
            vertices = [Gf.Vec3f(*p) for p in points]
            usdm.CreatePointsAttr(vertices)
            usdm.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
            usdm.CreateFaceVertexIndicesAttr(indices)
            usdm.CreateSubdivisionSchemeAttr("none")
            usdm.AddTranslateOp().Set(Gf.Vec3d(*o))
            prim = usdm.GetPrim()
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
            if (
                list(usdm.GetPointsAttr().Get()) != vertices
                or list(usdm.GetFaceVertexIndicesAttr().Get()) != indices
            ):
                raise RuntimeError("Motion matrix mesh readback differs")
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(binding, materialPurpose="physics")
        pair = UsdPhysics.CollisionGroup.Define(stage, path + "_group")
        Usd.CollectionAPI.Apply(pair.GetPrim(), "colliders").CreateIncludesRel().AddTarget(
            Sdf.Path(path)
        )
        pair.CreateFilteredGroupsRel().AddTarget(group_path)
        group.CreateFilteredGroupsRel().AddTarget(pair.GetPath())
        if set(group.GetFilteredGroupsRel().GetTargets()) != {group_path, pair.GetPath()} or any(
            group_path in p.GetFilteredGroupsRel().GetTargets() for p in planes
        ):
            raise RuntimeError("Motion matrix collision readback differs")
    env.motion_surface = Surface(
        env.motion_surface, origins, family, grades, available_grades=table
    )
    env.motion_flat_terrain = env.motion_surface.family_ids == 0
    env.motion_terrain_ids = env.motion_surface.family_ids
    env.motion_matrix_families = family
    env.motion_matrix_grades = grades
    if using_planes:
        env.motion_matrix_contact_paths = row_colliders
    env.motion_matrix_grade_contact = grade_contact
    env.motion_matrix_wheel_material_write = config.get("wheel_material_write")
    env.motion_matrix_single_side_witness = config.get("single_side_witness")
    env.motion_matrix_curb_witness = config.get("curb_witness")
    env.motion_downhill_rigid_rows = (
        getattr(env, "motion_downhill_rigid_rows", torch.zeros_like(live)) | live
    )
    env.motion_matrix_readback = dict(
        geometry_sha256={
            f"{m.FAMILIES[f - 1]}/{g}": json_digest(v) for (f, g), v in geometry.items()
        },
        isolated_meshes=grade_collider == "triangle_mesh",
        triangle_height_same_source=grade_collider == "triangle_mesh",
        solver_scope=dict(
            inherited=baseline,
            terrain=list(matrix_iterations),
            terrain_count=sum(bool(f) for f, _ in keys),
        ),
    )
    if (grid := config.get("origin_grid")) is not None:
        env.motion_matrix_readback["origin_grid"] = {
            **grid,
            "max_abs_initial_xy_m": origins[:, :2].abs().amax(dim=0).tolist(),
        }
    if grade_iterations != matrix_iterations:
        env.motion_matrix_readback["solver_scope"].update(
            regular_grade=list(grade_iterations),
            regular_grade_count=sum(f == 1 for f, _ in keys),
        )
    if grade_collider != "triangle_mesh":
        env.motion_matrix_readback.update(
            regular_grade_collider=grade_collider,
            isolated_colliders=True,
            grade_top_matches_height_query=True,
        )
    if using_planes:
        env.motion_matrix_readback["shared_grade_planes"] = len(grade_planes)
