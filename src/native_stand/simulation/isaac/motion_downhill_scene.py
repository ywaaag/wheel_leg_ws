"""Native collision mesh and height queries for mixed Motion descent/plane cohorts."""

from __future__ import annotations

import torch

from native_stand.tasks.motion import downhill as d


def mesh_geometry(risers, *, runout_m=d.RUNOUT_M):
    """Watertight extrusion of the stepped profile, with no internal collision faces."""
    if risers not in d.RISERS:
        raise ValueError("Unsupported Motion downhill geometry")
    left, right, bottom = -d.WIDTH_M / 2, d.WIDTH_M / 2, -risers * d.RISE_M - 0.15
    y = [-d.APPROACH_M, *(i * d.TREAD_M for i in range(risers + 1))]
    y.append(y[-1] + runout_m)
    z = [-i * d.RISE_M for i in range(risers + 1)]
    z.append(z[-1])
    points, vertices, indices = [], {}, []

    def polygon(points_w, *, reverse=False):
        ids = []
        for xyz in points_w:
            if xyz not in vertices:
                vertices[xyz] = len(points)
                points.append(xyz)
            ids.append(vertices[xyz])
        for i in range(1, len(ids) - 1):
            a, b, c = ids[0], ids[i], ids[i + 1]
            indices.extend((a, c, b) if reverse else (a, b, c))

    for i, top in enumerate(z):
        start, end = y[i : i + 2]
        for h, reverse in ((top, False), (bottom, True)):
            polygon(
                [(left, start, h), (right, start, h), (right, end, h), (left, end, h)],
                reverse=reverse,
            )
        for x, reverse in ((left, True), (right, False)):
            side = [(x, start, bottom), (x, end, bottom)]
            if i < risers:
                side.append((x, end, z[i + 1]))
            side.extend(((x, end, top), (x, start, top)))
            polygon(side, reverse=reverse)
        if 0 < i <= risers:
            polygon(
                [
                    (left, start, z[i - 1]),
                    (right, start, z[i - 1]),
                    (right, start, top),
                    (left, start, top),
                ]
            )
    for fwd, top, reverse in ((y[0], z[0], True), (y[-1], z[-1], False)):
        polygon(
            [(left, fwd, top), (right, fwd, top), (right, fwd, bottom), (left, fwd, bottom)],
            reverse=reverse,
        )
    return points, indices


class Surface:
    def __init__(self, origins, normals, risers, *, base=None, runout_m=d.RUNOUT_M):
        self.origins = origins
        self.normals = normals
        self.risers = risers
        self.runout_m = runout_m
        self.mask = risers > 0
        self.base = base
        prior = self.mask.long() * 0 if base is None else base.family_ids
        self.family_ids = torch.where(self.mask, 6, prior)

    def _local(self, xy):
        shape = (len(xy),) + (1,) * (xy.ndim - 2)
        local = xy - self.origins[:, :2].reshape(*shape, 2)
        return local, self.risers.reshape(shape)

    def contains(self, xy, margin=0):
        local, rows = self._local(xy)
        end = rows * d.TREAD_M + self.runout_m
        lane = (
            (local[..., 0].abs() <= d.WIDTH_M / 2 - margin)
            & (local[..., 1] >= -d.APPROACH_M + margin)
            & (local[..., 1] <= end - margin)
        )
        alternate = (
            torch.isfinite(xy).all(-1)
            if self.base is None
            else self.base.contains(xy, margin=margin)
        )
        return torch.where(rows > 0, lane & torch.isfinite(xy).all(-1), alternate)

    def sample(self, xy, *, check=True):
        if check and not bool(self.contains(xy).all()):
            raise ValueError("Invalid position for Motion downhill terrain")
        local, rows = self._local(xy)
        shape = rows.shape
        if self.base is None:
            slope = -self.normals[:, :2] / self.normals[:, 2:]
            slope = slope.reshape(*shape, 2).expand_as(xy)
            floor_height = self.origins[:, 2].reshape(shape) + (slope * local).sum(-1)
        else:
            floor_height, slope = self.base.sample(xy, check=False)
        stepped_height = -d.tread_index(local[..., 1], rows) * d.RISE_M
        is_step = rows > 0
        return (
            torch.where(is_step, self.origins[:, 2].reshape(shape) + stepped_height, floor_height),
            torch.where(is_step[..., None], 0.0, slope),
        )


def collider_path(row):
    return f"/World/MotionDownhill/row_{row}/terrain"


def setup(env, configuration):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    if configuration not in (
        d.geometry_configuration(),
        d.geometry_configuration(extended_runout=True),
    ):
        raise ValueError("Motion downhill geometry differs")
    runout_m = configuration["runout_m"]
    env.motion_downhill_runout_m = runout_m
    stage = env.sim.stage
    device = env.device
    base = getattr(env, "motion_surface", None)
    other = set(env.stage_spec["terrain_families"]) - {"flat", d.AXIS}
    if other and base is None:
        raise ValueError("H1 cohorts require their actual collision surface before downhill setup")
    slots = torch.as_tensor(env.stage_spec["sampling_slots"], device=device)
    risers = torch.as_tensor(env.stage_spec["downhill_risers"], device=device)[slots]
    if base is not None and bool((base.family_ids[risers > 0] != 0).any()):
        raise ValueError("A downhill row cannot also belong to an H1 collision lane")
    rows = risers.nonzero(as_tuple=True)[0].cpu().tolist()
    if not rows:
        raise ValueError("Motion downhill stage has no allocated environment rows")
    origins = env.scene.env_origins
    env.DR_static_ground_angle[risers > 0] = 0
    env.DR_static_ground_normal[risers > 0] = origins.new_tensor([0, 0, 1])
    origins[risers > 0, 2] = 0
    plane_groups = [
        UsdPhysics.CollisionGroup(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.CollisionGroup)
        and str(p.GetPath()).startswith("/World/collisions/plane_")
    ]
    binding = UsdShade.Material.Get(stage, env.cfg.ground_material_path)
    actual_count = {}
    profiles = {n: mesh_geometry(n, runout_m=runout_m) for n in d.RISERS}
    count_by_row = risers.cpu().tolist()
    starting_positions = origins.cpu().tolist()
    for row in rows:
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{row}")
        group_path = group.GetPath()
        for plane in plane_groups:
            plane.GetFilteredGroupsRel().RemoveTarget(group_path)
            group.GetFilteredGroupsRel().RemoveTarget(plane.GetPath())
        path = collider_path(row)
        n = count_by_row[row]
        points, triangles = profiles[n]
        mesh = UsdGeom.Mesh.Define(stage, path)
        actual_points = [Gf.Vec3f(*p) for p in points]
        mesh.CreatePointsAttr(actual_points)
        mesh.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
        mesh.CreateFaceVertexIndicesAttr(triangles)
        mesh.CreateSubdivisionSchemeAttr("none")
        origin = Gf.Vec3d(*starting_positions[row])
        op = mesh.AddTranslateOp()
        op.Set(origin)
        api = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        api.CreateApproximationAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(binding, materialPurpose="physics")
        collision = UsdPhysics.CollisionGroup.Define(stage, path + "_group")
        colliders = Usd.CollectionAPI.Apply(collision.GetPrim(), "colliders")
        colliders.CreateIncludesRel().AddTarget(Sdf.Path(path))
        collision.CreateFilteredGroupsRel().AddTarget(group_path)
        group.CreateFilteredGroupsRel().AddTarget(collision.GetPath())
        if (
            list(mesh.GetPointsAttr().Get()) != actual_points
            or list(mesh.GetFaceVertexIndicesAttr().Get()) != triangles
            or op.Get() != origin
            or api.GetApproximationAttr().Get() != "none"
            or set(group.GetFilteredGroupsRel().GetTargets()) != {group_path, collision.GetPath()}
            or any(group_path in p.GetFilteredGroupsRel().GetTargets() for p in plane_groups)
            or list(collision.GetFilteredGroupsRel().GetTargets()) != [group_path]
        ):
            raise RuntimeError("Motion downhill collider or isolation readback failed")
        actual_count[n] = actual_count.get(n, 0) + 1
    env.motion_surface = Surface(
        origins, env.DR_static_ground_normal, risers, base=base, runout_m=runout_m
    )
    env.motion_downhill_risers = risers
    if "downhill_start_treads" in env.stage_spec:
        env.motion_downhill_rigid_rows = risers > 0
    env.motion_flat_terrain = env.motion_surface.family_ids == 0
    env.motion_terrain_ids = env.motion_surface.family_ids
    env.motion_road_exit = torch.zeros_like(risers, dtype=torch.bool)
    env.motion_terrain_height_valid = ~env.motion_road_exit
    env.motion_downhill_readback = dict(
        **configuration,
        collision="closed_static_triangle_mesh",
        collision_membership_verified=True,
        duplicate_plane_disabled=True,
        boxes_per_tread=False,
        rows=len(rows),
        stage_risers=actual_count,
        world_forward_axis="+Y",
        Actor_terrain_oracle=False,
    )
