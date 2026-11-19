"""Static per-row triangulated stair boxes and lower floors."""

from __future__ import annotations

import torch


def _box(stage, path, center, size):
    """Exact closed box as triangles; avoid native Cylinder/scaled Cube contacts."""
    from pxr import Gf, UsdGeom, UsdPhysics

    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = (
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    )
    mesh.CreatePointsAttr(
        [Gf.Vec3f(*(s * d / 2 for s, d in zip(p, size, strict=True))) for p in corners]
    )
    mesh.CreateFaceVertexCountsAttr([3] * 12)
    mesh.CreateFaceVertexIndicesAttr(
        [
            0,
            3,
            2,
            0,
            2,
            1,
            4,
            5,
            6,
            4,
            6,
            7,
            0,
            1,
            5,
            0,
            5,
            4,
            3,
            7,
            6,
            3,
            6,
            2,
            0,
            4,
            7,
            0,
            7,
            3,
            1,
            2,
            6,
            1,
            6,
            5,
        ]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    return mesh


class StairSurface:
    """Exact top surfaces of authored boxes; vertical riser is never a ramp."""

    def __init__(self, base, stair, edges, rise, *, origins=None):
        self.base, self.stair, self.edges, self.rise = base, stair, edges, rise
        self.origins = base.origins if base is not None else origins
        if base is None and not bool(stair.all()):
            raise ValueError("Standalone stair mesh must cover every environment")
        self.family_ids = (
            torch.full_like(stair, 5, dtype=torch.long)
            if base is None
            else torch.where(stair, base.family_ids.new_full(stair.shape, 5), base.family_ids)
        )

    def _columns(self, xy):
        shape = (len(self.origins),) + (1,) * (xy.ndim - 2)
        return (
            self.stair.reshape(shape),
            self.edges.reshape(shape),
            self.rise.reshape(shape),
            self.origins.reshape(*shape, 3),
        )

    def contains(self, xy, *, margin=0.0):
        stair, edge, _, origin = self._columns(xy)
        valid = (xy[..., 0] - origin[..., 0]).abs() <= 2.5 - margin
        valid &= (
            (xy[..., 1] >= edge - 6 + margin)
            & (xy[..., 1] <= edge + 5 - margin)
            & torch.isfinite(xy).all(-1)
        )
        if self.base is None:
            return valid
        return torch.where(stair, valid, self.base.contains(xy, margin=margin))

    def sample(self, xy, *, check=True):
        if check and not bool(self.contains(xy).all()):
            raise RuntimeError("Stair query outside actual finite collision map")
        stair, edge, rise, origin = self._columns(xy)
        height = origin[..., 2] + (xy[..., 1] >= edge) * rise
        if self.base is None:
            return height, torch.zeros_like(xy)
        z, gradient = self.base.sample(xy, check=False)
        return torch.where(stair, height, z), torch.where(stair[..., None], 0, gradient)


def setup(env, config):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    from native_stand.simulation.stair_scene import load_scene

    load_scene(config)  # original USD, metadata and MJCF SHA, dimensions and orientation
    slots = torch.tensor(env.stage_spec["sampling_slots"], device=env.device)
    stair = torch.tensor(
        [x == "stair020" for x in env.stage_spec["terrain_families"]], device=env.device
    )[slots]
    env.motion_stair_rows = stair
    origins = env.scene.env_origins
    origins[stair, 2] = 0
    env.DR_static_ground_angle[stair] = 0
    env.DR_static_ground_normal[stair] = origins.new_tensor([0, 0, 1])
    edge = origins[:, 1] + 4.5
    rise = origins.new_full((env.num_envs,), env.stage_spec["stair_rise_m"])
    stage = env.sim.stage
    plane_groups = [
        UsdPhysics.CollisionGroup(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.CollisionGroup) and "plane_" in str(p.GetPath())
    ]
    for i in stair.nonzero(as_tuple=True)[0].cpu().tolist():
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{i}")
        for plane in plane_groups:
            plane.GetFilteredGroupsRel().RemoveTarget(group.GetPath())
            group.GetFilteredGroupsRel().RemoveTarget(plane.GetPath())
        path = f"/World/MotionStairs/row_{i}"
        UsdGeom.Xform.Define(stage, path)
        x, y, z = origins[i].cpu().tolist()
        h = float(rise[i])
        for name, center, size in (
            ("approach", [x, y + 4.0, z - 0.05], [5, 11, 0.1]),
            ("step", [x, y + 7.0, z + h / 2], [5, 5, h]),
        ):
            mesh = _box(stage, path + "/" + name, center, size)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                UsdShade.Material.Get(stage, env.cfg.ground_material_path),
                materialPurpose="physics",
            )
        collision = UsdPhysics.CollisionGroup.Define(stage, path + "/collision_group")
        collection = Usd.CollectionAPI.Apply(collision.GetPrim(), "colliders")
        collection.CreateExpansionRuleAttr("expandPrims")
        collection.CreateIncludesRel().AddTarget(Sdf.Path(path))
        collision.CreateFilteredGroupsRel().AddTarget(group.GetPath())
        group.CreateFilteredGroupsRel().AddTarget(collision.GetPath())
    base = getattr(env, "motion_surface", None)
    env.motion_surface = StairSurface(base, stair, edge, rise, origins=origins)
    if base is None:
        env.motion_flat_terrain = ~stair
        env.motion_terrain_ids = env.motion_surface.family_ids
        env.motion_road_exit = torch.zeros_like(stair)
        env.motion_terrain_height_valid = torch.ones_like(stair)
    else:
        env.motion_flat_terrain &= ~stair
    env.motion_stair_edges = edge
    env.motion_stair_rise = rise
    env.motion_stair_readback = dict(
        version="motion040_isaac_stair_triangle_boxes_v2",
        rows=int(stair.sum()),
        rise_m=env.stage_spec["stair_rise_m"],
        target_rise_m=0.2,
        source=config,
        source_selection="first box; 6/10/14/18cm auxiliary versions, 20cm original dimensions",
        collision="exact static triangle boxes plus finite approach slab; per-environment inverted groups; not a heightfield",
        Actor_terrain_oracle=False,
    )
    if (phase := env.stage_spec.get("stair_support_phase")) is not None:
        env.motion_stair_readback.update(
            source_selection="first box only; 20cm rise and original 5m by 5m horizontal top",
            support_phase=phase,
        )


def reset_position(env, ids):
    ids = ids[env.motion_stair_rows[ids]]
    if not len(ids):
        return
    from runtime_support import noise

    pose = torch.cat(
        (env.robot.data.root_pos_w.torch[ids], env.robot.data.root_quat_w.torch[ids]), -1
    ).clone()
    counter = env.motion_timing.dr.episodes[ids] + 1
    jitter = noise(counter, ids, 2, 24801)
    pose[:, 0] = env.scene.env_origins[ids, 0] + 0.15 * jitter[:, 0]
    phase = env.stage_spec.get("stair_support_phase", {})
    if (distance := phase.get("spawn_edge_distance_m")) is not None:
        low, high = distance
        pose[:, 1] = env.motion_stair_edges[ids] - (low + (high - low) / 2 * (jitter[:, 1] + 1))
    else:
        pose[:, 1] = (
            env.scene.env_origins[ids, 1]
            + phase.get("spawn_forward_offset_m", 0.0)
            + 0.30 * jitter[:, 1]
        )
    env.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids.to(torch.int32))
    env._motion_reset_epoch = getattr(env, "_motion_reset_epoch", 0) + 1
