"""Static per-row 10-step descending triangle staircase for Motion050 v4."""

from __future__ import annotations

import torch

from native_stand.tasks.motion import unified_v4 as v4

from .stair_scene import _box

FAMILY_ID = 6


class DescendingStairSurface:
    """Exact top surface over upper runway, 10 descending steps, and lower platform."""

    def __init__(self, base, rows, edges, drops, *, origins=None):
        self.base = base
        self.rows = rows
        self.edges = edges
        self.drops = drops
        self.steps = v4.STAIR_DOWN_COUNT
        self.tread = v4.STAIR_DOWN_TREAD_M
        self.half_width = v4.STAIR_DOWN_WIDTH_M / 2
        self.upper_back = 3.0
        self.lower_len = v4.STAIR_DOWN_LOWER_LEN_M
        self.origins = base.origins if base is not None else origins
        self.family_ids = (
            rows.long() * FAMILY_ID
            if base is None
            else torch.where(rows, base.family_ids.new_full(rows.shape, FAMILY_ID), base.family_ids)
        )

    def _columns(self, xy):
        shape = (len(self.origins),) + (1,) * (xy.ndim - 2)
        return (
            self.rows.reshape(shape),
            self.edges.reshape(shape),
            self.drops.reshape(shape),
            self.origins.reshape(*shape, 3),
        )

    def contains(self, xy, *, margin=0.0):
        rows, edge, _, origin = self._columns(xy)
        stair_end = edge + self.steps * self.tread
        valid = (
            ((xy[..., 0] - origin[..., 0]).abs() <= self.half_width - margin)
            & (xy[..., 1] >= origin[..., 1] - self.upper_back + margin)
            & (xy[..., 1] <= stair_end + self.lower_len - margin)
            & torch.isfinite(xy).all(-1)
        )
        if self.base is None:
            return valid
        return torch.where(rows, valid, self.base.contains(xy, margin=margin))

    def step_index(self, forward_y):
        """Return 0 on upper platform, 1..10 on descending steps / lower platform."""
        rel = forward_y - self.edges
        raw = torch.floor(rel / self.tread).long() + 1
        return torch.where(rel < 0, torch.zeros_like(raw), raw.clamp(0, self.steps))

    def sample(self, xy, *, check=True):
        if check and not bool(self.contains(xy).all()):
            raise RuntimeError("Descending stair query outside actual finite collision map")
        rows, edge, drop, origin = self._columns(xy)
        rel = xy[..., 1] - edge
        step = torch.where(
            rel < 0,
            torch.zeros_like(rel),
            (torch.floor(rel / self.tread) + 1.0).clamp(0.0, float(self.steps)),
        )
        height = origin[..., 2] - step * drop
        if self.base is None:
            return height, torch.zeros_like(xy)
        z, gradient = self.base.sample(xy, check=False)
        return torch.where(rows, height, z), torch.where(rows[..., None], 0.0, gradient)


def setup(env):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    slots = torch.tensor(env.stage_spec["sampling_slots"], device=env.device)
    families = env.stage_spec["terrain_families"]
    rows = torch.tensor([x == "stair_down_10" for x in families], device=env.device)[slots]
    env.motion_stair_down_rows = rows
    if not bool(rows.any()):
        return
    drop_m = float(env.stage_spec["stair_down_drop_m"])
    origins = env.scene.env_origins
    origins[rows, 2] = 0.0
    env.DR_static_ground_angle[rows] = 0.0
    env.DR_static_ground_normal[rows] = origins.new_tensor([0.0, 0.0, 1.0])
    edges = origins[:, 1] + v4.STAIR_DOWN_EDGE_M
    drops = origins.new_full((env.num_envs,), drop_m)

    stage = env.sim.stage
    plane_groups = [
        UsdPhysics.CollisionGroup(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.CollisionGroup) and "plane_" in str(p.GetPath())
    ]
    positions = origins.cpu().tolist()
    width = v4.STAIR_DOWN_WIDTH_M
    tread = v4.STAIR_DOWN_TREAD_M
    steps = v4.STAIR_DOWN_COUNT
    upper_back = 3.0
    edge_off = v4.STAIR_DOWN_EDGE_M
    lower_len = v4.STAIR_DOWN_LOWER_LEN_M
    total_drop = steps * drop_m
    z_bottom = -total_drop - 0.20

    for i in rows.nonzero(as_tuple=True)[0].cpu().tolist():
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{i}")
        for plane in plane_groups:
            plane.GetFilteredGroupsRel().RemoveTarget(group.GetPath())
            group.GetFilteredGroupsRel().RemoveTarget(plane.GetPath())
        path = f"/World/MotionStairDown/row_{i}"
        UsdGeom.Xform.Define(stage, path)
        x, y, z = positions[i]
        # Watertight solid boxes extending to z_bottom so risers have zero gaps.
        upper_len = upper_back + edge_off
        upper_h = 0.0 - z_bottom
        boxes = [
            (
                "upper",
                [x, y + (edge_off - upper_back) / 2, z + z_bottom + upper_h / 2],
                [width, upper_len, upper_h],
            )
        ]
        for k in range(1, steps + 1):
            top = -k * drop_m
            box_h = top - z_bottom
            y_center = y + edge_off + (k - 0.5) * tread
            boxes.append(
                (f"step_{k}", [x, y_center, z + z_bottom + box_h / 2], [width, tread, box_h])
            )
        lower_top = -total_drop
        lower_h = lower_top - z_bottom
        boxes.append(
            (
                "lower",
                [x, y + edge_off + steps * tread + lower_len / 2, z + z_bottom + lower_h / 2],
                [width, lower_len, lower_h],
            )
        )
        for name, center, size in boxes:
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
    env.motion_surface = DescendingStairSurface(base, rows, edges, drops, origins=origins)
    if base is None:
        env.motion_flat_terrain = ~rows
        env.motion_terrain_ids = env.motion_surface.family_ids
        env.motion_road_exit = torch.zeros_like(rows)
        env.motion_terrain_height_valid = torch.ones_like(rows)
    else:
        env.motion_flat_terrain &= ~rows
        env.motion_terrain_ids = env.motion_surface.family_ids
    env.motion_stair_down_edges = edges
    env.motion_stair_down_drops = drops
    env.motion_stair_down_readback = dict(
        version="motion040_isaac_stair_down_10_triangle_boxes_v1",
        rows=int(rows.sum()),
        steps=steps,
        tread_m=tread,
        drop_per_step_m=drop_m,
        total_drop_m=round(total_drop, 4),
        width_m=width,
        upper_runway_m=edge_off,
        lower_platform_m=lower_len,
        collision="watertight static triangle boxes; per-environment inverted groups; not a heightfield",
        Actor_terrain_oracle=False,
    )


def reset_position(env, ids):
    if not hasattr(env, "motion_stair_down_rows"):
        return
    selected = ids[env.motion_stair_down_rows[ids]]
    if not len(selected):
        return
    from runtime_support import noise

    pose = torch.cat(
        (env.robot.data.root_pos_w.torch[selected], env.robot.data.root_quat_w.torch[selected]), -1
    ).clone()
    counter = env.motion_timing.dr.episodes[selected] + 1
    jitter = noise(counter, selected, 2, 24809)
    pose[:, 0] = env.scene.env_origins[selected, 0] + 0.15 * jitter[:, 0]
    pose[:, 1] = env.scene.env_origins[selected, 1] + 0.15 * jitter[:, 1]
    env.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=selected.to(torch.int32))
    env._motion_reset_epoch = getattr(env, "_motion_reset_epoch", 0) + 1
