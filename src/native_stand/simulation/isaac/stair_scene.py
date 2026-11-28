"""Static per-row triangulated stair boxes and lower floors."""

from __future__ import annotations

import torch


def configure_solver(cfg, solver):
    """Modify the spawned Stair clone only, preserving the authored limits."""
    props = cfg.robot_cfg.spawn.articulation_props
    if props is None:
        raise ValueError("Stair needs explicit articulation properties")
    props.solver_position_iteration_count = solver["position_iterations"]
    props.solver_velocity_iteration_count = solver["velocity_iterations"]


def solver_readback(env, solver):
    from pxr import Usd, UsdPhysics

    stage = env.sim.stage
    robot = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    roots = [p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError("Cannot verify the Stair articulation solver")
    link = roots[0]
    scene = stage.GetPrimAtPath(env.sim.cfg.physics_prim_path)
    if scene.GetAttribute("physxScene:solverType").Get() != "TGS":
        raise ValueError("Stair impact solver requires PhysX TGS")
    actual = {"version": solver["version"], "solver_type": "TGS"}
    for axis in ("position", "velocity"):
        key = axis + "_iterations"
        value = link.GetAttribute(f"physxArticulation:solver{axis.title()}IterationCount").Get()
        maximum = scene.GetAttribute(f"physxScene:max{axis.title()}IterationCount").Get()
        minimum = scene.GetAttribute(f"physxScene:min{axis.title()}IterationCount").Get()
        if (
            value != solver[key]
            or minimum is None
            or maximum is None
            or not minimum <= value <= maximum
        ):
            raise ValueError("Stair PhysX articulation iterations differ: " + axis)
        actual[key] = value
    return actual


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
    """Exact top surfaces inside the episode lanes, also when a plane is wider."""

    def __init__(self, base, stair, edges, rise, *, origins=None, relay=None):
        self.base, self.stair, self.edges, self.rise = base, stair, edges, rise
        self.first_depth = 5.0 if relay is None else relay["first_tread_m"]
        self.second_depth = 5.0 if relay is not None and relay["risers"] == 2 else 0.0
        self.finite_flat = relay is not None
        self.origins = base.origins if base is not None else origins
        if base is None and not self.finite_flat and not bool(stair.all()):
            raise ValueError("Standalone stair mesh must cover every environment")
        self.family_ids = (
            stair.long() * 5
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
            & (xy[..., 1] <= edge + self.first_depth + self.second_depth - margin)
            & torch.isfinite(xy).all(-1)
        )
        if self.finite_flat:
            wide = ((xy - origin[..., :2]).abs() <= xy.new_tensor([2.5, 34.0]) - margin).all(
                -1
            ) & torch.isfinite(xy).all(-1)
            valid = torch.where(stair, valid, wide)
        if self.base is None:
            return valid
        return torch.where(stair, valid, self.base.contains(xy, margin=margin))

    def sample(self, xy, *, check=True):
        if check and not bool(self.contains(xy).all()):
            raise RuntimeError("Stair query outside actual finite collision map")
        stair, edge, rise, origin = self._columns(xy)
        forward = xy[..., 1]
        height = origin[..., 2] + (stair & (forward >= edge)) * rise
        if self.second_depth:
            height = height + (stair & (forward >= edge + self.first_depth)) * rise
        if self.base is None:
            return height, torch.zeros_like(xy)
        z, gradient = self.base.sample(xy, check=False)
        return torch.where(stair, height, z), torch.where(stair[..., None], 0, gradient)


def _rehearsal_plane_readback(env, stage, plane_groups, rows):
    """Verify the restored Motion floor and its reciprocal PhysX group membership."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    scene = stage.GetPrimAtPath(env.sim.cfg.physics_prim_path)
    if not PhysxSchema.PhysxSceneAPI(scene).GetInvertCollisionGroupFilterAttr().Get():
        raise RuntimeError("Rehearsal Plane requires the existing inverted collision groups")
    groups = {group.GetPath(): group for group in plane_groups}
    members = {
        path: set(group.GetFilteredGroupsRel().GetTargets()) for path, group in groups.items()
    }
    planes = set()
    for row in rows:
        actor_group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{row}")
        targets = set(actor_group.GetFilteredGroupsRel().GetTargets()) - {actor_group.GetPath()}
        if len(targets) != 1 or not targets <= groups.keys():
            raise RuntimeError("A Motion rehearsal row must see only its native Plane")
        (path,) = targets
        if actor_group.GetPath() not in members[path]:
            raise RuntimeError("Rehearsal Plane collision group is not reciprocal")
        if stage.GetPrimAtPath(f"/World/MotionStairs/row_{row}").IsValid():
            raise RuntimeError("A rehearsal row must not retain a second ground mesh")
        (plane,) = (
            Usd.CollectionAPI(groups[path].GetPrim(), "colliders").GetIncludesRel().GetTargets()
        )
        planes.add(plane)
    (path,) = planes  # This version uses only the horizontal z=0 Motion floor.
    prim = stage.GetPrimAtPath(path)
    if (
        not prim.IsA(UsdGeom.Plane)
        or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        or UsdGeom.Plane(prim).GetAxisAttr().Get() != "Z"
        or not Gf.IsClose(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
            Gf.Matrix4d(1.0),
            1e-7,
        )
        or str(UsdShade.MaterialBindingAPI(prim).GetDirectBinding("physics").GetMaterialPath())
        != env.cfg.ground_material_path
    ):
        raise RuntimeError("Actual Motion rehearsal ground is not the original z=0 Plane")
    return {
        "kind": "native_plane",
        "prim_path": str(path),
        "rows": len(rows),
        "z_m": 0.0,
        "material_path": env.cfg.ground_material_path,
        "collision_membership_verified": True,
        "episode_lane_bounds_retained": True,
    }


def setup(env, config):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    from native_stand.simulation.stair_scene import load_scene

    load_scene(config)  # original USD, metadata and MJCF SHA, dimensions and orientation
    slots = torch.tensor(env.stage_spec["sampling_slots"], device=env.device)
    stair = torch.tensor(
        [x == "stair020" for x in env.stage_spec["terrain_families"]], device=env.device
    )[slots]
    env.motion_stair_rows = stair
    relay = env.stage_spec.get("stair_relay_geometry")
    if relay is not None:
        env.motion_stair_slots = slots
        env.motion_stair_rehearsal = slots >= 2
    first_depth = 5.0 if relay is None else relay["first_tread_m"]
    second_depth = 5.0 if relay is not None and relay["risers"] == 2 else 0.0
    native_rehearsal = relay is not None and relay.get("rehearsal_ground") == "native_plane"
    slab = stair if relay is None else torch.ones_like(stair)
    if native_rehearsal:
        # The lower floor for stair and matched-control lanes stays a triangle
        # mesh. Only the unrelated Motion rehearsal cohort keeps its Plane.
        slab &= ~env.motion_stair_rehearsal
    origins = env.scene.env_origins
    origins[slab, 2] = 0
    env.DR_static_ground_angle[slab] = 0
    env.DR_static_ground_normal[slab] = origins.new_tensor([0, 0, 1])
    edge = origins[:, 1] + 4.5
    rise = origins.new_full((env.num_envs,), env.stage_spec["stair_rise_m"])
    stage = env.sim.stage
    plane_groups = [
        UsdPhysics.CollisionGroup(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.CollisionGroup) and "plane_" in str(p.GetPath())
    ]
    positions = origins.cpu().tolist()
    enabled = stair.cpu().tolist()
    height = float(rise[0])
    for i in slab.nonzero(as_tuple=True)[0].cpu().tolist():
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{i}")
        for plane in plane_groups:
            plane.GetFilteredGroupsRel().RemoveTarget(group.GetPath())
            group.GetFilteredGroupsRel().RemoveTarget(plane.GetPath())
        path = f"/World/MotionStairs/row_{i}"
        UsdGeom.Xform.Define(stage, path)
        x, y, z = positions[i]
        full_depth = 6 + first_depth + second_depth
        boxes = (
            [("approach", [x, y, z - 0.05], [5, 68.0, 0.1])]
            if relay is not None and not enabled[i]
            else [("approach", [x, y - 1.5 + full_depth / 2, z - 0.05], [5, full_depth, 0.1])]
        )
        if enabled[i]:
            boxes.append(
                ("step", [x, y + 4.5 + first_depth / 2, z + height / 2], [5, first_depth, height])
            )
            if second_depth:
                boxes.append(
                    (
                        "step_2",
                        [x, y + 4.5 + first_depth + second_depth / 2, z + height],
                        [5, second_depth, 2 * height],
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
    env.motion_surface = StairSurface(base, stair, edge, rise, origins=origins, relay=relay)
    if base is None:
        env.motion_flat_terrain = ~stair
        env.motion_terrain_ids = env.motion_surface.family_ids
        env.motion_road_exit = torch.zeros_like(stair)
        env.motion_terrain_height_valid = torch.ones_like(stair)
    else:
        env.motion_flat_terrain &= ~stair
    env.motion_stair_edges = edge
    env.motion_stair_rise = rise
    env.motion_stair_first_depth = first_depth
    env.motion_stair_second_depth = second_depth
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
    if relay is not None:
        env.motion_stair_readback.update(
            version="isaac_stair_relay_boxes_v1",
            relay_geometry=relay,
            source_selection="same 20cm rise; explicit tread lengths and matched flat lanes",
        )
    if native_rehearsal:
        rows = env.motion_stair_rehearsal.nonzero(as_tuple=True)[0].cpu().tolist()
        if rows:
            env.motion_stair_readback["rehearsal_ground"] = _rehearsal_plane_readback(
                env, stage, plane_groups, rows
            )


def reset_position(env, ids):
    if "stair_relay_geometry" not in env.stage_spec:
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
        depth = low + (high - low) / 2 * (jitter[:, 1] + 1)
        if (near := env.stage_spec.get("stair_calibration_near")) is not None:
            draw = (jitter[:, 1] + 1) / 2
            n_stair = env.stage_spec["slot_counts"][0]
            local = torch.where(ids < n_stair, ids, ids - n_stair)
            depth = torch.where(local % 2 == 0, near[0] + (near[1] - near[0]) * draw, depth)
            if (far := env.stage_spec.get("stair_calibration_far")) is not None:
                long_depth = far[0] + (far[1] - far[0]) * draw
                depth = (
                    long_depth
                    if env.stage_spec.get("stair_calibration_far_only")
                    else torch.where(local % 4 == 3, long_depth, depth)
                )
        pose[:, 1] = env.motion_stair_edges[ids] - depth
    else:
        pose[:, 1] = (
            env.scene.env_origins[ids, 1]
            + phase.get("spawn_forward_offset_m", 0.0)
            + 0.30 * jitter[:, 1]
        )
    env.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids.to(torch.int32))
    env._motion_reset_epoch = getattr(env, "_motion_reset_epoch", 0) + 1
