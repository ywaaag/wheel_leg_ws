"""Static H1 USD collision and matching height queries, before sim.reset()."""

import re

import torch

from native_stand.artifacts.io import file_sha256
from native_stand.simulation.terrain_surface import TriangleRoads


def align_reset_height(env, ids):
    """Translate a NEW rough reset to actual floor, without changing joints/velocities."""
    data = env.robot.data
    if hasattr(env, "motion_stair_rows"):
        from .stair_scene import reset_position

        reset_position(env, ids)
    rough = ~env.motion_flat_terrain[ids]
    if (downhill := getattr(env, "motion_downhill_risers", None)) is not None:
        # The downhill closed-chain reset writes position + ground lift once.
        rough &= downhill[ids] == 0
    selected = ids[rough]
    if len(selected):
        xy = data.root_pos_w.torch[:, :2]
        if not bool(env.motion_surface.contains(xy)[selected].all()):
            raise RuntimeError("Rough reset is outside actual collision terrain")
        ground, _ = env.motion_surface.sample(xy, check=False)
        pose = torch.cat((data.root_pos_w.torch[selected], data.root_quat_w.torch[selected]), -1)
        pose[:, 2] += ground[selected] - env.scene.env_origins[selected, 2]
        env.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=selected.to(torch.int32))


def setup(env, config, *, separate_families=()):
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    from native_stand.simulation.terrain_layout import tile_offsets, validate

    validate(config)
    stage = env.sim.stage
    slots = torch.tensor(env.stage_spec["sampling_slots"], device=env.device)
    families = config["families"]
    rows = env.stage_spec["terrain_families"]
    separate = ("flat", "stair020", *separate_families)
    ids = torch.tensor(
        [0 if x in separate else families.index(x) + 1 for x in rows], device=env.device
    )[slots]
    arrays = []
    for row in config["assets"]:
        for key in ("usd", "heights"):
            ref = row[key]
            if file_sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("terrain source SHA changed")
        with np.load(row["heights"]["path"], allow_pickle=False) as data:
            h = data["height_m"]
            if h.shape != (
                round(config["width_m"] / config["cell_m"]) + 1,
                round(config["length_m"] / config["cell_m"]) + 1,
            ):
                raise ValueError(
                    "Authored triangle query dimensions differ from terrain declaration"
                )
            if config.get("lateral_repetitions", 1) > 1 and (
                not np.array_equal(h[0], h[-1]) or not np.array_equal(h[:, 0], h[:, -1])
            ):
                raise ValueError("Tiled collision assets are not seam matched")
            arrays.append(torch.as_tensor(h, device=env.device, dtype=torch.float32))
    heights = torch.stack([torch.zeros_like(arrays[0]), *arrays])
    # Rough lanes have no additional slope plane; their relief is the terrain.
    rough = ids > 0
    env.DR_static_ground_angle[rough] = 0
    env.DR_static_ground_normal[rough] = ids.new_tensor([0, 0, 1]).float()
    env.scene.env_origins[rough, 2] = 0
    road_origins = env.scene.env_origins
    from native_stand.tasks.motion.unified_level import AUDITED_OUTCOME_VERSIONS, OUTCOME_PROGRAMS

    if env.stage_spec.get("command_program_version") in OUTCOME_PROGRAMS:
        # A reverse row starts the same distance inside the far end of the
        # same road. Collision and exact triangle height use the same shift.
        road_origins = road_origins.clone()
        reverse = rough & (road_origins.new_tensor(env.stage_spec["commands"])[slots, 0] < 0)
        extent = config["length_m"] * config["repetitions"]
        road_origins[:, 1] -= reverse * (extent - 2 * config["spawn_x_m"])
    groups = [
        UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{i}")
        for i in range(env.num_envs)
    ]
    plane_groups = [
        UsdPhysics.CollisionGroup(prim)
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.CollisionGroup) and "plane_" in str(prim.GetPath())
    ]
    audited = env.stage_spec.get("outcome_scoring_version") in AUDITED_OUTCOME_VERSIONS
    contact_filters = {}
    offsets = tile_offsets(config)
    for i, family in enumerate(ids.cpu().tolist()):
        if family == 0:
            continue
        # Remove both directions of plane membership; keep env self-collision.
        group_path = groups[i].GetPath()
        for plane_group in plane_groups:
            plane_group.GetFilteredGroupsRel().RemoveTarget(group_path)
            groups[i].GetFilteredGroupsRel().RemoveTarget(plane_group.GetPath())
        road_path = f"/World/MotionRoads/road_{i}"
        root = UsdGeom.Xform.Define(stage, road_path)
        origin = road_origins[i].cpu().tolist()
        root.AddTranslateOp().Set(Gf.Vec3d(origin[0], origin[1] - config["spawn_x_m"], origin[2]))
        root.AddRotateZOp().Set(90.0)
        from pxr import UsdShade

        UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(
            UsdShade.Material.Get(stage, env.cfg.ground_material_path),
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            materialPurpose="physics",
        )
        for k, offset in enumerate(offsets):
            path = road_path + f"/tile_{k}"
            tile = UsdGeom.Xform.Define(stage, path)
            tile.GetPrim().GetReferences().AddReference(config["assets"][family - 1]["usd"]["path"])
            tile.AddTranslateOp(opSuffix="repeat").Set(Gf.Vec3d(*offset))
            # The verified USD already authors triangle CollisionAPI. Share its
            # prototype; do not expand/copy every mesh in Python.
            tile.GetPrim().SetInstanceable(True)
        if audited:
            colliders = tuple(
                str(prim.GetPath())
                for prim in Usd.PrimRange(root.GetPrim(), Usd.TraverseInstanceProxies())
                if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
            )
            if len(colliders) != len(offsets):
                raise ValueError("H1 contact filters require one native collision mesh per tile")
            contact_filters[i] = colliders
        collision = UsdPhysics.CollisionGroup.Define(stage, road_path + "/collision_group")
        collection = Usd.CollectionAPI.Apply(collision.GetPrim(), "colliders")
        collection.CreateExpansionRuleAttr("expandPrims")
        collection.CreateIncludesRel().AddTarget(Sdf.Path(road_path))
        collision.CreateFilteredGroupsRel().AddTarget(group_path)
        groups[i].CreateFilteredGroupsRel().AddTarget(collision.GetPath())
    env.motion_surface = TriangleRoads(
        heights,
        road_origins,
        env.DR_static_ground_normal,
        ids,
        cell=config["cell_m"],
        length=config["length_m"],
        width=config["width_m"],
        repetitions=config["repetitions"],
        spawn_x=config["spawn_x_m"],
        lateral_repetitions=config.get("lateral_repetitions", 1),
    )
    env.motion_flat_terrain = ids == 0
    env.motion_terrain_ids = ids
    env.motion_road_exit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    env.motion_terrain_height_valid = torch.ones_like(env.motion_road_exit)
    env.motion_terrain_config = config
    if audited:
        env.motion_road_contact_filters = contact_filters
    env.motion_terrain_readback = dict(
        families=families,
        rows=ids.cpu().tolist(),
        duplicate_plane_disabled=True,
        static_triangle_mesh=True,
        collision_approximation="none",
        height_query="same NPZ triangle diagonal; asset x mapped to world+Y",
        extent_m=[
            config["length_m"] * config["repetitions"],
            config["width_m"] * config.get("lateral_repetitions", 1),
        ],
        tile_instances_per_rough_env=len(offsets),
        instance_prototypes_shared=True,
        stage_mesh_count=sum(
            p.IsA(UsdGeom.Mesh) and str(p.GetPath()).startswith("/World/MotionRoads")
            for p in stage.Traverse(Usd.TraverseInstanceProxies())
        ),
    )


class RoadBodyContacts:
    """Native body forces filtered to the ground that owns each row."""

    def __init__(self, env, body_columns, *, filters=None):
        from isaaclab_physx.physics import PhysxManager

        if filters is None:
            filters = env.motion_road_contact_filters
        rows = sorted(filters)
        names = tuple(env.sensor.body_names[i] for i in body_columns.tolist())
        paths = {}
        for path in env.sensor.body_physx_view.prim_paths:
            row = int(re.search(r"/env_(\d+)/", path)[1])
            name = path.rsplit("/", 1)[-1]
            if row in filters and name in names:
                paths[path] = (row, name)
        widths = {len(paths) for paths in filters.values()}
        if (
            len(widths) != 1
            or not next(iter(widths))
            or not names
            or len(paths) != len(rows) * len(names)
            or set(paths.values()) != {(row, name) for row in rows for name in names}
        ):
            raise RuntimeError("H1 body/lane contact coverage differs")
        self.view = PhysxManager.get_physics_sim_view().create_rigid_contact_view(
            list(paths), filter_patterns=[list(filters[paths[p][0]]) for p in paths]
        )
        actual = list(self.view.sensor_paths)
        if (
            self.view.sensor_count != len(paths)
            or self.view.filter_count != next(iter(widths))
            or set(actual) != paths.keys()
            or [
                (entries,) if isinstance(entries, str) else tuple(entries)
                for entries in self.view.filter_paths
            ]
            != [filters[paths[p][0]] for p in actual]
        ):
            raise RuntimeError("PhysX H1 contact view is not isolated by lane")
        order = {paths[p]: i for i, p in enumerate(actual)}
        self.ids = torch.tensor(rows, dtype=torch.long, device=env.device)
        self.body = self.ids.new_tensor([[order[row, name] for name in names] for row in rows])
        self.dt = env.physics_dt

    def read(self):
        forces, invalid = self.forces()
        # Magnitudes are added only across tiles of the same body. No net-force
        # cancellation between separate tiles and no robot self-contact.
        peak = forces.norm(dim=-1).sum(dim=-1).amax(dim=-1)
        return peak, invalid

    def forces(self):
        from .contact_materials import physics_tensor

        pairs = physics_tensor(self.view.get_contact_force_matrix(dt=self.dt))
        forces = pairs.reshape(self.view.sensor_count, self.view.filter_count, 3)[self.body]
        invalid = ~torch.isfinite(forces).all(dim=(1, 2, 3))
        return forces, invalid


def flat_plane_filters(env, rows):
    """Resolve the sole native ground in each selected row's collision group."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = env.sim.stage
    filters = {}
    for row in rows:
        group = UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/env_{row}")
        members = group.GetFilteredGroupsRel().GetTargets()
        (plane,) = [p for p in members if p.name.startswith("plane_")]
        collider_group = UsdPhysics.CollisionGroup.Get(stage, plane)
        (prim,) = (
            Usd.CollectionAPI.Get(collider_group.GetPrim(), "colliders")
            .GetIncludesRel()
            .GetTargets()
        )
        if not UsdGeom.Plane.Get(stage, prim) or len(members) != 2:
            raise RuntimeError("M09 must read contact against its assigned native flat plane")
        filters[row] = (str(prim),)
    return filters
