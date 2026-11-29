"""Small PhysX scene/physical I/O consumer; runtime imports follow AppLauncher."""

from math import ceil, sqrt
from types import SimpleNamespace

import numpy as np
import torch

from native_stand.tasks.jump import launch_shape
from native_stand.tasks.jump.geometry import CHANNELS

from .jump_collision_readback import convex_clearance, guarded_clearance

ORDERED_TENSOR_IO = "ordered_torch_warp_reset_v1"
CLOSURE_SOLVER = "native_plane_tgs64_v1"
IMPACT_SOLVER = "native_plane_tgs128_v2"
_SOLVER_POSITION_ITERATIONS = {CLOSURE_SOLVER: 64, IMPACT_SOLVER: 128}

PHYSICAL_CONTRACT = {
    "version": "jump_PhysX_tiled_flat_ground_grid_coverage_v4",
    "support_timeout": "unavailable_estimate; undecided_contact_blocks_events",
    "ground_size_m": [128.0, 128.0, 0.1],
    "maximum_tile_side_m": 8.0,
    "env_spacing_m": 3.0,
    "minimum_spawn_floor_margin_m": 32.0,
    "ground_top_m": 0.0,
    "maximum_wheel_penetration_m": 0.001,
    "maximum_closure_residual_m": 0.002,
}


def _solver_contract(profile):
    return dict(
        version=profile,
        position_iterations=_SOLVER_POSITION_ITERATIONS[profile],
        velocity_iterations=8,
    )


def solver_only_transition(source, target, profile):
    """Match the precise solver change; all other physical fields stay identical."""
    if profile == CLOSURE_SOLVER:
        known_source = "solver" not in source
    elif profile == IMPACT_SOLVER:
        known_source = source.get("solver") == _solver_contract(CLOSURE_SOLVER)
    else:
        return False
    return (
        known_source
        and target.get("solver") == _solver_contract(profile)
        and {k: v for k, v in source.items() if k != "solver"}
        == {k: v for k, v in target.items() if k != "solver"}
    )


def physical_contract(
    envs, wheel_collision=None, ground=None, *, mechanical_stops=None, solver_profile=None
):
    """Keep every clone on tiled ground, including the outer rows of 4096."""
    result = dict(PHYSICAL_CONTRACT)
    grid_span = (ceil(sqrt(envs)) - 1) * result["env_spacing_m"]
    side = max(
        result["ground_size_m"][0],
        ceil((grid_span + 2 * result["minimum_spawn_floor_margin_m"]) / 8) * 8,
    )
    result["ground_size_m"] = [side, side, result["ground_size_m"][2]]
    if wheel_collision is not None:
        if wheel_collision not in ("wheel_convex30_v1", "wheel_convex30_cooked_v1"):
            raise ValueError("Unsupported Jump wheel collision contract")
        result.update(
            version="jump_PhysX_wheel_convex30_guard_v6",
            clearance_reference="minimum_original_cylinder_and_convex30",
            wheel_collision="circumscribed_convex30",
            wheel_radial_envelope_error_bound_m=0.000331,
        )
        if wheel_collision == "wheel_convex30_cooked_v1":
            result.update(
                version="jump_PhysX_wheel_convex30_cooked_guard_v6",
                clearance_reference="minimum_original_cylinder_and_actual_cooked_hull",
                collision_guard="analytic_cylinder_and_actual_cooked_hull; unchanged_1mm_limit",
            )
    if ground is not None:
        if ground != "native_plane_v1" or wheel_collision is not None:
            raise ValueError("Native Plane requires original Cylinder wheel collision")
        result.update(
            version="jump_PhysX_native_plane_cylinder_v7",
            ground_collision="native_static_plane",
            ground_size_m=[500.0, 500.0, 0.0],
            ground_contact_readback="net_forces_no_self_or_cross_environment_collision",
        )
    if mechanical_stops is not None:
        if ground != "native_plane_v1":
            raise ValueError("Jump knee stops are validated with the native Plane")
        result["mechanical_stops"] = mechanical_stops
    if solver_profile is not None:
        if (
            solver_profile not in _SOLVER_POSITION_ITERATIONS
            or ground != "native_plane_v1"
            or mechanical_stops is None
        ):
            raise ValueError("Unsupported Jump closed-chain solver profile")
        result["solver"] = _solver_contract(solver_profile)
    return result


class PhysicalReadbackError(RuntimeError):
    def __init__(self, message, field, index):
        super().__init__(message)
        self.field = field
        self.index = tuple(int(i) for i in index)


def validate_physical_measurement(measured):
    """Reject broken contact/constraint geometry before it becomes PPO evidence.

    Consume the existing host readback; no additional device transfer or step.
    Falling, non-wheel contacts and zero task success remain normal task events.
    """
    for name, values in measured.items():
        finite = np.isfinite(values)
        if not finite.all():
            index = np.unravel_index(np.argmin(finite), finite.shape)
            raise PhysicalReadbackError(f"Jump PhysX nonfinite readback: {name}", name, index)
    gap = guarded_clearance(measured)
    penetration = -float(gap.min())
    closure = measured["closure"]
    residual = float(closure.max())
    if penetration > PHYSICAL_CONTRACT["maximum_wheel_penetration_m"]:
        index = np.unravel_index(gap.argmin(), gap.shape)
        raise PhysicalReadbackError(
            f"Jump PhysX wheel penetration {penetration:.9g}m", "guarded_clearance", index
        )
    if residual > PHYSICAL_CONTRACT["maximum_closure_residual_m"]:
        index = np.unravel_index(closure.argmax(), closure.shape)
        raise PhysicalReadbackError(
            f"Jump PhysX closure residual {residual:.9g}m", "closure", index
        )


def solver_readback(sim, solver):
    from pxr import Usd, UsdPhysics

    stage = sim.stage
    robot = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    roots = [p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError("Cannot verify the Jump articulation solver")
    prim = roots[0]
    scene = stage.GetPrimAtPath(sim.cfg.physics_prim_path)
    result = dict(
        articulation=str(prim.GetPath()),
        solver_type=scene.GetAttribute("physxScene:solverType").Get(),
        position_iterations=prim.GetAttribute(
            "physxArticulation:solverPositionIterationCount"
        ).Get(),
        velocity_iterations=prim.GetAttribute(
            "physxArticulation:solverVelocityIterationCount"
        ).Get(),
    )
    for axis in ("position", "velocity"):
        key = axis + "_iterations"
        maximum = scene.GetAttribute(f"physxScene:max{axis.title()}IterationCount").Get()
        if result[key] != solver[key] or maximum is None or maximum < result[key]:
            raise ValueError("Jump articulation solver iterations differ: " + axis)
    if result["solver_type"] != "TGS":
        raise ValueError("The verified Jump closure profile requires TGS")
    return result


def tensor(value):
    if torch.is_tensor(value):
        return value
    return value.torch


def batched_joint_wrench(rotate, body_quat, parents, axes, anchors, effort, torques):
    """Rotate all six axes together; preserve source-order sums for the shared root."""
    vectors = rotate(body_quat.index_select(1, parents), axes.expand(len(effort), -1, -1))
    moments = vectors * effort.unsqueeze(-1)
    torques.zero_()
    for i, (parent, child, _) in enumerate(anchors):
        torques[:, parent].sub_(moments[:, i])
        torques[:, child].add_(moments[:, i])


def cylinder_bottom(center_z, axis_z, radius, half_height):
    vertical = axis_z.abs()
    return center_z - (
        half_height * vertical + radius * torch.sqrt((1 - vertical.square()).clamp_min(0))
    )


def wheel_convex_geometry(radius, half, axis):
    """Authored cylinder envelope, independent of USD or PhysX cooking."""
    a, b = (axis + 1) % 3, (axis + 2) % 3
    sides = 30
    radial = radius / np.cos(np.pi / sides)
    points = np.zeros((2 * sides, 3), dtype=float)
    angles = (np.arange(sides) + 0.5) * 2 * np.pi / sides
    for ring, z in enumerate((-half, half)):
        points[ring * sides : (ring + 1) * sides, axis] = z
        points[ring * sides : (ring + 1) * sides, a] = radial * np.cos(angles)
        points[ring * sides : (ring + 1) * sides, b] = radial * np.sin(angles)
    faces = [list(reversed(range(sides))), list(range(sides, 2 * sides))]
    faces += [[k, (k + 1) % sides, (k + 1) % sides + sides, k + sides] for k in range(sides)]
    return points, faces


def wheel_convex_body_points(shape):
    """The explicit collision vertices in the unchanged rigid-link frame."""
    points, _ = wheel_convex_geometry(shape["radius"], shape["half_height"], shape["axis"])
    frame = np.asarray(shape["body_frame"])
    return points @ frame[:3, :3].T + frame[:3, 3]


def author_wheel_convex_collision(stage, root):
    """Use an explicit circumscribed convex approximation of the wheel.

    The 30-sided polygon adds at most 331 micrometers to the 60 mm radius.
    This bounds authored geometry; the explicit cooked contract verifies the
    actual hull separately. Mass/COM/inertia, frames and sensor paths stay.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    paths = [
        p.GetPath()
        for p in Usd.PrimRange(stage.GetPrimAtPath(root))
        if p.IsA(UsdGeom.Cylinder) and "_wheel/collisions/" in str(p.GetPath())
    ]
    for path in paths:
        cylinder = UsdGeom.Cylinder(stage.GetPrimAtPath(path))
        radius, half = cylinder.GetRadiusAttr().Get(), cylinder.GetHeightAttr().Get() / 2
        axis = "XYZ".index(cylinder.GetAxisAttr().Get())
        points, faces = wheel_convex_geometry(radius, half, axis)
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return len(paths)


def spawn_native_plane(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Static native Plane as used by Motion; no asset download or thin box."""
    import isaaclab.sim as sim_utils
    from pxr import UsdGeom, UsdPhysics

    stage = sim_utils.get_current_stage()
    plane = UsdGeom.Plane.Define(stage, prim_path)
    plane.CreateAxisAttr("Z")
    plane.CreateWidthAttr(cfg.size[0])
    plane.CreateLengthAttr(cfg.size[1])
    if translation is not None:
        plane.AddTranslateOp().Set(translation)
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    material_path = prim_path + "/material"
    cfg.physics_material.func(material_path, cfg.physics_material)
    sim_utils.bind_physics_material(prim_path, material_path, stage=stage)
    return plane.GetPrim()


def ground_contact_forces(data, native_plane):
    """Net equals ground-only with self/cross-env collisions disabled and no props."""
    if native_plane:
        return tensor(data.net_forces_w)
    if data.force_matrix_w is None:
        raise RuntimeError("Actual filtered ground force matrix required")
    return tensor(data.force_matrix_w).sum(-2)


def spawn_tiled_ground(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Preserve the flat slab envelope using small convex contact shapes.

    A single 128m thin box loses wheel contacts in PhysX near touching resets.
    Tiles share one kinematic actor and one material; no overlapping surfaces.
    """
    import isaaclab.sim as sim_utils

    stage = sim_utils.get_current_stage()
    sim_utils.create_prim(
        prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage
    )
    material_path = prim_path + "/material"
    cfg.physics_material.func(material_path, cfg.physics_material)
    nx, ny = (
        int(np.ceil(size / PHYSICAL_CONTRACT["maximum_tile_side_m"])) for size in cfg.size[:2]
    )
    dx, dy = cfg.size[0] / nx, cfg.size[1] / ny
    tile_cfg = sim_utils.CuboidCfg(size=(dx, dy, cfg.size[2]), collision_props=cfg.collision_props)
    for x in range(nx):
        for y in range(ny):
            path = f"{prim_path}/tile_{x}_{y}"
            tile_cfg.func(
                path,
                tile_cfg,
                translation=(
                    (x + 0.5) * dx - cfg.size[0] / 2,
                    (y + 0.5) * dy - cfg.size[1] / 2,
                    0.0,
                ),
            )
            sim_utils.bind_physics_material(path + "/geometry/mesh", material_path, stage=stage)
    sim_utils.define_mass_properties(prim_path, cfg.mass_props, stage=stage)
    sim_utils.define_rigid_body_properties(prim_path, cfg.rigid_props, stage=stage)
    return stage.GetPrimAtPath(prim_path)


class TickDerivatives:
    """Differentiate only physical time; a partial reset changes selected rows."""

    def __init__(self, dt):
        self.dt = dt
        self.tick = None
        self.previous = self.acceleration = None

    def sample(self, tick, velocity):
        if self.tick is not None and tick < self.tick:
            raise ValueError("Physical tick moved backwards")
        if tick != self.tick:
            self.acceleration = (
                torch.zeros_like(velocity)
                if self.tick is None
                else (velocity - self.previous) / ((tick - self.tick) * self.dt)
            )
            self.previous = velocity.clone()
            self.tick = tick
        return self.acceleration

    def reset_rows(self, ids, tick, velocity):
        self.sample(tick, velocity)
        self.previous[ids] = velocity[ids]
        self.acceleration[ids] = 0


class IsaacScene:
    def __init__(
        self,
        job,
        description,
        springs,
        mechanics,
        V4,
        initial,
        *,
        physical_parameters_factory=None,
        measure_guides=False,
        relay_readback=False,
        relay_fast_tick=False,
        relay_light_motion_readback=False,
        measure_whole_height=False,
    ):
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import IdealPDActuatorCfg
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.utils import configclass
        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        from native_stand.simulation.jump_mechanical_stops import stop_record

        self.apply, self.inverse = quat_apply, quat_apply_inverse
        self.device, self.num_envs = job.runtime.device, job.runtime.envs
        self.relay_readback = relay_readback
        self.relay_fast_tick = relay_fast_tick
        self.relay_light_motion_readback = relay_light_motion_readback
        self._ordered_reset = job.assets.get("jump_isaac", {}).get("tensor_io") == ORDERED_TENSOR_IO
        self.job_asset = dict(job.assets["jump_bindings"]["asset"])
        stops = stop_record(job.assets)
        self.physical_contract = physical_contract(
            self.num_envs,
            job.assets.get("jump_wheel_collision"),
            job.assets.get("jump_ground"),
            mechanical_stops=stops,
            solver_profile=job.assets.get("jump_isaac", {}).get("solver_profile"),
        )
        self.dt = job.control.physics_dt_s
        shape_active = launch_shape.enabled(job)
        simulation = SimulationCfg(dt=self.dt, device=self.device, render_interval=10)
        self.sim = SimulationContext(simulation)
        solver = self.physical_contract.get("solver")

        native_plane = self.physical_contract.get("ground_collision") == "native_static_plane"
        material = sim_utils.RigidBodyMaterialCfg(
            static_friction=0.5, dynamic_friction=0.5, restitution=0.0
        )
        ground_spawn = (
            sim_utils.GroundPlaneCfg(
                func=spawn_native_plane, size=(500.0, 500.0), physics_material=material
            )
            if native_plane
            else sim_utils.CuboidCfg(
                func=spawn_tiled_ground,
                size=tuple(self.physical_contract["ground_size_m"]),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, disable_gravity=True
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                physics_material=material,
            )
        )

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/ground",
                collision_group=-1,
                spawn=ground_spawn,
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(0.0, 0.0, 0.0 if native_plane else -0.05)
                ),
            )
            robot = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=job.assets["jump_bindings"]["asset"]["path"],
                    activate_contact_sensors=True,
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=solver["position_iterations"]
                        if solver
                        else 32,
                        solver_velocity_iteration_count=solver["velocity_iterations"]
                        if solver
                        else 8,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0.0, 0.0, initial.root_support_height_m),
                    rot=(0.7071067811865476, 0.0, 0.0, 0.7071067811865476),
                    joint_pos=initial.q,
                    joint_vel={".*": 0.0},
                ),
                actuators={
                    "leg_motors": IdealPDActuatorCfg(
                        joint_names_expr=[CHANNELS[k] for k in (0, 1, 3, 4)],
                        effort_limit=40.0,
                        effort_limit_sim=40.0,
                        stiffness=0.0,
                        damping=0.0,
                    ),
                    "wheel_motors": IdealPDActuatorCfg(
                        joint_names_expr=[CHANNELS[k] for k in (2, 5)],
                        effort_limit=4.8,
                        effort_limit_sim=4.8,
                        stiffness=0.0,
                        damping=0.0,
                    ),
                    "passive_linkage": IdealPDActuatorCfg(
                        joint_names_expr=[
                            n
                            for n in mechanics["joint_names"]
                            if n not in CHANNELS and not n.startswith("guide_")
                        ],
                        effort_limit=0.0,
                        effort_limit_sim=0.0,
                        stiffness=0.0,
                        damping=0.0,
                    ),
                    "guide_wheels": IdealPDActuatorCfg(
                        joint_names_expr=[
                            n for n in mechanics["joint_names"] if n.startswith("guide_")
                        ],
                        effort_limit=0.0,
                        effort_limit_sim=0.0,
                        stiffness=0.0,
                        damping=0.0,
                    ),
                },
            )
            contact_forces = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/.*",
                history_length=0,
                update_period=0.001,
                filter_prim_paths_expr=[] if native_plane else ["/World/ground"],
            )

        scene_cfg = SceneCfg(
            num_envs=self.num_envs,
            env_spacing=self.physical_contract["env_spacing_m"],
            replicate_physics=True,
            filter_collisions=True,
        )
        self.scene = InteractiveScene(scene_cfg)
        self.minimum_floor_margin_m = float(
            (
                self.scene.env_origins.new_tensor(self.physical_contract["ground_size_m"][:2]) / 2
                - self.scene.env_origins[:, :2].abs()
            )
            .min()
            .item()
        )
        if self.minimum_floor_margin_m < self.physical_contract["minimum_spawn_floor_margin_m"]:
            raise ValueError("Jump clone grid exceeds the declared tiled ground margin")
        if self.physical_contract.get("wheel_collision"):
            count = author_wheel_convex_collision(sim_utils.get_current_stage(), "/World/envs")
            if count != 2 * self.num_envs:
                raise ValueError(f"Wheel convex collision row coverage {count}")
        self.robot = self.scene["robot"]
        self.sensor = self.scene["contact_forces"]
        self.cfg = SimpleNamespace(ground_dynamic_friction=0.5)
        self.sim.reset()
        self.ids = [self.robot.joint_names.index(n) for n in CHANNELS]
        self.all_ids = [self.robot.joint_names.index(n) for n in mechanics["joint_names"]]
        if set(self.robot.joint_names) != set(mechanics["joint_names"]):
            raise ValueError("Actual PhysX full articulation joint identity")
        effort_readback = None
        if shape_active or measure_guides:
            import warp as wp

            # Read the native engine, not the IsaacLab write-through cache.
            actual = wp.to_torch(self.robot.root_view.get_dof_max_forces())[:, self.ids]
            expected = actual.new_tensor(job.control.effort_limits_nm).expand_as(actual)
            if not torch.equal(actual, expected):
                raise ValueError(
                    "PhysX motor effort limits differ from the Jump launch shape profile"
                )
            effort_readback = dict(rows=self.num_envs, caps_nm=actual[0].cpu().tolist())
        stop_readback = None
        if stops is not None:
            authored = stops["joint_limits_rad"]
            described = {joint["name"]: joint["limits_rad"] for joint in description["joints"]}
            if any(described[name] != bounds for name, bounds in authored.items()):
                raise ValueError("Jump knee stop geometry description differs")
            indices = [self.robot.joint_names.index(name) for name in authored]
            actual = tensor(self.robot.data.joint_pos_limits)[:, indices]
            expected = actual.new_tensor(list(authored.values()))
            if not torch.allclose(actual, expected.expand_as(actual), rtol=0, atol=1e-6):
                raise ValueError("PhysX did not load the authored hard knee stops in every clone")
            stop_readback = dict(rows=self.num_envs, limits_rad=authored)
        self.body_ids = {n: i for i, n in enumerate(self.robot.body_names)}
        self.root = self.body_ids["robot"]
        self.guide_cylinders = None
        if shape_active or measure_guides:
            guides = [
                g for g in description["collision_shapes"] if g["body"].startswith("guide_wheel_")
            ]
            if (
                len(guides) != 24
                or len({g["body"] for g in guides}) != 24
                or any(g["kind"] != "Cylinder" for g in guides)
            ):
                raise ValueError("Jump launch shape needs all 24 authored guide-wheel cylinders")
            frames = np.asarray([g["body_frame"] for g in guides])
            self.guide_cylinders = (
                [self.body_ids[g["body"]] for g in guides],
                torch.as_tensor(frames[:, :3, 3], dtype=torch.float32, device=self.device),
                torch.as_tensor(
                    np.stack([f[:3, g["axis"]] for f, g in zip(frames, guides, strict=True)]),
                    dtype=torch.float32,
                    device=self.device,
                ),
                torch.tensor([g["radius"] for g in guides], device=self.device),
                torch.tensor([g["half_height"] for g in guides], device=self.device),
            )
            self.guide_sensor_ids = [self.sensor.body_names.index(g["body"]) for g in guides]
        self.wheel_ids = [self.body_ids[side + "_wheel"] for side in ("left", "right")]
        self.whole_height = None
        if measure_whole_height:
            from .jump_body_clearance import load_clearance

            if not (native_plane and relay_readback and measure_guides):
                raise ValueError("Whole Jump height requires the flat relay readback")
            self.whole_height = load_clearance(
                self.job_asset["path"],
                description,
                self.robot.body_names,
                rows=self.num_envs,
                device=self.device,
            )
            coverage = self.whole_height.coverage
            if (coverage["rigid_bodies"], coverage["colliders"], coverage["CAD_links"]) != (
                39,
                40,
                15,
            ):
                raise ValueError(f"Jump v8 full geometry coverage differs: {coverage}")
            self.whole_wheel_ids = torch.tensor(self.wheel_ids, device=self.device)
            self.whole_guide_ids = torch.tensor(self.guide_cylinders[0], device=self.device)
        self.wheel_sensor_ids = [
            self.sensor.body_names.index(side + "_wheel") for side in ("left", "right")
        ]
        self.restricted_ids = [
            k
            for k, n in enumerate(self.sensor.body_names)
            if n not in ("left_wheel", "right_wheel") and not n.startswith("guide_wheel_")
        ]
        self.anchors = []
        by_name = {j["name"]: j for j in description["joints"]}
        for n in CHANNELS:
            j = by_name[n]
            axis = np.asarray(j["frame0"])[:3, j["axis"]]
            self.anchors.append(
                (
                    self.body_ids[j["parent"]],
                    self.body_ids[j["child"]],
                    torch.tensor(axis, dtype=torch.float32, device=self.device),
                )
            )
        if relay_fast_tick:
            self.device_joint_ids = torch.tensor(self.ids, device=self.device, dtype=torch.int32)
            self.effort_parents = torch.tensor([p for p, _, _ in self.anchors], device=self.device)
            self.effort_axes = torch.stack([x for _, _, x in self.anchors])
        if relay_light_motion_readback:
            self.device_wheel_sensors = torch.tensor(self.wheel_sensor_ids, device=self.device)
            self.device_restricted_sensors = torch.tensor(self.restricted_ids, device=self.device)
            self.device_guide_sensors = (
                torch.tensor(self.guide_sensor_ids, device=self.device)
                if self.guide_cylinders is not None
                else None
            )
        self.leg_anchors = [
            (
                self.body_ids[by_name[side + "_hip_pitch"]["parent"]],
                torch.tensor(
                    by_name[side + "_hip_pitch"]["frame0_local_position"],
                    dtype=torch.float32,
                    device=self.device,
                ),
            )
            for side in ("left", "right")
        ]
        self.spring_anchors = [
            [
                (
                    self.body_ids[a["body"].rsplit("/", 1)[-1]],
                    torch.tensor(a["local_m"], dtype=torch.float32, device=self.device),
                )
                for a in spring["anchors"]
            ]
            for spring in springs
        ]
        self.loop_anchors = [
            [
                (
                    self.body_ids[j["parent"]],
                    torch.tensor(j["anchor0"], dtype=torch.float32, device=self.device),
                ),
                (
                    self.body_ids[j["child"]],
                    torch.tensor(j["anchor1"], dtype=torch.float32, device=self.device),
                ),
            ]
            for j in description["loops"]
        ]
        self.geometry = description
        self.world_down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
        self.world_up = -self.world_down
        self.wheel_cylinders = []
        for body in self.wheel_ids:
            shape = next(
                g
                for g in description["collision_shapes"]
                if g["body"] == self.robot.body_names[body] and g["kind"] == "Cylinder"
            )
            frame = np.asarray(shape["body_frame"])
            self.wheel_cylinders.append(
                (
                    body,
                    self.world_down.new_tensor(frame[:3, 3]),
                    self.world_down.new_tensor(frame[:3, shape["axis"]]),
                    shape["radius"],
                    shape["half_height"],
                )
            )
        if self.relay_readback:
            pairs = [
                anchor for pair in (*self.spring_anchors, *self.loop_anchors) for anchor in pair
            ]
            self.anchor_pair_bodies = torch.tensor([body for body, _ in pairs], device=self.device)
            self.anchor_pair_locals = torch.stack(tuple(local for _, local in pairs))
        self.wheel_convex_points = {}
        if (
            self.physical_contract.get("clearance_reference")
            == "minimum_original_cylinder_and_convex30"
        ):
            for body in self.wheel_ids:
                shape = next(
                    g
                    for g in description["collision_shapes"]
                    if g["body"] == self.robot.body_names[body] and g["kind"] == "Cylinder"
                )
                self.wheel_convex_points[body] = torch.tensor(
                    wheel_convex_body_points(shape), dtype=torch.float32, device=self.device
                )
        if relay_light_motion_readback:
            bodies, center, axis, radius, half = zip(*self.wheel_cylinders, strict=True)
            self.relay_wheel_guard = (
                torch.as_tensor(bodies, device=self.device),
                torch.stack((torch.stack(center), torch.stack(axis)), dim=1),
                self.world_down.new_tensor(radius),
                self.world_down.new_tensor(half),
            )
            if self.wheel_convex_points or not relay_readback:
                raise ValueError(
                    "Jump light Motion readback requires native cylinders and relay state"
                )
        from native_stand.simulation.recovery_isaac.physics import PhysicalParameters
        from native_stand.tasks.recovery.cubic_randomization import draw

        factory = physical_parameters_factory or PhysicalParameters
        self.physics = factory(self, V4, mechanics)
        self.physics.reset(
            torch.arange(self.num_envs, device=self.device),
            [draw(0.0, np.random.default_rng(0)) for _ in range(self.num_envs)],
        )
        self.forces = torch.zeros(self.num_envs, len(self.body_ids), 3, device=self.device)
        self.torques = torch.zeros_like(self.forces)
        self.derivatives = TickDerivatives(self.dt)
        self.actual_ticks = 0
        self.reset_epoch = 0
        self._cached = None
        from .jump_collision_readback import capture_collision_readback

        self.collision_readback, self.cooked_wheel_vertices = capture_collision_readback(
            self,
            cooked=self.physical_contract.get("collision_guard") is not None,
        )
        if stop_readback is not None:
            self.collision_readback["mechanical_stops"] = stop_readback
        if effort_readback is not None:
            self.collision_readback["motor_effort_limits"] = effort_readback
        if solver is not None:
            self.collision_readback["closed_chain_solver"] = solver_readback(self.sim, solver)

    def anchor(self, body, local):
        d = self.robot.data
        return tensor(d.body_pos_w)[:, body] + self.apply(
            tensor(d.body_quat_w)[:, body], local.expand(self.num_envs, -1)
        )

    def _relay_anchor_distances(self, body_pos, body_quat):
        points = body_pos.index_select(1, self.anchor_pair_bodies) + self.apply(
            body_quat.index_select(1, self.anchor_pair_bodies),
            self.anchor_pair_locals.expand(self.num_envs, -1, -1),
        )
        distance = (points[:, ::2] - points[:, 1::2]).norm(dim=-1)
        n = len(self.spring_anchors)
        return distance[:, :n], distance[:, n:]

    def reset(self, ids, requests, initial):
        rows = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        q = tensor(self.robot.data.default_joint_pos).index_select(0, rows)
        for name, value in initial.q.items():
            q[:, self.robot.joint_names.index(name)] = value
        root = tensor(self.robot.data.default_root_state).index_select(0, rows)
        root[:, :3] = self.scene.env_origins[rows]
        root[:, 2] += initial.root_support_height_m + root.new_tensor(
            [r["drop_m"] for r in requests]
        )
        root[:, 3:7] = root.new_tensor([0.7071067811865476, 0.0, 0.0, 0.7071067811865476])
        root[:, 7:] = 0
        self._write_reset_state(rows, root[:, :7], root[:, 7:], q, torch.zeros_like(q))

    def capture_relay_frame(self):
        """A same-pool kinematic reset seed; PhysX contact caches are not serialized."""
        data = self.robot.data
        return (
            tensor(data.root_link_pose_w).clone(),
            tensor(data.root_com_vel_w).clone(),
            tensor(data.joint_pos).clone(),
            tensor(data.joint_vel).clone(),
        )

    def reset_to_relay_frame(self, rows, frame, *, partial=False):
        self._write_reset_state(
            rows, *(tuple(value.index_select(0, rows) for value in frame) if partial else frame)
        )

    def _write_reset_state(self, rows, pose, com_velocity, joint_pos, joint_vel):
        self.reset_epoch += 1
        device_ids = rows.int()
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=device_ids)
        self.robot.write_root_com_velocity_to_sim_index(
            root_velocity=com_velocity, env_ids=device_ids
        )
        self.robot.write_joint_state_to_sim_index(
            position=joint_pos, velocity=joint_vel, env_ids=device_ids
        )
        self.scene.reset(device_ids)
        self.scene.write_data_to_sim()
        if self._ordered_reset:
            torch.cuda.synchronize(self.device)
        self.sim.forward()
        if self._ordered_reset:
            torch.cuda.synchronize(self.device)
        self.scene.update(self.dt)
        self.derivatives.reset_rows(
            rows,
            self.actual_ticks,
            torch.cat(
                (
                    tensor(self.robot.data.root_link_lin_vel_w),
                    tensor(self.robot.data.root_link_ang_vel_w),
                    tensor(self.robot.data.joint_vel)[:, self.all_ids],
                ),
                -1,
            ),
        )

    def apply_effort(self, motor, NET):
        if self.relay_fast_tick:
            ids = self.device_joint_ids
            q = tensor(self.robot.data.joint_vel).index_select(1, ids)
            passive = -self.physics.damping.index_select(1, ids) * q
            passive -= self.physics.coulomb.index_select(1, ids) * q.sign()
            self.robot.set_joint_effort_target_index(target=motor, joint_ids=ids)
            self.forces.zero_()
            batched_joint_wrench(
                self.apply,
                tensor(self.robot.data.body_quat_w),
                self.effort_parents,
                self.effort_axes,
                self.anchors,
                NET + passive,
                self.torques,
            )
        else:
            passive = self._apply_effort_reference(motor, NET)
        self.robot.set_external_force_and_torque(self.forces, self.torques, is_global=True)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)
        self.actual_ticks += 1
        return passive

    def _apply_effort_reference(self, motor, NET):
        q = tensor(self.robot.data.joint_vel)[:, self.ids]
        passive = -self.physics.damping[:, self.ids] * q - self.physics.coulomb[
            :, self.ids
        ] * torch.sign(q)
        self.robot.set_joint_effort_target_index(target=motor, joint_ids=self.ids)
        self.forces.zero_()
        self.torques.zero_()
        for channel, (parent, child, local) in enumerate(self.anchors):
            axis = self.apply(
                tensor(self.robot.data.body_quat_w)[:, parent], local.expand(self.num_envs, -1)
            )
            torque = axis * (NET[:, channel : channel + 1] + passive[:, channel : channel + 1])
            self.torques[:, parent] -= torque
            self.torques[:, child] += torque
        return passive

    def measured(self, *, motion_phase=None, pd_length=True, whole_height=False):
        # In Motion phases the geometric guards are still measured at 1 kHz.
        # Only reward/critic columns with no consumer at this tick are deferred.
        full = motion_phase is None
        key = (self.actual_ticks, self.reset_epoch, motion_phase, pd_length, whole_height)
        if self._cached is not None and self._cached[0] == key:
            return self._cached[1]
        d = self.robot.data
        light = not full and getattr(self, "relay_light_motion_readback", False)
        pos, quat = tensor(d.root_link_pos_w) - self.scene.env_origins, tensor(d.root_link_quat_w)
        # The compact Motion packet needs only the pose and angular rate.
        # Jump, terminal and v1 packets keep their established 13 columns.
        velocity = () if light else (tensor(d.root_link_lin_vel_w),)
        root = torch.cat((pos, quat, *velocity, tensor(d.root_link_ang_vel_w)), -1)
        body_pos, body_quat = (
            (tensor(d.body_pos_w), tensor(d.body_quat_w)) if light else (None, None)
        )
        if full or whole_height:
            q = tensor(d.joint_pos)[:, self.all_ids]
            v = tensor(d.joint_vel)[:, self.all_ids] if full else torch.zeros_like(q)
        if self.relay_readback:
            if full or whole_height:
                joint = torch.stack((q, v), 1)
        else:
            derivatives = self.derivatives.sample(
                self.actual_ticks, torch.cat((root[:, 7:13], v), -1)
            )
            joint = torch.stack((q, v, derivatives[:, 6:]), 1)
        lengths = []
        swings = []
        if full or pd_length or whole_height:
            for k, (parent, local) in enumerate(self.leg_anchors):
                offset = self.inverse(
                    root[:, 3:7],
                    tensor(d.body_pos_w)[:, self.wheel_ids[k]] - self.anchor(parent, local),
                )
                lengths.append(offset[:, 1:3].norm(dim=-1))
                if full or whole_height:
                    swings.append(torch.atan2(-offset[:, 2], -offset[:, 1]))
        if self.relay_readback:
            spring, closure = self._relay_anchor_distances(
                body_pos if light else tensor(d.body_pos_w),
                body_quat if light else tensor(d.body_quat_w),
            )
        else:
            spring = torch.stack(
                [
                    (self.anchor(*pair[0]) - self.anchor(*pair[1])).norm(dim=-1)
                    for pair in self.spring_anchors
                ],
                -1,
            )
            closure = torch.stack(
                [
                    (self.anchor(*pair[0]) - self.anchor(*pair[1])).norm(dim=-1)
                    for pair in self.loop_anchors
                ],
                -1,
            )
        ground = ground_contact_forces(
            self.sensor.data,
            self.physical_contract.get("ground_collision") == "native_static_plane",
        )
        fast_contacts = light or (whole_height and self.relay_light_motion_readback)
        normals = (
            ground[..., 2].index_select(1, self.device_wheel_sensors)
            if fast_contacts
            else ground[:, self.wheel_sensor_ids, 2]
        )
        normal = normals.clamp_min(0)
        contact = normal > 1.0
        restricted_forces = (
            ground.index_select(1, self.device_restricted_sensors)
            if fast_contacts
            else ground[:, self.restricted_ids]
        )
        restricted = restricted_forces.norm(dim=-1).amax(-1) > 1.0
        mass = self.physics.mass
        if full or whole_height:
            com_pos = tensor(d.body_com_pos_w)
            COM = (mass[..., None] * com_pos).sum(1) / mass.sum(1, keepdim=True)
        if full or motion_phase == "catch":
            com_vel = tensor(d.body_com_lin_vel_w)
            COMv = (mass[..., None] * com_vel).sum(1) / mass.sum(1, keepdim=True)
        gravity = self.inverse(root[:, 3:7], self.world_down.expand(self.num_envs, -1))
        tilt = torch.stack(
            (
                torch.atan2(gravity[:, 2], -gravity[:, 1]),
                torch.atan2(gravity[:, 0], -gravity[:, 1]),
            ),
            -1,
        )
        omega = self.inverse(root[:, 3:7], root[:, -3:])
        clearance = []
        slip = []
        for body, local_center, local_axis, radius, half_height in (
            () if light or whole_height else self.wheel_cylinders
        ):
            center = self.anchor(body, local_center)
            axis = self.apply(
                tensor(d.body_quat_w)[:, body],
                local_axis.expand(self.num_envs, -1),
            )
            clearance.append(cylinder_bottom(center[:, 2], axis[:, 2], radius, half_height))
            if body in self.wheel_convex_points:
                local_up = self.inverse(
                    tensor(d.body_quat_w)[:, body],
                    self.world_up.expand(self.num_envs, -1),
                )
                # The cooked vertex set was verified within 65 nm on this
                # runtime. Reserve 0.1 um for cooking/readback roundoff.
                convex = (
                    tensor(d.body_pos_w)[:, body, 2]
                    + (local_up @ self.wheel_convex_points[body].T).amin(-1)
                    - 1e-7
                )
                clearance[-1] = torch.minimum(clearance[-1], convex)
            if not self.relay_readback:
                local_bottom = center.clone()
                local_bottom[:, 2] -= radius
                velocity_at = com_vel[:, body] + torch.cross(
                    tensor(d.body_ang_vel_w)[:, body], local_bottom - com_pos[:, body], dim=-1
                )
                slip.append(velocity_at[:, :2].norm(dim=-1))
        if whole_height:
            colliders, body_envelope = self.whole_height(
                tensor(d.body_link_pos_w), tensor(d.body_link_quat_w)
            )
            wheel_clearance = colliders.index_select(0, self.whole_wheel_ids).T.contiguous()
        elif light:
            ids, vectors, radius, half = self.relay_wheel_guard
            rot = body_quat.index_select(1, ids)[:, :, None, :].expand(-1, -1, 2, -1)
            transformed = self.apply(rot, vectors.expand(self.num_envs, -1, -1, -1))
            center = body_pos.index_select(1, ids)[..., 2] + transformed[..., 0, 2]
            wheel_clearance = cylinder_bottom(center, transformed[..., 1, 2], radius, half)
        else:
            wheel_clearance = torch.stack(clearance, -1)
        result = dict(
            root=root,
            **({} if self.relay_readback else {"acceleration": derivatives[:, :6]}),
            spring=spring,
            closure=closure,
            normal=normal,
            contact=contact,
            restricted=restricted,
            tilt=tilt,
            omega=omega,
            clearance=wheel_clearance,
            **({"gravity": gravity} if self.relay_readback else {"slip": torch.stack(slip, -1)}),
        )
        if lengths:
            result["length"] = torch.stack(lengths, -1)
        if full or motion_phase == "catch":
            result["COMv"] = COMv
        if full or whole_height:
            result.update(joint=joint, COM=COM, swing=torch.stack(swings, -1))
        if self.guide_cylinders is not None:
            if whole_height:
                result["guide_clearance"] = colliders.index_select(0, self.whole_guide_ids).amin(0)
            elif full:
                bodies, local_center, local_axis, radii, half_heights = self.guide_cylinders
                quat = tensor(d.body_link_quat_w)[:, bodies]
                center_z = (
                    tensor(d.body_link_pos_w)[:, bodies, 2]
                    + self.apply(quat, local_center.expand(self.num_envs, -1, -1))[..., 2]
                )
                axis_z = self.apply(quat, local_axis.expand(self.num_envs, -1, -1))[..., 2]
                result["guide_clearance"] = cylinder_bottom(
                    center_z, axis_z, radii, half_heights
                ).amin(-1)
            guide_normals = (
                ground[..., 2].index_select(1, self.device_guide_sensors)
                if fast_contacts
                else ground[:, self.guide_sensor_ids, 2]
            )
            result["guide_contact"] = (guide_normals > 1.0).any(-1)
        if self.whole_height is not None and (full or motion_phase == "catch"):
            result["support_force_N"] = ground[..., 2].clamp_min(0.0).sum(-1)
        if whole_height:
            result["whole_clearance"] = body_envelope.amin(0)
        if self.cooked_wheel_vertices:
            result["collision_clearance"] = convex_clearance(
                tensor(d.body_link_pos_w)[:, self.wheel_ids],
                tensor(d.body_link_quat_w)[:, self.wheel_ids],
                self.cooked_wheel_vertices,
                self.inverse,
            )
        self._cached = (key, result)
        return result

    def close(self):
        self.sim.stop()
        self.sim.clear_instance()
