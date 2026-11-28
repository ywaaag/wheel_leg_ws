"""Actual stair course, reward, source boundary and production consumers on CPU."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from test_motion_spin_branches import equal_tree
from test_motion_wide_course_preparation import prepared_wide

from native_stand.artifacts.branch_initialization import (
    ALLOCATED_STAIR_COURSE,
    CONTINUED_COURSE,
    require_allocated,
)
from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json
from native_stand.simulation.isaac.motion_backend import _resolve_source
from native_stand.simulation.isaac.stair_runtime import StairRuntime, command_program
from native_stand.simulation.isaac.stair_scene import StairSurface
from native_stand.tasks.motion.branch_state import confirmation_execution_identity
from native_stand.tasks.motion.course_strategy import resolve
from native_stand.tasks.motion.stair_course import CONTACT_TUCK_VERSION as TUCK_COURSE
from native_stand.tasks.motion.stair_course import CRUISE_VERSION as CRUISE_COURSE
from native_stand.tasks.motion.stair_course import QUALIFIED_RISES, QUALIFIED_VERSION, RISES
from native_stand.tasks.motion.stair_course import SPEED_RECOVERY_VERSION as SPEED_COURSE
from native_stand.tasks.motion.stair_course import SUPPORT_VERSION as SUPPORT_COURSE
from native_stand.tasks.motion.stair_course import configuration as course_configuration
from native_stand.tasks.motion.stair_learning import CONTACT_TUCK_VERSION as TUCK_REWARD
from native_stand.tasks.motion.stair_learning import CRUISE_VERSION as CRUISE_REWARD
from native_stand.tasks.motion.stair_learning import (
    PHASED_VERSION,
    StairLearning,
    configuration,
    wide_narrow,
)
from native_stand.tasks.motion.stair_learning import SPEED_RECOVERY_VERSION as SPEED_REWARD
from native_stand.tasks.motion.stair_learning import SUPPORT_VERSION as SUPPORT_REWARD

FROZEN_TEST_SCOPE = "PORTABLE"


def physical(n=2):
    z = torch.zeros(n)
    return dict(
        height=z + 0.4,
        speed=z + 2,
        yaw=z.clone(),
        rise=z + 0.2,
        angles=torch.zeros(n, 2),
        wheel_bottom=torch.zeros(n, 2),
        wheel_rear=torch.zeros(n, 2) - 0.15,
        whole_rear=z - 0.2,
        wheel_force=torch.ones(n, 2) * 30,
        upper_force=torch.zeros(n, 2),
        riser_contact=torch.zeros(n, dtype=torch.bool),
        guide_force=z.clone(),
        chassis_force=z.clone(),
        forbidden_force=z.clone(),
        wheel_effort=z + 0.2,
    )


@pytest.mark.parametrize("standalone", [False, True])
def test_formal_stair_scene_authors_closed_exact_triangle_boxes_and_isolated_groups(
    tmp_path, standalone
):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from test_motion_stair_curriculum import scene

    from native_stand.simulation.isaac.stair_scene import setup

    stage = Usd.Stage.CreateInMemory()
    UsdShade.Material.Define(stage, "/World/material")
    groups = [
        UsdPhysics.CollisionGroup.Define(stage, f"/World/collisions/env_{i}") for i in range(2)
    ]
    plane = UsdPhysics.CollisionGroup.Define(stage, "/World/collisions/plane_0")
    for group in groups:
        plane.CreateFilteredGroupsRel().AddTarget(group.GetPath())
        group.CreateFilteredGroupsRel().AddTarget(plane.GetPath())
    origins = torch.tensor([[10.0, -3.0, 0.0], [-10.0, 2.0, 0.0]])
    e = NS(
        device="cpu",
        num_envs=2,
        sim=NS(stage=stage),
        cfg=NS(ground_material_path="/World/material"),
        stage_spec=dict(
            sampling_slots=[0, 1], terrain_families=["flat", "stair020"], stair_rise_m=0.2
        ),
        scene=NS(env_origins=origins),
        DR_static_ground_angle=torch.zeros(2),
        DR_static_ground_normal=torch.tensor([[0.0, 0.0, 1.0]] * 2),
        motion_surface=NS(origins=origins, family_ids=torch.zeros(2, dtype=torch.long)),
        motion_flat_terrain=torch.ones(2, dtype=torch.bool),
    )
    if standalone:
        del e.motion_surface
        del e.motion_flat_terrain
        e.stage_spec["sampling_slots"] = [1, 1]
    setup(e, scene(tmp_path))
    for name, low, high in (
        ("approach", [-12.5, 0.5, -0.1], [-7.5, 11.5, 0.0]),
        ("step", [-12.5, 6.5, 0.0], [-7.5, 11.5, 0.2]),
    ):
        prim = stage.GetPrimAtPath(f"/World/MotionStairs/row_1/{name}")
        assert prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get())
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3] * 12
        triangles = points[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        assert ((normals * triangles.mean(1)).sum(-1) > 0).all()
        shift = np.array(UsdGeom.Xformable(prim).GetLocalTransformation())[3, :3]
        np.testing.assert_allclose((points + shift).min(0), low, atol=1e-8)
        np.testing.assert_allclose((points + shift).max(0), high, atol=1e-8)
        assert (
            str(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0].GetPath())
            == "/World/material"
        )
    stair_group = UsdPhysics.CollisionGroup.Get(stage, "/World/MotionStairs/row_1/collision_group")
    assert stair_group.GetFilteredGroupsRel().GetTargets() == [groups[1].GetPath()]
    assert groups[1].GetFilteredGroupsRel().GetTargets() == [stair_group.GetPath()]
    if standalone:
        assert plane.GetFilteredGroupsRel().GetTargets() == []
        assert e.motion_stair_rows.all() and not e.motion_flat_terrain.any()
        assert (e.motion_terrain_ids == 5).all()
        assert not e.motion_road_exit.any()
        positions = torch.tensor([[10.0, 1.49], [-10.0, 6.51]])
        heights, gradients = e.motion_surface.sample(positions)
        torch.testing.assert_close(heights, torch.tensor([0.0, 0.2]))
        assert not gradients.any()
        assert e.motion_surface.contains(positions).all()
    else:
        assert plane.GetFilteredGroupsRel().GetTargets() == [groups[0].GetPath()]
        assert groups[0].GetFilteredGroupsRel().GetTargets() == [plane.GetPath()]
    assert e.motion_stair_readback["version"] == "motion040_isaac_stair_triangle_boxes_v2"


def test_only_paired_motion_rehearsal_keeps_the_native_plane(tmp_path, monkeypatch):
    import pxr
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from test_motion_stair_curriculum import scene

    from native_stand.simulation.isaac.stair_scene import setup

    # CPU USD fixture: the live GPU probe reads the actual PhysX attribute.
    monkeypatch.setattr(
        pxr, "PhysxSchema",
        NS(PhysxSceneAPI=lambda _: NS(GetInvertCollisionGroupFilterAttr=lambda: NS(Get=lambda: True))),
        raising=False,
    )
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    material = UsdShade.Material.Define(stage, "/World/material")
    plane = UsdGeom.Plane.Define(stage, "/World/DRPlanes/plane_0")
    plane.CreateAxisAttr("Z")
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(material, materialPurpose="physics")
    plane_group = UsdPhysics.CollisionGroup.Define(stage, "/World/collisions/plane_0")
    Usd.CollectionAPI.Apply(plane_group.GetPrim(), "colliders").CreateIncludesRel().AddTarget(
        plane.GetPath()
    )
    groups = [UsdPhysics.CollisionGroup.Define(stage, f"/World/collisions/env_{i}") for i in range(3)]
    for group in groups:
        plane_group.CreateFilteredGroupsRel().AddTarget(group.GetPath())
        group.CreateFilteredGroupsRel().AddTarget(plane_group.GetPath())
    e = NS(
        device="cpu", num_envs=3,
        sim=NS(stage=stage, cfg=NS(physics_prim_path="/physicsScene")),
        cfg=NS(ground_material_path="/World/material"),
        stage_spec=dict(
            sampling_slots=[0, 1, 2], terrain_families=["stair020", "flat", "flat"],
            stair_rise_m=0.2,
            stair_relay_geometry=dict(level=1, risers=2, first_tread_m=1.5,
                                      rehearsal_ground="native_plane"),
        ),
        scene=NS(env_origins=torch.zeros(3, 3)),
        DR_static_ground_angle=torch.zeros(3),
        DR_static_ground_normal=torch.tensor([[0.0, 0.0, 1.0]] * 3),
    )
    setup(e, scene(tmp_path))
    assert plane_group.GetFilteredGroupsRel().GetTargets() == [groups[2].GetPath()]
    assert groups[2].GetFilteredGroupsRel().GetTargets() == [plane_group.GetPath()]
    for path in ("row_0/approach", "row_0/step", "row_0/step_2", "row_1/approach"):
        assert stage.GetPrimAtPath("/World/MotionStairs/" + path).IsA(UsdGeom.Mesh)
    assert not stage.GetPrimAtPath("/World/MotionStairs/row_2").IsValid()
    assert e.motion_stair_readback["rehearsal_ground"]["rows"] == 1
    positions = torch.tensor([[0.0, 6.1], [0.0, 6.1], [0.0, 6.1]])
    torch.testing.assert_close(e.motion_surface.sample(positions)[0], torch.tensor([0.4, 0.0, 0.0]))
    positions[2, 1] = 34.01
    assert e.motion_surface.contains(positions).tolist() == [True, True, False]


def test_same_clock_approach_lift_rocking_does_not_fake_success_and_progress_is_bounded():
    model = StairLearning(2, "cpu", configuration())
    x = physical()
    active = torch.ones(2, dtype=torch.bool)
    for _ in range(105):
        model.observe(x, active)
    x["riser_contact"][:] = True
    model.observe(x, active)
    assert model.qualified.all()
    x["wheel_bottom"][:] = 0.23
    x["wheel_force"][:] = 0
    model.observe(x, active)
    assert not model.success.any()  # wheel height alone, behind the riser
    first = model.reward().sum()
    for _ in range(20):
        x["wheel_bottom"][:] = 0
        model.observe(x, active)
        x["wheel_bottom"][:] = 0.23
        model.observe(x, active)
    assert model.reward().sum() == 0
    assert first <= 2 * (
        sum(configuration()["progress_weights"]) + configuration()["contact_bonus"]
    )
    model.reset(torch.tensor([0]))
    assert not model.contacted[0] and model.contacted[1]
    assert not model.history[0] and model.history[1] == 100


@pytest.mark.parametrize(
    "failure", [None, "slow", "born_upper", "one_wheel", "body_behind", "pitch", "chassis"]
)
def test_full_single_stair_pass_requires_actual_qualified_approach_and_final_hold(failure):
    model = StairLearning(1, "cpu", configuration())
    x = physical(1)
    active = torch.ones(1, dtype=torch.bool)
    if failure == "slow":
        x["speed"][:] = 0.8
    if failure == "born_upper":
        x["height"][:] = 0.6
    for _ in range(105):
        model.observe(x, active)
    x["riser_contact"][:] = failure != "born_upper"
    model.observe(x, active)
    x.update(
        height=torch.tensor([0.6]),
        speed=torch.tensor([0.0]),
        wheel_bottom=torch.ones(1, 2) * 0.2,
        wheel_rear=torch.ones(1, 2) * 0.1,
        whole_rear=torch.tensor([0.05]),
        upper_force=torch.ones(1, 2) * 30,
    )
    if failure == "one_wheel":
        x["upper_force"][:, 1] = 0
    if failure == "body_behind":
        x["whole_rear"][:] = -0.01
    if failure == "pitch":
        x["angles"][:, 0] = 0.2
    if failure == "chassis":
        x["chassis_force"][:] = 160
    for _ in range(1001):
        model.observe(x, active)
    assert bool(model.success[0]) is (failure is None)
    if failure is None:
        assert model.reward()[0] > 10


def test_broad_narrow_has_nonzero_far_gradient_and_fine_target_resolution():
    err = torch.tensor([0.25, 0.10, 0.02, 0.0], requires_grad=True)
    score = wide_narrow(err, [0.10, 0.025])
    score.sum().backward()
    assert (score[1:] > score[:-1]).all() and err.grad[0] < 0


@pytest.mark.parametrize(
    "precreated_geometry,version",
    [(False, None), (True, None), (True, CRUISE_REWARD), (True, TUCK_REWARD)],
)
def test_real1ms_runtime_maps_reordered_sensor_bodies_and_reads_current_yaw(
    monkeypatch, precreated_geometry, version
):
    import sys

    from test_terrain_geometry import inverse, rotate

    from native_stand.students.motion_runtime_reduction import GeometryGaps
    from native_stand.tasks.motion.scale_corrections import configuration as speed_config

    # Substitute only the SDK math import/physical buffers. The production
    # StairRuntime, geometry, contact classification and history all execute.
    monkeypatch.setitem(
        sys.modules, "isaaclab.utils.math", NS(quat_apply=rotate, quat_apply_inverse=inverse)
    )
    names = ["robot", "left_wheel", "right_wheel", "guide_wheel_lower_front"]
    positions = torch.tensor(
        [[[0, 4.4, 0.4], [-0.15, 3.0, 0.06], [0.15, 3.0, 0.06], [0, 4.5, 0.10]]],
        dtype=torch.float32,
    )
    q = torch.tensor([2**-0.5, 0, 0, 2**-0.5]).expand(1, 4, 4).clone()
    geometry = [
        (dict(body=name, type="Sphere", radius=0.06), i, torch.eye(4))
        for i, name in enumerate(names)
    ]
    data = NS(
        body_pos_w=NS(torch=positions),
        body_link_pos_w=NS(torch=positions),
        body_quat_w=NS(torch=q),
        root_pos_w=NS(torch=positions[:, 0]),
        root_quat_w=NS(torch=q[:, 0]),
        root_lin_vel_w=NS(torch=torch.tensor([[0.0, 2.0, 0.0]])),
        root_ang_vel_w=NS(torch=torch.tensor([[0.0, 0.0, 0.25]])),
        joint_pos=NS(torch=torch.zeros(1, 6)),
    )
    forces = torch.zeros(1, 4, 3)
    forces[:, [0, 3], 2] = 30
    e = NS(
        num_envs=1,
        device="cpu",
        stage_spec={"commands": [[2, 0]]},
        robot=NS(data=data, body_names=names),
        sensor=NS(
            body_names=[names[2], names[3], names[0], names[1]],
            data=NS(net_forces_w=NS(torch=forces)),
        ),
        recovery_config={"contacts": {"allowed_candidate": names}},
        wheel_body_ids=[1, 2],
        wheel_sensor_ids=[3, 0],
        DR_geometry_support=GeometryGaps(geometry, {}, "cpu", torch.float32),
        motion_stair_edges=torch.tensor([4.5]),
        motion_stair_rise=torch.tensor([0.2]),
        scene=NS(env_origins=torch.zeros(1, 3)),
        student_actor_valid=torch.tensor([True]),
        motion_stair_rows=torch.tensor([True]),
        motion_flat_terrain=torch.tensor([False]),
        motion_action_command=torch.tensor([[2.0, 0.0, 0.4]]),
        target_xy=torch.tensor([[2.0, 0.0]]),
        maneuver_goal_height=torch.tensor([0.4]),
        rise_hold=NS(episode=NS(steps=torch.tensor([800]))),
        ids=list(range(6)),
        motion_timing=NS(
            base=NS(tick=0, motor_actual=torch.zeros(1, 6)),
            dr=NS(caps=torch.tensor([[40, 40, 4.8, 40, 40, 4.8]])),
        ),
        yaw=torch.tensor([99.0]),
        geometry=geometry,
        body_ids={name: i for i, name in enumerate(names)},
    )
    if not precreated_geometry:
        del e.DR_geometry_support
    e.motion_stair_readback = {}
    if version:
        cfg = course_configuration(
            "a" * 64, TUCK_COURSE if version == TUCK_REWARD else CRUISE_COURSE
        )
        e.stage_spec.update(
            maneuver_tasks=["stair020"],
            stair_approach_timing=cfg["stair_approach_timing"],
            stair_support_phase=cfg["stair_support_phases"][0],
        )
    if version == TUCK_REWARD:
        anchors = torch.tensor([[-0.15, 0.0, 0.0], [0.15, 0.0, 0.0]])
        e.recovery_config["standing_task"] = {"hip_anchors_root_m": anchors.tolist()}
        lengths = torch.tensor([[0.0, -0.34, 0.02], [0.0, -0.32, -0.03]])
        positions[:, 1:3] = positions[:, :1] + rotate(
            q[:, :1].expand(-1, 2, -1), (anchors + lengths)[None]
        )
    runtime = StairRuntime(
        e, configuration(version) if version else configuration(), speed_config=speed_config()
    )
    if version:
        # Preserve actual sample/qualification code but start after the old
        # scripted braking deadline. Only the PhysX view boundary is substituted.
        runtime.model.elapsed_ticks.fill_(4700)
        runtime.contact_pairs = NS(
            read=lambda: (
                torch.zeros_like(forces[..., 0]),
                -forces[..., 1],
                forces[..., 1].abs(),
            )
        )
    for tick in range(105):
        e.motion_timing.base.tick = tick
        runtime.sample()
    forces[:, 1, 1] = -10  # sensor1 is the near-edge guide, robot body1 is far away
    e.motion_timing.base.tick = 105
    runtime.sample()
    assert runtime.model.contacted.all() and runtime.model.qualified.all()
    if version:
        assert runtime.model.contact_age.item() > 4.60 and not runtime.model.failed.any()
    if version == TUCK_REWARD:
        expected = torch.stack((lengths.norm(dim=-1), lengths[:, 2]), dim=-1)[None]
        torch.testing.assert_close(runtime.model.tuck.before, expected)
        torch.testing.assert_close(runtime.model.final["tuck_hip_to_wheel"], expected)
    assert e.DR_geometry_support.ids.tolist() == list(range(4))
    assert runtime.sensor_body_ids.tolist() == [2, 3, 0, 1]
    assert e.motion_stair_readback["contact_sensor_body_mapping"] == {
        names[2]: 2,
        names[3]: 3,
        names[0]: 0,
        names[1]: 1,
    }
    torch.testing.assert_close(runtime.model.final["yaw"], torch.tensor([0.25]))
    assert runtime.model.final["angles"].abs().max() < 1e-6
    before = runtime.model.age.clone()
    runtime.sample()  # same physical tick cannot be double-counted at _get_dones
    torch.testing.assert_close(runtime.model.age, before)


def test_command_schedule_never_changes_contract_and_wait_is_observed_command_only():
    age = torch.tensor([3.0, 5.0, 7.0, 11.0, 13.0])
    target = torch.ones(5, 2) * torch.tensor([2.0, 0.0])
    goals = torch.ones(5) * 0.4
    cmd, rate = command_program(age, target, goals, torch.ones(5, dtype=torch.bool), torch.zeros(5))
    assert cmd[:2, 0].eq(0).all() and cmd[2, 0] == 1 and cmd[-1, 0] == 0
    assert cmd[2:, 2].eq(0.4).all() and cmd[:, 1].eq(0).all()
    assert rate[0] == 0.02


@pytest.mark.parametrize(
    "course_version,reward_version,vx_after_5s",
    [
        (QUALIFIED_VERSION, PHASED_VERSION, [1, 2, 0]),
        (CRUISE_COURSE, CRUISE_REWARD, [2, 2, 0]),
        (SPEED_COURSE, SPEED_REWARD, [2, 2, 0]),
        (TUCK_COURSE, TUCK_REWARD, [2, 2, 0]),
    ],
)
def test_fast_stair_schedule_reaches_height_before_vx_and_leaves_other_motion_intact(
    course_version, reward_version, vx_after_5s
):
    from native_stand.simulation.isaac.stair_runtime import attach
    from native_stand.tasks.motion.maneuver_program import extended_tensor_program
    from native_stand.tasks.motion.scale_corrections import configuration as speed_config

    target = torch.tensor([[2.0, 0], [2.0, 0], [0, 0], [-3.6, 0]])
    goals = torch.tensor([0.4, 0.4, 0.4, 0.34])
    cfg = course_configuration("a" * 64, course_version)
    env = NS(
        device="cpu",
        num_envs=4,
        target_xy=target,
        maneuver_goal_height=goals,
        stage_spec=dict(
            commands=target.tolist(),
            maneuver_tasks=[
                "stair020",
                "stair_approach_cruise",
                "stair_approach_stand",
                "backward",
            ],
            stair_approach_timing=cfg["stair_approach_timing"],
        ),
        command_index=torch.arange(4),
        motion_stair_rows=torch.tensor([True, False, False, False]),
        maneuver_height_rate=torch.zeros(4),
        height_adapter=NS(target=torch.zeros(4), rate=torch.zeros(4)),
    )
    if course_version in (CRUISE_COURSE, SPEED_COURSE, TUCK_COURSE):
        env.stage_spec["stair_support_phase"] = cfg["stair_support_phases"][0]
    attach(env, configuration(reward_version), speed_config=speed_config())
    env.stair_runtime.wait.fill_(0.25)

    def read_commands(seconds):
        age = torch.full((4,), seconds)
        actual = env.height_adapter.command(target, age, True)
        expected, _ = extended_tensor_program(age, target, goals)
        torch.testing.assert_close(actual[-1], expected[-1])
        torch.testing.assert_close(actual[:, 2], env.height_adapter.target)
        torch.testing.assert_close(env.maneuver_height_rate, env.height_adapter.rate)
        return actual

    middle = read_commands(0.25)
    torch.testing.assert_close(middle[:3, 2], torch.full((3,), 0.37))
    assert (middle[:3, 0] == 0).all()
    torch.testing.assert_close(env.maneuver_height_rate[:3], torch.full((3,), 0.12))
    at_height = read_commands(0.5)
    assert (at_height[:3, 2] == goals[:3]).all() and (at_height[:3, 0] == 0).all()
    assert read_commands(0.875)[0, 0] == 1
    assert read_commands(1.25)[:2, 0].tolist() == [2, 2]
    assert read_commands(5.0)[:3, 0].tolist() == vx_after_5s
    flags = torch.zeros(4, dtype=torch.bool)
    _, acceleration = env.stair_runtime.phase_flags(torch.ones(4), flags, flags)
    assert acceleration.tolist() == [True, True, False, False]
    if course_version in (CRUISE_COURSE, SPEED_COURSE, TUCK_COURSE):
        for seconds in (0.0, 0.5, 0.875, 1.25, 4.25, 4.6, 5.0, 6.25, 10.5):
            result = read_commands(seconds)
            assert torch.equal(result[0], result[1])
            if seconds >= 1.25:
                torch.testing.assert_close(result[0], torch.tensor([2.0, 0, 0.4]))
        _, ramp = env.stair_runtime.phase_flags(torch.full((4,), 5.0), flags, flags)
        assert not ramp[:2].any()


def test_exact_step_top_is_discontinuous_and_finite_without_flat_fallback():
    class Flat:
        origins = torch.zeros(2, 3)
        family_ids = torch.zeros(2, dtype=torch.long)

        def sample(self, xy, check=True):
            return torch.zeros(xy.shape[:-1]), torch.zeros_like(xy)

        def contains(self, xy, margin=0):
            return torch.ones(xy.shape[:-1], dtype=torch.bool)

    surface = StairSurface(
        Flat(), torch.tensor([True, False]), torch.tensor([4.5, 4.5]), torch.tensor([0.2, 0.2])
    )
    xy = torch.tensor([[[0, 4.499], [0, 4.501]], [[0, 4.499], [0, 4.501]]])
    height, gradient = surface.sample(xy)
    torch.testing.assert_close(height, torch.tensor([[0.0, 0.2], [0.0, 0.0]]))
    assert not gradient.any()
    xy[0, 0, 1] = 9.51
    with pytest.raises(RuntimeError, match="outside"):
        surface.sample(xy)


def test_stair_height_import_uses_surface_bridge_before_frozen_plane_module(tmp_path, monkeypatch):
    import importlib
    import sys

    import native_stand
    from native_stand.simulation import ground_surface
    from native_stand.simulation.isaac.legacy_support import activate_view

    view = tmp_path / "view"
    marker = view / "native_stand/students/fullchain_runtime_impl.py"
    marker.parent.mkdir(parents=True)
    marker.touch()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "ground_height.py").write_text("raise AssertionError('old plane-only import')\n")
    # Isolate the import boundary; do not import an Isaac application or mutate
    # any already loaded frozen implementation in the test process.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(native_stand, "__path__", list(native_stand.__path__))
    for name in (
        "ground_height",
        "native_stand.students",
        "native_stand.recovery",
        "native_stand.command_v6",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    activate_view(view, bundle)
    bridge = importlib.import_module("ground_height")
    assert Path(bridge.__file__).parent.name == "numeric_bridge"
    assert bridge.from_env is ground_surface.from_env


@pytest.mark.parametrize(
    "cruise_level,expected_distances",
    [(None, [4.2, 4.2]), (0, [3.0, 4.5]), (2, [3.75, 5.25])],
)
def test_actual_stair_height_reset_and_alignment_keep_partial_rows_on_lower_floor(
    monkeypatch, cruise_level, expected_distances
):
    import sys

    from native_stand.simulation.isaac.height import FixedHeightAdapter
    from native_stand.simulation.isaac.terrain_scene import align_reset_height

    cfg = (
        course_configuration("a" * 64)
        if cruise_level is None
        else course_configuration("a" * 64, CRUISE_COURSE)
    )
    course = resolve(cfg["version"])
    state = course.initial_state({"branch_course": cfg})
    if cruise_level is not None:
        state["levels"]["stair020"] = cruise_level
    stage = course.stage_config(0, 4096, state=state)
    stair_slot = stage["terrain_families"].index("stair020")
    flat_slot = stage["terrain_families"].index("flat")
    assert stage["height_targets_m"][stair_slot] == 0.34
    assert stage["goal_heights_m"][stair_slot] == 0.4
    origin = torch.tensor([[0.0, 0.0, 0.0], [20.0, 30.0, 0.0], [40.0, 60.0, 0.0]])
    root = torch.zeros(3, 13)
    root[:, 3:7] = torch.tensor([2**-0.5, 0, 0, 2**-0.5])
    q, dq = torch.zeros(3, 6), torch.zeros(3, 6)

    class Robot:
        joint_names = [f"joint{i}" for i in range(6)]
        data = NS(
            root_state_w=NS(torch=root),
            root_pos_w=NS(torch=root[:, :3]),
            root_quat_w=NS(torch=root[:, 3:7]),
        )

        def write_root_pose_to_sim_index(self, root_pose, env_ids):
            root[env_ids.long(), :7] = root_pose

        def write_joint_position_to_sim_index(self, position, env_ids):
            q[env_ids.long()] = position

        def write_joint_velocity_to_sim_index(self, velocity, env_ids):
            dq[env_ids.long()] = velocity

    base = NS(
        origins=origin,
        family_ids=torch.zeros(3, dtype=torch.long),
        contains=lambda xy, margin=0: torch.ones(xy.shape[:-1], dtype=torch.bool),
        sample=lambda xy, check=False: (origin[:, 2], torch.zeros_like(xy)),
    )
    stair = torch.tensor([True, True, False])
    env = NS(
        num_envs=3,
        device="cpu",
        robot=Robot(),
        ids=list(range(6)),
        stage_spec=stage,
        command_index=torch.tensor([stair_slot, stair_slot, flat_slot]),
        scene=NS(env_origins=origin),
        motion_stair_rows=stair,
        motion_flat_terrain=~stair,
        motion_stair_edges=origin[:, 1] + 4.5,
        motion_timing=NS(dr=NS(episodes=torch.tensor([0, 91, 3]))),
        motion_surface=StairSurface(base, stair, origin[:, 1] + 4.5, torch.full((3,), 0.2)),
        executed_wheel=torch.zeros(3, 2),
        wheel_target=torch.zeros(3, 2),
        student_previous_physical=torch.zeros(3, 6),
        student_h0=torch.zeros(3),
    )
    for name in ("executed_leg", "initial_leg_targets", "leg_target"):
        setattr(env, name, torch.zeros(3, 4))

    # Only replace the reset random stream and native buffer writes. The real
    # fixed-height reset, row selection, jitter and terrain alignment execute.
    def reset_noise(counter, ids, width, stream):
        values = torch.tensor([[-1.0, 1.0]]).repeat(len(ids), 1)
        if cruise_level is not None:
            values[:, 1] = (ids % 2) * 2 - 1
        return values

    monkeypatch.setitem(sys.modules, "runtime_support", NS(noise=reset_noise))
    pose = {name: 0.01 * (i + 1) for i, name in enumerate(env.robot.joint_names)}
    adapter = FixedHeightAdapter(env, {"height_poses": [dict(height_m=0.34, joint_pos=pose)]})
    align_reset_height(env, torch.arange(3))
    distance = origin[:2, 1] + 4.5 - root[:2, 1]
    torch.testing.assert_close(distance, torch.tensor(expected_distances))
    torch.testing.assert_close(root[:, 2] - origin[:, 2], torch.full((3,), 0.34))
    assert not root[:, 7:].any() and not dq.any()
    torch.testing.assert_close(env.executed_leg, q[:, [0, 1, 3, 4]])
    torch.testing.assert_close(env.student_previous_physical[:, [0, 1, 3, 4]], env.executed_leg)
    # Reset a row that was previously on the upper floor. No upper offset or
    # stale target may leak into its new lower-floor episode or other rows.
    root[0, 1:3] = torch.tensor([5.0, 0.6])
    before = root.clone()
    adapter.target[:] = 0.4
    adapter.reset(torch.tensor([0]))
    align_reset_height(env, torch.tensor([0]))
    torch.testing.assert_close(
        root[0, :3], torch.tensor([-0.15, 4.5 - expected_distances[0], 0.34])
    )
    torch.testing.assert_close(root[1:], before[1:])
    torch.testing.assert_close(adapter.target, torch.tensor([0.34, 0.4, 0.4]))


@pytest.mark.parametrize(
    "age,expected_height,cruise",
    [(0.0, 0.34, False), (2.5, 0.37, False), (8.0, 0.4, False), (5.5, 0.4, True)],
)
def test_actual_command_actor_decoder_and881_terminal_use_same_relative_height(
    age,
    expected_height,
    cruise,
    monkeypatch,
):
    import importlib
    import sys

    from test_motion_control_contract import contract

    from native_stand.simulation import ground_surface
    from native_stand.simulation.isaac import maneuver_planned, maneuver_runtime, stair_runtime
    from native_stand.students.mcu_interface import actor_input, task
    from native_stand.tasks.motion.action_contract import ActionDecoder
    from native_stand.tasks.motion.spec import WIDE_OUTPUT_VERSION

    monkeypatch.syspath_prepend(str(Path(maneuver_runtime.__file__).with_name("numeric_bridge")))
    monkeypatch.delitem(sys.modules, "ground_height", raising=False)
    assert importlib.import_module("ground_height").from_env is ground_surface.from_env

    class PhysicalBuffers:
        def _get_observations(self):
            controlled_age = self.rise_hold.episode.steps.float() * 0.01
            self.command.copy_(self.height_adapter.command(self.target_xy, controlled_age, True))
            actor = actor_input(torch.zeros(2, 22), task("Motion", self.command))
            return {"student_actor": actor, "student_critic": torch.zeros(2, 863)}

    class PreResetBuffers(maneuver_runtime.environment_class(PhysicalBuffers, {})):
        def _get_dones(self):
            return torch.tensor([False, False]), torch.tensor([False, True])

    env = maneuver_planned.environment_class(PreResetBuffers)()
    # Separate frame identity from float32 subtraction roundoff at translated origins.
    origin = torch.tensor([[0.0, 0.0, 1.0], [20.0, 30.0, 2.0]], dtype=torch.float64)
    position = origin + origin.new_tensor(
        [[0.0, 0.0, expected_height], [0.0, 5.0, 0.2 + expected_height]]
    )
    base = NS(
        origins=origin,
        family_ids=torch.zeros(2, dtype=torch.long),
        contains=lambda xy, margin=0: torch.ones(2, dtype=torch.bool),
        sample=lambda xy, check=False: (origin[:, 2], torch.zeros_like(xy)),
    )
    env.num_envs, env.device = 2, "cpu"
    env.stage_spec = {"commands": [[2.0, 0.0]]}
    env.robot = NS(data=NS(root_pos_w=NS(torch=position)))
    env.motion_stair_rows = torch.tensor([not cruise, True])
    env.motion_flat_terrain = ~env.motion_stair_rows
    env.motion_surface = StairSurface(
        base, env.motion_stair_rows, origin[:, 1] + 4.5, origin.new_full((2,), 0.2)
    )
    env.motion_surface_query_cache, env._sim_step_counter = True, 0
    env.target_xy = torch.tensor([[2.0, 0.0]]).expand(2, -1)
    env.maneuver_goal_height = torch.full((2,), 0.4)
    env.maneuver_height_rate = torch.zeros(2)
    env.height_adapter = NS(target=torch.full((2,), 0.34), rate=torch.zeros(2), command=None)
    env.rise_hold = NS(episode=NS(steps=torch.full((2,), round(age * 100))))
    env.command, env.standing_snapshot = torch.zeros(2, 3), torch.zeros(2, 2)
    env.maneuver_critic_columns = dict(height=47, kinematics=535)
    env.maneuver_ready = env.planned_value_ready = True
    contact_config = dict(
        version="motion_wheel_contact_reset_DR_v1",
        sampling="reset_only",
        profiles=[0],
        compliant_probability=0.5,
        stiffness_n_m=[1e5, 1e6],
        damping_ns_m=[500, 3000],
    )
    material = torch.tensor([[0, 0, 0, 0], [1e5, 2e5, 600, 1200]], dtype=torch.float32)
    env.motion_timing = NS(dr=NS(contact=NS(actual=material, config=contact_config)))
    reward = configuration()
    if cruise:
        cfg = course_configuration("a" * 64, CRUISE_COURSE)
        env.stage_spec.update(
            commands=[[2.0, 0.0]] * 2,
            maneuver_tasks=["stair_approach_cruise", "stair020"],
            stair_support_phase=cfg["stair_support_phases"][2],
            stair_approach_timing=cfg["stair_approach_timing"],
        )
        env.command_index = torch.arange(2)
        reward = configuration(CRUISE_REWARD)
    stair_runtime.attach(env, reward)
    normal = env._get_observations()
    torch.testing.assert_close(
        normal["student_actor"][:, 24], torch.full((2,), expected_height / 0.5)
    )
    torch.testing.assert_close(env.height_adapter.target, torch.full((2,), expected_height))
    value = normal["student_critic"]
    assert value.shape == (2, 881)
    torch.testing.assert_close(value[:, [47, 535]], torch.zeros(2, 2), atol=2e-6, rtol=0)
    torch.testing.assert_close(value[:, 863], normal["student_actor"][:, 24])
    torch.testing.assert_close(value[:, 864], torch.full((2,), 0.8))
    torch.testing.assert_close(value[1, 877:], torch.tensor([0.1, 0.2, 0.2, 0.4]))
    if cruise:
        torch.testing.assert_close(normal["student_actor"][:, 22], torch.full((2,), 2 / 4))
        assert torch.equal(normal["student_actor"][0], normal["student_actor"][1])
        assert value[:, 870].tolist() == [1.0, 0.0]
    output = contract()
    output.update(action_version=WIDE_OUTPUT_VERSION, leg_halfwidth_rad=0.5)
    decoder = ActionDecoder.from_contract(output)
    requested = decoder.decode(torch.zeros(2, 6), env.height_adapter.target)["requested_target"]
    torch.testing.assert_close(requested[0], requested[1])
    # At a later physical tick the upper robot is 2cm low. Actor has no terrain
    # oracle; Critic/terminal observe -2cm, not a spurious +18cm world-Z error.
    position[1, 2] -= 0.02
    env._sim_step_counter += 1
    env._get_dones()
    terminal = env.student_terminal_critic.clone()
    torch.testing.assert_close(
        terminal[1, [47, 535]], torch.tensor([-0.02, -0.5]), atol=2e-6, rtol=0
    )
    torch.testing.assert_close(terminal[:, 877:], value[:, 877:])
    torch.testing.assert_close(env.student_obs["student_actor"], normal["student_actor"])
    position[1] = origin[1] + torch.tensor([0.0, 0.0, 0.34])
    env._motion_reset_epoch = 1  # same tick, a partial reset invalidates surface cache
    changed = env._get_observations()["student_critic"]
    assert not torch.equal(changed[1], terminal[1])
    torch.testing.assert_close(env.student_terminal_critic, terminal)


def test_formal_course_distribution_has_stair_motion_rough_heights_and_no_Actor_prefix():
    cfg = course_configuration("a" * 64)
    strategy = resolve(cfg["version"])
    state = strategy.initial_state({"branch_course": cfg})
    stage = strategy.stage_config(0, 4096, state=state)
    assert sum(stage["slot_counts"]) == 4096 and len(stage["commands"]) <= 128
    assert stage["stair_rise_m"] == RISES[0]
    count = sum(
        n
        for n, t in zip(stage["slot_counts"], stage["terrain_families"], strict=True)
        if t == "stair020"
    )
    assert count / 4096 == pytest.approx(0.44, abs=0.002)
    assert set(stage["terrain_families"]) == {
        "flat",
        "stair020",
        "steep_waves_H1",
        "cobblestones_H1",
        "broken_rubble_H1",
        "pitted_road_H1",
    }
    assert not any(stage["prefix_intervals"])
    assert all(
        profile == -1
        for profile, terrain in zip(
            stage["identified_profiles"], stage["terrain_families"], strict=True
        )
        if terrain == "stair020"
    )
    height_slots = [
        n
        for n, axis in zip(stage["slot_counts"], stage["maneuver_tasks"], strict=True)
        if axis.startswith("height_")
    ]
    assert len(height_slots) == 36 and min(height_slots) >= 9
    for axis in ("turn_fp", "turn_fn", "turn_bp", "turn_bn"):
        assert abs(cfg["targets"][axis][-1][0]) == 3.6
        assert abs(cfg["targets"][axis][-1][1]) == 0.75


def test_rolling_window_drops_bad_approach_and_partial_reset_without_scalar_reads():
    from test_motion_rollout_hotpath import ScalarReads

    model = StairLearning(2, "cpu", configuration())
    x, active = physical(), torch.ones(2, dtype=torch.bool)
    x["speed"][0] = 0.5
    model.observe(x, active)
    x["speed"][0] = 2
    with ScalarReads() as reads:
        for _ in range(99):
            model.observe(x, active)
        x["riser_contact"][:] = True
        model.observe(x, active)
        model.reward()
    assert reads.count == 0
    assert model.qualified.tolist() == [False, True]
    # One additional tick has aged out the bad sample, and reset clears only
    # row0's history even though the shared physical ring cursor is nonzero.
    model.reset(torch.tensor([0]))
    x["riser_contact"][:] = False
    for _ in range(100):
        model.observe(x, active)
    x["riser_contact"][:] = True
    model.observe(x, active)
    assert model.qualified.all()
    torch.testing.assert_close(model.impact_speed, torch.full((2,), 2.0))


@pytest.mark.parametrize("full20cm,stair_pass", [(False, 1.0), (True, 0.5), (True, 1.0)])
def test_candidate_motion_requires_full20cm_and_evidence_agrees(full20cm, stair_pass):
    from test_motion_spin_branches import report

    from native_stand.tasks.motion import stair_candidates

    cfg = course_configuration("a" * 64)
    state = resolve(cfg["version"]).initial_state({"branch_course": cfg})
    review = report(state, "motion")
    for row in review["rows"]:
        if row["axis"] == "stair020":
            row.update(full20cm=full20cm, full_stair_pass_fraction=stair_pass)
    result = stair_candidates.summarize(review, DR_level=1, comparison_sha256="a" * 64)
    expected = full20cm and stair_pass >= 0.7
    assert result["eligible_by_objective"] == {"standing": True, "motion": expected}
    evidence = result["objective_evidence"]["motion"]
    assert evidence["physical_candidate_eligible"] is expected
    assert evidence["training_task_passed"] is expected
    assert evidence["status"] == (
        "UNKNOWN" if not full20cm else ("TASK_PASS" if expected else "TASK_GAP")
    )
    if not expected:
        assert evidence["reasons"][-1]["metric"] == "full20cm_onpolicy"
    assert result["independent_certificate"] is False


def test_stage_rise_is_bound_to_confirmations_unknown_and_retention_block_promotion():
    from test_motion_spin_branches import report as original_report

    def report(state, branch, **kw):
        value = original_report(state, branch, **kw)
        stage = resolve(state["version"]).stage_config(state["stage"], 2560, state=state)
        for row, profile in zip(value["rows"], stage["identified_profiles"], strict=True):
            row["profile"] = profile
        return value

    strategy = resolve(course_configuration("a" * 64)["version"])
    state = strategy.initial_state({"branch_course": course_configuration("a" * 64)})
    original = strategy.implementation._conditions(state, 2560)["stair020"]["sha256"]
    state, decision = strategy.advance(state, report(state, "motion"), 100, envs=2560)
    assert state["levels"]["stair020"] == 0
    unknown = report(state, "motion", unknown=True)
    state, _ = strategy.advance(state, unknown, 200, envs=2560)
    assert state["streaks"]["stair020"] == 0
    state, _ = strategy.advance(state, report(state, "motion"), 300, envs=2560)
    failed = report(state, "motion")
    for row in failed["rows"]:
        if not row["purpose"].startswith("focus_"):
            row["pass_fraction"] = 0.0
    blocked, _ = strategy.advance(state, failed, 400, envs=2560)
    assert blocked["levels"]["stair020"] == 0
    state, _ = strategy.advance(state, report(state, "motion"), 400, envs=2560)
    assert state["levels"]["stair020"] == 1
    assert strategy.implementation._conditions(state, 2560)["stair020"]["sha256"] != original


def test_twenty_cm_requires_its_own_two_windows_before_contact_DR():
    from test_motion_spin_branches import report

    cfg = course_configuration("a" * 64)
    cfg["initial_levels"]["stair020"] = 4
    strategy = resolve(cfg["version"])
    state = strategy.initial_state({"branch_course": cfg})

    def good(state):
        value = report(state, "motion")
        stage = strategy.stage_config(state["stage"], 2560, state=state)
        for row, profile in zip(value["rows"], stage["identified_profiles"], strict=True):
            row["profile"] = profile
        # Keep the global DR confirmation UNKNOWN; only the fixed core rows
        # used for retention need known coverage to permit the focus direction.
        return value

    # A global DR revision breaks distribution confirmation; stabilize at its cap.
    state["general_DR_frontier"] = 3
    state["standing_DR_frontier"] = state["dq_level"] = 3
    state["DR_levels"] = dict.fromkeys(state["DR_levels"], 3)
    strategy.implementation._rebind_confirmations(state, envs=2560)
    one, _ = strategy.advance(state, good(state), 100, envs=2560)
    assert not one["stair_nominal_mastered"]
    two, decision = strategy.advance(one, good(one), 200, envs=2560)
    assert two["stair_nominal_mastered"] and decision["stair_DR_unlocked"]
    stage = strategy.stage_config(two["stage"], 2560, state=two)
    assert any(
        p == 0
        for p, t in zip(stage["identified_profiles"], stage["terrain_families"], strict=True)
        if t == "stair020"
    )


def test_sphere_step_corner_tangency_is_not_false_penetration():
    from test_terrain_geometry import inverse, rotate

    from native_stand.simulation.terrain_geometry import primitive_box_gaps
    from native_stand.students.motion_runtime_reduction import GeometryGaps

    geometry = [
        (dict(body="robot", type="Sphere", radius=0.06), 0, torch.eye(4, dtype=torch.float64))
    ]
    helper = GeometryGaps(geometry, {}, "cpu", torch.float64)
    distance = 0.06 / (2**0.5)
    center = torch.tensor([[[0.0, -distance, 0.2 + distance]]], dtype=torch.float64)
    q = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], dtype=torch.float64)
    low = torch.tensor([[-2.5, 0, 0]], dtype=torch.float64)
    high = torch.tensor([[2.5, 5, 0.2]], dtype=torch.float64)
    gaps = primitive_box_gaps(helper, center, q, low, high, inverse, rotate)
    assert gaps.abs().max() < 1e-10


@pytest.mark.parametrize("fused", [False, True])
def test_stair_pre_reset_geometry_reaches_runtime_fault_report(monkeypatch, tmp_path, fused):
    import sys

    from test_terrain_geometry import inverse, rotate

    from native_stand.artifacts.io import read_json
    from native_stand.simulation.isaac.motion_backend import MotionProductionAdapter
    from native_stand.simulation.isaac.stair_runtime import environment_class
    from native_stand.students.motion_runtime_reduction import GeometryGaps

    monkeypatch.setitem(
        sys.modules, "isaaclab.utils.math", NS(quat_apply=rotate, quat_apply_inverse=inverse)
    )

    class Base:
        def _geometry_gaps(self):
            return self.DR_geometry_support.measure(
                self.robot.data.body_pos_w.torch, self.robot.data.body_quat_w.torch, inverse, 0
            )

        def _get_dones(self):
            gaps, _ = self._geometry_gaps()
            self.recovery_snapshot[:, 4] = gaps.amin(-1) < -0.005
            self.recovery_snapshot[:, 14] = gaps.amin(-1)
            return self.recovery_snapshot[:, 4].bool(), torch.zeros(3, dtype=torch.bool)

    e = environment_class(Base)()
    e.num_envs, e.device = 3, "cpu"
    e.stage_spec = {"commands": [[2, 0]]}
    matrix = torch.eye(4)
    # Segment direction [0,1,2]/sqrt(5), with a closest point inside the segment.
    matrix[:3, :3] = torch.tensor(
        [[1, 0, 0], [0, 2 / 5**0.5, 1 / 5**0.5], [0, -1 / 5**0.5, 2 / 5**0.5]]
    )
    e.geometry = [
        (dict(body="robot", type="Capsule", radius=0.02, height=0.2 * 5**0.5, axis="Z"), 0, matrix)
    ]
    e.DR_geometry_support = GeometryGaps(e.geometry, {}, "cpu", torch.float32)
    positions = torch.tensor([[[0, 4.5, 0.4]], [[0, 4.6, 0.15]], [[0, 4.6, 0.4]]])
    e.robot = NS(
        body_names=["robot"],
        joint_names=["leg"],
        data=NS(
            body_pos_w=NS(torch=positions),
            body_quat_w=NS(torch=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(3, 1, 4)),
        ),
    )
    e.sensor = NS(body_names=["robot"], data=NS(net_forces_w=NS(torch=torch.ones(3, 1, 3))))
    e.scene = NS(env_origins=torch.zeros(3, 3))
    e.motion_stair_rows = torch.tensor([True, True, False])
    e.motion_stair_edges, e.motion_stair_rise = torch.full((3,), 4.5), torch.full((3,), 0.2)
    e.motion_timing = NS(base=NS(tick=9520), tick=9520)
    e.recovery_snapshot = torch.zeros(3, 32)
    e.student_fault_diagnostics_enabled = True
    e.stair_runtime = StairRuntime(e, configuration())
    if fused:
        from native_stand.simulation.terrain_geometry import primitive_bounds, primitive_box_gaps

        e.stair_runtime.fused_geometry = True
        e.stair_runtime.bounds_kernel = torch.compile(
            primitive_bounds, backend="eager", fullgraph=True
        )
        e.stair_runtime.box_gaps_kernel = torch.compile(
            primitive_box_gaps, backend="eager", fullgraph=True
        )
    terminated, _ = e._get_dones()
    assert terminated.tolist() == [False, True, False]
    assert e.recovery_snapshot[0, 14].item() == pytest.approx(0.2 / 5**0.5 - 0.02, abs=1e-6)
    # An automatic reset and a subsequent observation may change live poses and
    # query geometry again. Neither may overwrite the captured fault-time pose.
    positions.add_(100)
    e.sensor.data.net_forces_w.torch.zero_()
    e._motion_reset_epoch = 1
    e._geometry_gaps()
    e.cfg = NS(closure_fault_m=0.005)
    e.recovery_config = {"initialization": {"severe_penetration_m": 0.005}}
    adapter = MotionProductionAdapter()
    adapter.env, adapter.context = e, NS(run_dir=tmp_path, updates_used=38)
    adapter.record_runtime_fault()
    saved = read_json(tmp_path / "runtime_fault_detail.json")
    assert saved["rows"] == [1]
    geometry = saved["stair_geometry"]
    assert geometry["body_names"] == ["robot"] and geometry["joint_names"] == ["leg"]
    assert geometry["values"]["body_positions_w"][0][0] == pytest.approx([0, 4.6, 0.15])
    assert geometry["values"]["net_contact_forces_w"] == [[[1, 1, 1]]]
    assert geometry["values"]["gaps_m"][0][0] < -saved["severe_penetration_m"]
    assert geometry["colliders"][0]["body_index"] == 0


@pytest.mark.parametrize("terminated", [False, True])
def test_stair_completed_statistics_pass_through_actual_export_and_restore(terminated):
    from test_motion_window_accounting import environment

    from native_stand.simulation.isaac.stair_runtime import StairRuntime
    from native_stand.tasks.motion.maneuver_statistics import RESPONSE_VERSION, episode_class

    e = environment()
    e.stage_spec.update(terrain_families=["stair020", "flat"], stair_rise_m=0.2)
    e.student_actor_valid[:] = True
    e.motion_stair_rows = torch.tensor([True, False])
    e.motion_flat_terrain = ~e.motion_stair_rows
    e.stair_runtime = StairRuntime(e, configuration())
    e.stair_runtime.model.age[0] = 14
    e.stair_runtime.model.success[0] = True
    e.stair_runtime.model.qualified[0] = True
    e.stair_runtime.model.best[0] = 1
    e.stair_runtime.flat_n[1] = 2000
    s = e.onpolicy_episodes
    terminal = torch.tensor([terminated, False])
    s.observe_final((terminal, ~terminal))
    saved = s.completed_state()
    restored = episode_class(object, version=RESPONSE_VERSION)(e)
    restored.restore_completed(saved)
    result = restored.export(100)
    row = result["rows"][0]
    assert row["completed_episodes"] == int(not terminated)
    assert row["pass_fraction"] == int(not terminated)
    assert row["full20cm"] and row["impact_qualified_fraction"] == 1
    assert row["full_stair_pass_fraction"] == int(not terminated)


def test_gpu_quality_refinement_scopes_speed_and_accumulates_without_scalar_reads():
    from test_motion_rollout_hotpath import ScalarReads

    env = NS(
        num_envs=2,
        device="cpu",
        stage_spec={"commands": [[0, 2], [2, 0]]},
        motion_stair_rows=torch.tensor([False, False]),
        motion_flat_terrain=torch.tensor([True, True]),
        motion_action_command=torch.tensor([[0.0, 2.0, 0.34], [2.0, 0.0, 0.34]]),
        recovery_snapshot=torch.zeros(2, 31),
        command_index=torch.tensor([0, 1]),
    )
    runtime = StairRuntime(env, configuration())
    runtime.flat_n[:] = 1000
    runtime.flat_speed[:] = 500  # .5m/s average error: required for straight only
    runtime.flat_drift[:] = 0.9
    from native_stand.tasks.motion.maneuver_targets import mode_masks

    modes = mode_masks(env.motion_action_command, is_flat=env.motion_flat_terrain)
    with ScalarReads() as reads:
        full, quality, passed = runtime.outcomes(
            torch.arange(2),
            torch.ones(2, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool),
            terminated=torch.zeros(2, dtype=torch.bool),
            modes=modes,
        )
    assert reads.count == 0 and full.all() and quality.all()
    assert passed.tolist() == [True, False]
    assert not runtime.extra_count.any()


def test_old_horizontal_quality_is_scoped_but_real_failure_is_preserved():
    from native_stand.simulation.isaac.maneuver_runtime import QualityAdapter

    seen = {}

    class Monitor:
        sent = torch.zeros(2, dtype=torch.bool)

        def observe(self, **kw):
            seen.update(kw)
            return dict(
                terminated=torch.tensor([False, True]), causes=torch.zeros(2, 7, dtype=torch.bool)
            )

    env = NS(
        motion_stair_rows=torch.tensor([True, False]),
        motion_action_command=torch.tensor([[2.0, 0, 0.4], [0, 0, 0.34]]),
        motion_flat_terrain=torch.tensor([False, True]),
    )
    adapter = QualityAdapter(Monitor(), env)
    result = adapter.observe(
        posture=torch.zeros(2, 10),
        wheel_offset=torch.zeros(2),
        height=torch.ones(2) * 0.4,
        contacts=torch.ones(2, 2) * 30,
        target=torch.zeros(2, 2),
        controlled=torch.ones(2, dtype=torch.bool),
        valid=torch.ones(2, dtype=torch.bool),
    )
    assert seen["controlled"].tolist() == [False, True]
    assert result["terminated"].tolist() == [False, True]


def test_actual_reward_consumer_keeps_precontact_tracking_and_HF_once():
    env = NS(
        num_envs=2,
        device="cpu",
        stage_spec={"commands": [[2, 0], [0, 0]]},
        motion_stair_rows=torch.tensor([True, False]),
        motion_flat_terrain=torch.tensor([False, True]),
        motion_action_command=torch.tensor([[2.0, 0, 0.4], [0, 0, 0.34]]),
        standing_snapshot=torch.zeros(2, 10),
    )
    runtime = StairRuntime(env, configuration())

    def reward():
        from native_stand.tasks.motion.maneuver_targets import mode_masks

        dt = torch.tensor([[0.04, -0.01, -0.001]]).expand(2, -1).clone()
        return dict(
            fields=("linear_tracking", "physical_hf_velocity_cost", "effort"),
            raw=dt.clone(),
            density=dt / 0.01,
            dt=dt,
            total=dt.sum(-1),
            eligible=torch.ones(2, dtype=torch.bool),
            maneuver_modes=mode_masks(env.motion_action_command, is_flat=env.motion_flat_terrain),
        )

    env.student_reward_result = reward()
    runtime.apply_reward()
    torch.testing.assert_close(env.student_reward_result["total"], torch.full((2,), 0.029))
    env.student_reward_result = reward()
    runtime.model.contacted[0] = True
    runtime.model.event[0] = 1
    runtime.apply_reward()
    torch.testing.assert_close(env.student_reward_result["total"], torch.tensor([0.989, 0.029]))
    assert not runtime.model.event.any()
    assert env.student_reward_result["dt"][0, 1] == -0.01


def qualified_runtime(n, reward_version=PHASED_VERSION, phase=None):
    from native_stand.tasks.motion.scale_corrections import configuration as speed_config

    env = NS(
        num_envs=n,
        device="cpu",
        stage_spec={"commands": [[2, 0]] * n},
        motion_stair_rows=torch.ones(n, dtype=torch.bool),
        motion_flat_terrain=torch.zeros(n, dtype=torch.bool),
        motion_action_command=torch.tensor([[2.0, 0.0, 0.4]] * n),
        recovery_snapshot=torch.zeros(n, 31),
        standing_snapshot=torch.zeros(n, 10),
        command_index=torch.arange(n),
    )
    if phase:
        env.stage_spec["stair_support_phase"] = {"name": phase}
    courses = {CRUISE_REWARD: CRUISE_COURSE, SPEED_REWARD: SPEED_COURSE, TUCK_REWARD: TUCK_COURSE}
    if reward_version in courses:
        version = courses[reward_version]
        cfg = course_configuration("a" * 64, version)
        env.stage_spec.update(
            maneuver_tasks=["stair020"] * n,
            stair_approach_timing=cfg["stair_approach_timing"],
        )
    runtime = StairRuntime(env, configuration(reward_version), speed_config=speed_config())
    state = physical(n)
    state.update(
        rise=torch.full((n,), 0.02),
        drive_commanded=env.motion_stair_rows.clone(),
        command_speed=torch.full((n,), 2.0),
        approach_deadline=torch.zeros(n, dtype=torch.bool),
        riser_distance=torch.ones(n),
        lateral_speed=torch.zeros(n),
        planar_speed=state["speed"].clone(),
    )
    if reward_version == TUCK_REWARD:
        state.update(
            tuck_hip_to_wheel=torch.tensor([0.34, 0.0]).expand(n, 2, 2).clone(),
            tuck_pitch_rate_rad_s=torch.zeros(n),
            tuck_wheel_front_m=torch.zeros(n, 2),
        )
    return runtime, state


@pytest.mark.parametrize("reward_version", [SPEED_REWARD, TUCK_REWARD])
def test_stair_reward_follows_speed_before_contact_during_climb_and_on_tread(reward_version):
    from native_stand.tasks.motion.maneuver_targets import mode_masks
    from native_stand.tasks.motion.scale_corrections import tracking_terms

    runtime, x = qualified_runtime(2, reward_version, "transfer_to_main_wheels")
    model, env = runtime.model, runtime.env
    env.motion_stair_rows[1] = False
    env.motion_flat_terrain[1] = True
    active = env.motion_stair_rows
    x.update(
        rise=x["rise"].fill_(0.2),
        step_contact=torch.zeros_like(active),
        guide_top_N=torch.zeros(2),
        chassis_top_N=torch.zeros(2),
        invalid_contact_buffer=torch.zeros_like(active),
    )
    for _ in range(100):
        model.observe(x, active)
    assert model.drive_started[0] and not model.contacted.any()
    base = torch.tensor([[2.0, -0.5, 1.5, -0.3, -0.1]]).expand(2, -1).clone()

    def score(gain=None):
        dt = base * 0.01
        r = dict(
            fields=("linear_tracking", "linear_error", "height", "physical_hf_cost", "effort"),
            raw=base.clone(),
            density=base.clone(),
            dt=dt.clone(),
            total=dt.sum(-1),
            eligible=torch.ones(2, dtype=torch.bool),
            maneuver_modes=mode_masks(env.motion_action_command, is_flat=env.motion_flat_terrain),
        )
        env.student_reward_result = r
        # Isolate the tracking fields from one-shot progress and other dense rewards.
        model.reward()
        runtime.apply_reward()
        if gain is None:
            torch.testing.assert_close(r["density"], base, rtol=0, atol=0)
        else:
            wanted = gain * torch.stack(
                tracking_terms(x["speed"][0] - 2, config=runtime.speed_config)
            )
            torch.testing.assert_close(r["density"][0, :2], wanted)
            torch.testing.assert_close(r["dt"][0, :2], wanted * 0.01)
            assert r["density"][0, 2] == 0  # Ordinary posture/height does not block the climb.
        torch.testing.assert_close(r["dt"][1], dt[1], rtol=0, atol=0)
        torch.testing.assert_close(r["dt"][:, 3:], dt[:, 3:], rtol=0, atol=0)
        torch.testing.assert_close(r["total"], r["dt"].sum(-1))

    score()
    x["step_contact"][0] = True
    x["speed"][0] = 0.45  # Impact slows the body; the prior 100ms still admits entry.
    model.observe(x, active)
    assert model.qualified[0] and not model.failed[0]
    score(0.20)
    x["height"][0] = 0.60
    x["wheel_bottom"][0] = 0.20
    x["wheel_rear"][0] = 0.05
    x["whole_rear"][0] = 0.04
    x["upper_force"][0] = 30
    for _ in range(19):
        model.observe(x, active)
    score(0.20)
    model.observe(x, active)
    assert model.transfer_done[0]
    score(1.0)

    def ended():
        return runtime.finish(torch.zeros_like(active), torch.zeros_like(active))[0][0].item()

    assert not ended()  # Supported but still too slow to advance the course.
    x["speed"][0] = 2
    for _ in range(249):
        model.observe(x, active)
    assert not ended()
    x["speed"][0] = 1.5
    model.observe(x, active)
    x["speed"][0] = 2
    for _ in range(250):
        model.observe(x, active)
    assert ended() and model.cruise_resumed[0] and not model.counted_success[0]
    score(1.0)


def test_stair_speed_record_distinguishes_never_reaching_from_not_sustaining_speed():
    from native_stand.tasks.motion.maneuver_targets import mode_masks

    runtime, x = qualified_runtime(4, SPEED_REWARD, "acquire_support")
    env, model = runtime.env, runtime.model
    env.command_index.zero_()
    active = env.motion_stair_rows
    x.update(
        rise=x["rise"].fill_(0.2),
        speed=torch.tensor([0.9, 1.8, 1.9, 0.0]),
        step_contact=torch.zeros_like(active),
        guide_top_N=torch.zeros(4),
        chassis_top_N=torch.zeros(4),
        invalid_contact_buffer=torch.zeros_like(active),
    )
    assert runtime.row_statistics(0)["precontact_speed_mean_mps"] is None
    for _ in range(99):
        model.observe(x, active)
    x["speed"][1] = 0.9
    model.observe(x, active)
    x["step_contact"][:3] = True
    model.observe(x, active)
    modes = mode_masks(env.motion_action_command, is_flat=env.motion_flat_terrain)
    runtime.outcomes(torch.arange(4), active, active, active, terminated=model.failed, modes=modes)
    result = runtime.row_statistics(0)
    assert result["approach_reached_speed_fraction"] == 0.5
    assert result["approach_reached_but_rejected_fraction"] == 0.25
    assert result["precontact_complete_speed_history_fraction"] == 0.75
    assert result["precontact_speed_mean_mps"] == pytest.approx((0.9 + 1.791 + 1.9) / 3)
    assert result["approach_first_reached_mean_s"] == pytest.approx(0.001)
    model.reset(torch.tensor([1]))
    assert model.first_approach_speed_s.tolist()[1] == -1
    assert model.first_approach_speed_s[2] >= 0


def test_stair_tuck_requires_causal_recoil_and_short_rearward_legs_without_tumbling():
    runtime, x = qualified_runtime(5, TUCK_REWARD, "tuck_and_lift")
    model, active = runtime.model, runtime.env.motion_stair_rows
    x.update(
        rise=x["rise"].fill_(0.2),
        step_contact=torch.zeros_like(active),
        guide_top_N=torch.zeros(5),
        chassis_top_N=torch.zeros(5),
        invalid_contact_buffer=torch.zeros_like(active),
    )
    pose = x["tuck_hip_to_wheel"]
    pose[:, :, 0] = 0.27
    pose[:, :, 1] = 0.07
    model.observe(x, active)
    assert not model.tuck.best.any()  # No credit for preemptive tucking before contact.
    pose[:] = torch.tensor([0.34, 0.0])
    for _ in range(100):
        model.observe(x, active)
    x["step_contact"][:4] = True
    x["riser_contact"][:4] = True
    x["wheel_force"][:4] = 15
    x["guide_top_N"][:4] = 22
    x["speed"][:4] = 0.35
    pose[:3, :, 1] = 0.03
    for _ in range(20):
        model.observe(x, active)
    assert model.qualified.tolist() == [True, True, True, True, False]
    assert model.tuck.recoil_m.tolist() == pytest.approx([0.03, 0.03, 0.03, 0, 0])
    assert model.tuck.best[0, 0] > 0 and not model.tuck.best[:, 1:4].any()

    pose[:, :, :] = torch.tensor(
        [
            [[0.285, 0.060]] * 2,  # Real retraction and rear swing while supported.
            [[0.285, 0.060]] * 2,  # Same apparent tuck while pitching forward too far.
            [[0.340, 0.060]] * 2,  # Recoil and lift alone do not shorten the legs.
            [[0.285, 0.000]] * 2,  # Short legs alone do not respond to wheel recoil.
            [[0.285, 0.060]] * 2,  # Apparent motion with no collision.
        ]
    )
    x["wheel_bottom"][:] = 0.145
    x["wheel_bottom"][1] = 0.23
    x["wheel_rear"][1] = 0.08
    x["whole_rear"][1] = 0.08
    x["angles"][0, 0] = 0.28
    x["angles"][1, 0] = 0.70  # Within the angle gate, but tumbling too fast.
    x["tuck_pitch_rate_rad_s"][1] = 10
    for _ in range(19):
        model.observe(x, active)
    assert not runtime.finish(torch.zeros_like(active), torch.zeros_like(active))[0].any()
    assert (model.tuck.best[0, 1:4] > 0).all()
    assert not model.tuck.best[1:, 1:].any()
    assert not model.wheels_cleared.any() and not model.tuck.best[:, 4].any()

    model.observe(x, active)
    ended, _ = runtime.finish(torch.zeros_like(active), torch.zeros_like(active))
    assert ended.tolist() == [True, False, False, False, False]
    assert not model.counted_success.any()
    best = model.tuck.best.clone()
    model.observe(x, active)
    torch.testing.assert_close(model.tuck.best, best)  # No repeated credit for holding it.
    assert model.reward()[0] > 3 and not model.reward().any()
    neighbor = model.tuck.before[1].clone()
    model.reset(torch.tensor([0]))
    assert not model.tuck.has_before[0] and not model.tuck.best[0].any()
    torch.testing.assert_close(model.tuck.before[1], neighbor)


def test_tuck_course_prefers_level_before_touch_and_after_transfer_and_reports_pose():
    from native_stand.tasks.motion.maneuver_targets import mode_masks

    runtime, x = qualified_runtime(2, TUCK_REWARD, "full_single_step")
    env, model = runtime.env, runtime.model
    active = env.motion_stair_rows
    x.update(
        rise=x["rise"].fill_(0.2),
        step_contact=torch.zeros_like(active),
        guide_top_N=torch.zeros(2),
        chassis_top_N=torch.zeros(2),
        invalid_contact_buffer=torch.zeros_like(active),
    )
    x["angles"][1] = torch.deg2rad(torch.tensor([10.0, -6.0]))
    for _ in range(100):
        model.observe(x, active)
    assert not model.contacted.any() and model.density_integral[1] < model.density_integral[0]

    x["step_contact"].fill_(True)
    model.observe(x, active)
    x["height"].fill_(0.60)
    x["wheel_bottom"].fill_(0.20)
    x["wheel_rear"].fill_(0.05)
    x["whole_rear"].fill_(0.04)
    x["upper_force"].fill_(30)
    for _ in range(20):
        model.observe(x, active)
    assert model.transfer_done.all() and not model.failed.any()
    model.reward()
    model.observe(x, active)
    assert model.density_integral[1] < model.density_integral[0]
    modes = mode_masks(env.motion_action_command, is_flat=env.motion_flat_terrain)
    runtime.outcomes(torch.arange(2), active, active, active, terminated=~active, modes=modes)
    tilted = runtime.row_statistics(1)
    assert tilted["stair_pose_sampled_fraction"] == 1
    for metric in ("rms", "peak"):
        assert tilted[f"stair_mean_episode_pitch_{metric}_deg"] == pytest.approx(10, abs=1e-4)
        assert tilted[f"stair_mean_episode_roll_{metric}_deg"] == pytest.approx(6, abs=1e-4)


@pytest.mark.parametrize("reward_version", [CRUISE_REWARD, SPEED_REWARD, TUCK_REWARD])
def test_20cm_full_cruise_needs_one_second_of_command_following_on_the_tread(reward_version):
    runtime, x = qualified_runtime(6, reward_version, "full_single_step")
    model, active = runtime.model, runtime.env.motion_stair_rows
    x.update(
        rise=x["rise"].fill_(0.2),
        step_contact=torch.zeros_like(active),
        guide_top_N=torch.zeros(6),
        chassis_top_N=torch.zeros(6),
        invalid_contact_buffer=torch.zeros_like(active),
    )
    for _ in range(100):
        model.observe(x, active)
    x["step_contact"].fill_(True)
    model.observe(x, active)
    assert model.qualified.all()
    x.update(
        height=torch.full((6,), 0.6),
        speed=torch.tensor([2.0, 0.0, 2.35, 2.0, 2.0, 2.0]),
        lateral_speed=torch.tensor([0.0, 0.0, 0.0, 0.21, 0.0, 0.0]),
        command_speed=torch.tensor([2.0, 2.0, 2.0, 2.0, 0.0, 2.0]),
        wheel_bottom=torch.full((6, 2), 0.2),
        wheel_rear=torch.full((6, 2), 0.05),
        whole_rear=torch.full((6,), 0.04),
        upper_force=torch.tensor([[30.0, 30.0]] * 5 + [[30.0, 0.0]]),
    )
    # A support interruption starts the stable-cruise window over.
    for _ in range(60):
        model.observe(x, active)
    x["upper_force"][0, 1] = 0
    model.observe(x, active)
    assert not model.hold.any()
    x["upper_force"][0, 1] = 30
    for _ in range(999):
        model.observe(x, active)
    assert not model.success.any()
    model.reward()
    model.observe(x, active)
    ended, _ = runtime.finish(torch.zeros_like(active), torch.zeros_like(active))
    assert ended.tolist() == [True, False, False, False, False, False]
    assert model.counted_success.tolist() == ended.tolist()
    assert model.reward()[0] > 10 and not model.reward().any()
    if reward_version == TUCK_REWARD:
        assert model.tuck.best[0, 4] > 0
        assert model.tuck.best[5, 4] == 0


def test_stair_pair_kernel_separates_riser_from_real_tread_support():
    wp = pytest.importorskip("warp")

    from native_stand.simulation.isaac.stair_contacts import _stair_pair_loads

    def array(data, dtype):
        return wp.array(data, dtype=dtype, device="cpu")

    result = wp.zeros((3, 3), dtype=wp.float32, device="cpu")
    wp.launch(
        _stair_pair_loads,
        dim=3,
        inputs=[
            array([[40.0], [30.0], [60.0], [80.0], [90.0]], wp.float32),
            array(
                [(0, 4.5, 0.1), (0, 4.59, 0.2), (0, 4.5, 0.2), (0, 4.59, 0.2), (3, 4.59, 0.2)],
                wp.vec3,
            ),
            array([(0, -1, 0), (0, 0, 1), (0, -0.8, 0.6), (0, 0, 1), (0, 0, 1)], wp.vec3),
            array([[0.0], [0.0], [0.0], [0.02], [0.0]], wp.float32),
            array([[3], [2], [1]], wp.uint32),
            array([[0], [3], [5]], wp.uint32),
            array([0, 0, 0], wp.int32),
            array([2, 0, 1], wp.int32),
            array([(0, 0, 0)], wp.vec3),
            array([4.5], wp.float32),
            array([0.2], wp.float32),
            5.0,
            0.7,
            0.008,
            0.005,
        ],
        outputs=[result],
        device="cpu",
    )
    torch.testing.assert_close(
        wp.to_torch(result), torch.tensor([[0, 0, 0], [0, 0, -1], [30, 88, 130.0]])
    )


def test_20cm_support_milestone_needs_sustained_load_and_is_not_full_success():
    runtime, x = qualified_runtime(4, SUPPORT_REWARD, "acquire_support")
    model, active = runtime.model, runtime.env.motion_stair_rows
    x.update(
        rise=x["rise"].fill_(0.2),
        step_contact=torch.zeros_like(active),
        guide_top_N=torch.zeros(4),
        chassis_top_N=torch.zeros(4),
        invalid_contact_buffer=torch.zeros_like(active),
    )
    for _ in range(100):
        model.observe(x, active)
    x["riser_contact"].fill_(True)
    x["step_contact"].fill_(True)
    model.observe(x, active)
    assert model.qualified.all()
    x["riser_contact"].fill_(False)
    x["guide_top_N"][:] = torch.tensor([30.0, 500.0, 30.0, 30.0])
    x["wheel_force"].fill_(10.0)
    x["wheel_bottom"][:2] = 0.15
    x["wheel_bottom"][3] = 0.15
    x["invalid_contact_buffer"][3] = True
    for tick in range(20):
        if tick:
            x["guide_top_N"][1] = 0
        model.observe(x, active)
    assert model.support_seen.tolist() == [True, False, True, False]
    assert model.support_acquired.tolist() == [True, False, False, False]
    terminated, _ = runtime.finish(torch.zeros_like(active), torch.zeros_like(active))
    assert terminated.tolist() == [True, False, False, True]
    assert not model.counted_success.any()
    assert model.counted_milestone.tolist() == [True, False, False, False]
    assert model.reward()[0] >= 3
    assert not model.reward().any()
    runtime.model.reset(torch.tensor([0]))
    assert not model.support_seen[0] and model.support_seen[2]


@pytest.mark.parametrize("version", [SUPPORT_COURSE, CRUISE_COURSE, SPEED_COURSE, TUCK_COURSE])
def test_fixed_20cm_course_advances_by_phase_and_does_not_inherit_low_stair_pass(version):
    from test_motion_spin_branches import report

    cfg = course_configuration("a" * 64, version)
    strategy = resolve(version)
    historical = course_configuration("b" * 64, QUALIFIED_VERSION)
    old = resolve(QUALIFIED_VERSION).initial_state({"branch_course": historical})
    old["levels"].update(stair020=6, turn_fp=2, rough_pitted_road_H1=1)
    old["stair_nominal_mastered"] = True
    state = strategy.implementation.initial_state(cfg, old)
    assert state["levels"].get("turn_fp") == (None if version in (SPEED_COURSE, TUCK_COURSE) else 2)
    assert state["levels"]["rough_pitted_road_H1"] == 1 and not state["stair_nominal_mastered"]
    for i, expected in enumerate(
        (
            "tuck_and_lift" if version == TUCK_COURSE else "acquire_support",
            "transfer_to_main_wheels",
            "full_single_step",
        )
    ):
        stage = strategy.stage_config(state["stage"], 2560, state=state)
        assert stage["stair_rise_m"] == 0.2 and stage["stair_support_phase"]["name"] == expected
        assert stage["stair_full_target"] is (i == 2)
        for w in (1, 2):
            frame = report(state, "motion")
            for row, profile in zip(frame["rows"], stage["identified_profiles"], strict=True):
                row["profile"] = profile
            state, decision = strategy.advance(state, frame, (2 * i + w) * 100, envs=2560)
            stage = strategy.stage_config(state["stage"], 2560, state=state)
        assert state["levels"]["stair020"] == min(i + 1, 2)
        assert decision["full20cm_accepted"] is (i == 2)


@pytest.mark.parametrize("version", [SPEED_COURSE, TUCK_COURSE])
def test_speed_recovery_course_needs_two_windows_preserving_same_height_flat_cruise(version):
    from test_motion_spin_branches import report

    cfg = course_configuration("a" * 64, version)
    strategy = resolve(version)
    state = strategy.initial_state({"branch_course": cfg})
    stage = strategy.stage_config(0, 4096, state=state)
    rows = list(zip(stage["maneuver_tasks"], stage["slot_counts"], strict=True))
    assert sum(n for axis, n in rows if axis == "stair020") / 4096 == pytest.approx(0.32, abs=0.001)
    assert sum(n for axis, n in rows if axis == "stair_approach_cruise") / 4096 == pytest.approx(
        0.24, abs=0.001
    )
    assert not any(axis.startswith("turn_") for axis, _ in rows)

    for upd, flat_pass in ((100, 1), (200, None), (300, 0.9), (400, 1), (500, 1)):
        frame = report(state, "motion")
        stage = strategy.stage_config(state["stage"], 2560, state=state)
        for r, prof in zip(frame["rows"], stage["identified_profiles"], strict=True):
            r["profile"] = prof
            if r["purpose"] == "dq_plus_general_DR":
                # Keep the independent shared DR frontier constant in this gate test.
                r["pass_fraction"] = 0.0
            if r["axis"] == "stair_approach_cruise" and prof == -1:
                r["pass_fraction"] = flat_pass
                if flat_pass is None:
                    r.update(ended_episodes=0, completed_episodes=0)
        state, decision = strategy.advance(state, frame, upd, envs=2560)
        verdict = decision["decisions"]["stair020"]
        assert verdict["passed"]  # Stair evidence alone is insufficient.
        assert verdict.get("promotion_blocked", False) is (flat_pass is None or flat_pass < 0.95)
        assert not decision["DR_promoted"]
        assert state["levels"]["stair020"] == int(upd == 500)


def test_qualified_stair_rejects_bad_entry_and_reports_reasons():
    from native_stand.tasks.motion.maneuver_targets import mode_masks

    runtime, state = qualified_runtime(4)
    model, env = runtime.model, runtime.env
    active = env.motion_stair_rows
    state["speed"][1] = 1.1
    state["height"][2] = 0.35
    for _ in range(100):
        model.observe(state, active)
    assert model.approach_best[0] > model.approach_best[1:3].amax()
    model.reward()
    state["riser_contact"][:3] = True
    state["approach_deadline"][3] = True
    model.observe(state, active)
    assert model.qualified.tolist() == [True, False, False, False]
    state["wheel_bottom"].fill_(0.04)
    state["wheel_force"].zero_()
    for _ in range(9):
        model.observe(state, active)
    terminated, timeout = runtime.finish(~active, active)
    assert terminated.tolist() == [False, True, True, True] and not timeout.any()
    reward = model.reward()
    assert reward[0] > 1.5
    torch.testing.assert_close(reward[1:], torch.tensor([-8.0, -8.0, -8.00025]))
    assert model.best[1:].eq(0).all()
    finished = torch.arange(1, 4)
    full, good, passed = runtime.outcomes(
        finished,
        active[finished],
        active[finished],
        active[finished],
        terminated=terminated[finished],
        modes=mode_masks(env.motion_action_command, is_flat=env.motion_flat_terrain),
    )
    assert full.all() and not (good | passed).any()
    stats = dict(zip(runtime.extra_fields, runtime.extra_sums.T.tolist(), strict=True))
    assert stats["contact_fraction"] == [0, 1, 1, 0]
    assert stats["precontact_speed_rejected_fraction"] == [0, 1, 0, 0]
    assert stats["precontact_height_rejected_fraction"] == [0, 0, 1, 0]
    model.reset(torch.tensor([1]))
    assert not model.failed[1] and model.failed[2] and not model.entry_counts[1].any()


def test_qualified_stair_bonus_and_scoring_share_the_true_terminal(monkeypatch):
    from native_stand.simulation.isaac.maneuver_runtime import environment_class
    from native_stand.tasks.motion.maneuver_targets import mode_masks

    runtime, state = qualified_runtime(3)
    model, env = runtime.model, runtime.env
    active = env.motion_stair_rows
    for _ in range(100):
        model.observe(state, active)
    state["riser_contact"].fill_(True)
    model.observe(state, active)
    model.reward()
    state.update(
        height=torch.full((3,), 0.42),
        speed=torch.zeros(3),
        planar_speed=torch.tensor([0.0, 0.0, 0.23]),
        wheel_bottom=torch.full((3, 2), 0.020),
        wheel_rear=torch.full((3, 2), 0.05),
        whole_rear=torch.full((3,), 0.04),
        upper_force=torch.full((3, 2), 30.0),
    )
    for _ in range(999):
        model.observe(state, active)
    model.reward()
    assert not model.success.any()

    class Base:
        def _get_dones(self):
            return torch.tensor([False, True, False]), torch.ones(3, dtype=torch.bool)

    step = environment_class(Base, {})()
    step.__dict__.update(vars(env))
    step.stair_runtime = runtime
    step.maneuver_ready = True
    step.rise_hold = NS(normal_timeout=torch.zeros(3, dtype=torch.bool))
    step.episode_result_snapshot = torch.zeros((3, 5), dtype=torch.bool)
    runtime.env = step
    runtime.sample = lambda: model.observe(state, active)
    raw = torch.zeros((3, 1))
    step.student_reward_result = dict(
        fields=("physical_HF",),
        raw=raw.clone(),
        density=raw.clone(),
        dt=raw.clone(),
        total=raw.sum(-1),
        eligible=active,
        maneuver_modes=mode_masks(env.motion_action_command, is_flat=env.motion_flat_terrain),
    )

    def collect(result):
        ids = result[0].nonzero().flatten()
        full, _, passed = runtime.outcomes(
            ids,
            active[ids],
            active[ids],
            active[ids],
            terminated=result[0][ids],
            modes=step.student_reward_result["maneuver_modes"],
        )
        assert full.tolist() == passed.tolist() == [True, False]

    step.onpolicy_episodes = NS(observe_final=collect)
    monkeypatch.setattr("native_stand.simulation.isaac.maneuver_runtime.apply", lambda *args: None)
    ended, timeout = step._get_dones()
    assert ended.tolist() == [True, True, False] and not timeout.any()
    torch.testing.assert_close(
        step.student_reward_result["total"][:2] - 0.001 * (1 - 0.35),
        torch.tensor([10.0, 0.0]),
        atol=2e-6,
        rtol=0,
    )
    assert model.sent.tolist() == [True, False, False] and not model.reward().any()


def test_qualified_stair_charges_the_same_force_spike_anywhere_in_policy_step():
    runtime, state = qualified_runtime(2)
    model, active = runtime.model, runtime.env.motion_stair_rows
    for _ in range(100):
        model.observe(state, active)
    state["riser_contact"].fill_(True)
    model.observe(state, active)
    model.reward()
    for substep in range(10):
        state["guide_force"][:] = torch.tensor(
            [18000.0 if substep == tick else 0.0 for tick in (2, 9)]
        )
        model.observe(state, active)
    expected = -0.35 * 0.01 - 0.5 * 0.001 * torch.log1p(torch.tensor(12.0**2))
    torch.testing.assert_close(model.reward(), expected.repeat(2))


def test_qualified_stair_keeps_old_levels_and_uses_a_two_window_foundation_gate():
    from test_motion_spin_branches import report

    original = course_configuration("a" * 64)
    old = resolve(original["version"]).initial_state({"branch_course": original})
    old["levels"].update(stair020=3, turn_fp=2)
    old["streaks"]["stair020"] = 1
    old["DR_episode_counters"] = [5, 9]
    cfg = course_configuration("b" * 64, QUALIFIED_VERSION)
    strategy = resolve(QUALIFIED_VERSION)
    state = strategy.implementation.initial_state(cfg, old)
    assert state["levels"]["turn_fp"] == 2 and state["levels"]["stair020"] == 0
    assert state["streaks"]["stair020"] == 0 and state["DR_episode_counters"] == [5, 9]
    rows = strategy.implementation.task_rows(state, 4096)
    stair_count = sum(row["count"] for row in rows if row["axis"].startswith("stair"))
    assert stair_count / 4096 == pytest.approx(0.56, abs=0.002)
    assert len(QUALIFIED_RISES) == len(cfg["targets"]["stair020"])

    def mixed_review(state, anchor_fail=False):
        sample = report(state, "motion")
        stage = strategy.stage_config(state["stage"], 2560, state=state)
        for row, profile in zip(sample["rows"], stage["identified_profiles"], strict=True):
            row["profile"] = profile
            if row["purpose"] == "anchor_yaw_positive_0" or (
                anchor_fail and row["purpose"] == "clean_standing"
            ):
                row["pass_fraction"] = 0.0
        return sample

    blocked, _ = strategy.advance(state, mixed_review(state, anchor_fail=True), 100, envs=2560)
    assert blocked["streaks"]["stair020"] == 0
    for update in (200, 300, 400, 500, 600, 700):
        state, decision = strategy.advance(state, mixed_review(state), update, envs=2560)
        assert decision["retention_gate"]["status"] == "FAILED"
    assert decision["stair_rise_m"] == 0.06
    assert decision["decisions"]["stair020"]["promotion_blocked"]
    assert not state["stair_nominal_mastered"] and state["levels"]["turn_fp"] == 2


@pytest.mark.parametrize(
    "reward_version",
    [
        configuration()["version"],
        PHASED_VERSION,
        SUPPORT_REWARD,
        CRUISE_REWARD,
        SPEED_REWARD,
        TUCK_REWARD,
    ],
)
def test_actual_PPO_assembly_capture_and_same_run_restore_keep_new_stair_semantics(
    tmp_path,
    monkeypatch,
    reward_version,
):
    from tensordict import TensorDict

    from native_stand.artifacts.checkpoint import load_complete_state
    from native_stand.experiments import worker
    from native_stand.experiments.budget import Budget
    from native_stand.experiments.owner import create_run
    from native_stand.experiments.state import RunStateStore
    from native_stand.learning.ppo.source_anchor import KEY
    from native_stand.simulation.isaac.motion_backend import MotionProductionAdapter
    from native_stand.students.resume import rng_state
    from native_stand.tasks.motion.maneuver_statistics import RESPONSE_VERSION, episode_class

    job, _, _ = allocated(tmp_path, reward_version=reward_version)
    job.assets["prefix_output_contract_sha256"] = file_sha256(job.assets["prefix_output_contract"])
    # Portable boundary replaces only external asset verification and physical
    # environment construction; real source validation, course, PPO and IO run.
    monkeypatch.setattr("native_stand.simulation.stair_scene.load_scene", lambda c: object())
    # Small fixture retains its genuine877 source; production recipe's881
    # validation is checked separately using the actual complete checkpoint.
    monkeypatch.setattr("native_stand.simulation.isaac.motion_backend.validate_job", lambda j: True)
    directory = create_run(job, runs_root=tmp_path / "runs", run_id=job.name)
    Budget.create(directory / "budget.json", smoke_updates=0, formal_updates=10000)
    RunStateStore(directory).create(run_id=job.name, owner={"pid": 0}, stage="formal")
    context = worker._new_context(directory, "formal", suffix="ab" * 8)

    def physics_boundary(adapter):
        env = NS(
            num_envs=4,
            device="cpu",
            stage_spec=adapter.spec["curriculum"]["stages"][0],
            identified_dr=NS(episodes=torch.ones(4, dtype=torch.long)),
            transient_events=NS(summary=lambda: {}),
        )
        env.stair_runtime = StairRuntime(
            env, configuration(reward_version), speed_config=job.reward.fields["scale_corrections"]
        )
        env.onpolicy_episodes = episode_class(object, version=RESPONSE_VERSION)(env)
        adapter.env = env
        adapter.obs = TensorDict(
            dict(
                student_actor=torch.zeros(4, 31),
                student_critic=torch.zeros(4, job.model.critic_input),
                recovery_actor_valid=torch.ones(4, 1, dtype=torch.bool),
                **{KEY: torch.full((4, 1), -1, dtype=torch.long)},
            ),
            batch_size=[4],
        )
        adapter.modules = {"rng_state": rng_state}

    monkeypatch.setattr(MotionProductionAdapter, "_open_environment", physics_boundary)
    monkeypatch.setattr(MotionProductionAdapter, "_write_restoration", lambda self: None)
    first = MotionProductionAdapter()
    try:
        first.build(context, "formal", None)
        assert (
            first.algorithm.actor_update_enabled
            and first.state["version"] == job.curriculum.version
        )
        first.env.stair_runtime.extra_count[0] = 3
        first.env.stair_runtime.extra_sums[0] = 4
        payload = first.capture(context, {})
        reference = context.save(payload, update=0, stage="formal")
        # No PPO step was performed by this CPU engineering verification.
        restored = MotionProductionAdapter()
        restored.build(context, "formal", load_complete_state(reference["checkpoint"]))
        equal_tree(payload["actor"], restored.algorithm.actor.state_dict())
        equal_tree(payload["critic"], restored.algorithm.critic.state_dict())
        equal_tree(payload["optimizer"], restored.algorithm.optimizer.state_dict())
        assert restored.source["warmup_updates_done"] == 50
        assert restored.env.stair_runtime.extra_count[0] == 3
        assert restored.env.stair_runtime.extra_sums[0].eq(4).all()
        assert restored.state == first.state
    finally:
        context.metrics.close()


def allocated(tmp_path, *, reward_version=configuration()["version"]):
    job, source, obs = prepared_wide(tmp_path)

    def ref(p):
        return dict(path=str(p), sha256=file_sha256(p))

    record = read_json(job.assets["branch_initialization"]["path"])
    for key in ("observed_state", "observed_budget"):
        p = Path(record[key]["path"])
        v = read_json(p)
        if key == "observed_state":
            v["status"] = "STOPPED_BOUNDED"
        else:
            v["attempts"] = {}
        write_json(p, v)
        record[key] = ref(p)
    fields = copy.deepcopy(job.reward.fields)
    fields["stair"] = configuration(reward_version)
    old_reward = job.as_run_record()["reward"]
    dummy = tmp_path / "stair_asset.json"
    write_json(dummy, dict(version="portable_stub"))
    dummy_ref = ref(dummy)
    job = replace(
        job,
        name="stair_new_grant",
        reward=replace(job.reward, version=reward_version, fields=fields),
        limits=replace(job.limits, smoke_updates=0, formal_updates=10000),
        assets={
            **job.assets,
            "stair_scene": {
                "version": "fixture",
                **{key: dummy_ref for key in ("usd", "metadata", "mjcf")},
            },
            "preparation_only": False,
            "new_independent_authorization": True,
            "original_online_limit": 15152,
        },
    )
    course_version = {
        PHASED_VERSION: QUALIFIED_VERSION,
        SUPPORT_REWARD: SUPPORT_COURSE,
        CRUISE_REWARD: CRUISE_COURSE,
        SPEED_REWARD: SPEED_COURSE,
        TUCK_REWARD: TUCK_COURSE,
    }.get(reward_version)
    execution = confirmation_execution_identity(job)
    cfg = (
        course_configuration(execution, course_version)
        if course_version
        else course_configuration(execution)
    )
    job = replace(
        job,
        curriculum=replace(job.curriculum, version=cfg["version"], stages=(cfg,)),
        assets={**job.assets, "branch_course": cfg},
    )
    grant = tmp_path / "grant.json"
    write_json(
        grant,
        dict(
            status="APPROVED",
            run_id=job.name,
            branch="motion",
            updates=10000,
            preserved_consumption=5152,
        ),
    )
    settlement = tmp_path / "settlement_new.json"
    write_json(
        settlement,
        dict(
            state=record["observed_state"],
            budget=record["observed_budget"],
            consumed_total=5152,
            retired_remaining_updates=4945,
        ),
    )
    plan = tmp_path / "allocation.json"
    write_json(
        plan,
        dict(
            version="selected_branch_shared_allocations_v1",
            settlement_sha256=file_sha256(settlement),
            already_consumed_updates=5152,
            remaining_before_allocation=10000,
            allocations=[
                dict(
                    run_id=job.name,
                    branch="motion",
                    smoke_updates=0,
                    formal_updates=10000,
                    source_sha256=job.initialization.sha256,
                    output_contract_sha256=job.assets["output_contract_sha256"],
                    execution_sha256=cfg["confirmation_execution_sha256"],
                )
            ],
        ),
    )
    record.update(
        version=ALLOCATED_STAIR_COURSE,
        budget_status="MOTION_TRAINING",
        new_authorization=ref(grant),
        retired_remaining_updates=4945,
        settlement=ref(settlement),
        allocation=ref(plan),
        target_course_sha256=json_digest(cfg),
        reward_transition=dict(
            source_sha256=json_digest(old_reward),
            target_sha256=json_digest(job.as_run_record()["reward"]),
            target_version=reward_version,
        ),
    )
    p = tmp_path / "allocated.json"
    write_json(p, record)
    job.assets["branch_initialization"] = ref(p)
    return job, source, obs


def test_new_grant_preserves_dual_Adam_std_RNG_and_never_refunds_unsaved_updates(tmp_path):
    job, source, _ = allocated(tmp_path)
    assert require_allocated(job)["formal_updates"] == 10000
    loaded = _resolve_source(job, None)
    for name in ("actor", "critic", "optimizer", "std", "training_rng", "warmup_updates_done"):
        equal_tree(source[name], loaded.payload[name])
    assert (
        job.assets["historical_online_updates"] - loaded.payload["online_updates_including_smoke"]
        == 55
    )


def test_reset_optimization_full_continuation_keeps_course_and_starts_new_window(tmp_path):
    from native_stand.artifacts.checkpoint import save_full

    job, source, _ = allocated(tmp_path, reward_version=TUCK_REWARD)
    loaded = _resolve_source(job, None)
    record_path = Path(job.assets["branch_initialization"]["path"])
    record = read_json(record_path)

    def ref(path):
        return dict(path=str(path), sha256=file_sha256(path))

    run_path = Path(record["source_run"]["path"])
    state_path = Path(record["observed_state"]["path"])
    parent = tmp_path / "old_stair"
    cp = parent / "checkpoints/model_update_3055.pt"
    payload = loaded.payload
    payload.update(
        update=3055,
        run_identity=str(parent),
        logical_run_id="v10_fixture",
        counters={"new_run_updates": 3055},
        course_updates=1100,
        online_updates_including_smoke=5152,
        completed_episode_statistics={"old": True},
        pending_training_candidate={"old": True},
    )
    course = payload["motion_course_state"]
    course["levels"]["stair020"] = 1
    course.update(stage=5, last_training_update=1100)
    course["DR_episode_counters"] = [2] * job.runtime.envs
    save_full(cp, payload)
    old_config = job.as_run_record()
    # Existing parent consumed 3,055 updates after its 2,097 historical ones.
    old_config["assets"].update(original_online_limit=10097, historical_online_updates=2097)
    write_json(run_path, dict(run_id="previous", logical_run_id="v10_fixture", config=old_config))
    state = read_json(state_path)
    state["latest_model"] = dict(checkpoint=str(cp), sha256=file_sha256(cp), update=3055)
    write_json(state_path, state)
    record.pop("reward_transition")
    record.pop("new_authorization")
    record.update(
        version=CONTINUED_COURSE,
        preserve_course=True,
        source_run=ref(run_path),
        observed_state=ref(state_path),
        source={**ref(cp), "model_local_update": 3055, "full_checkpoint": True},
        source_model_online_updates=5152,
        retired_remaining_updates=0,
    )
    settlement = Path(record["settlement"]["path"])
    write_json(
        settlement,
        dict(
            state=record["observed_state"],
            budget=record["observed_budget"],
            consumed_total=5152,
            retired_remaining_updates=0,
        ),
    )
    allocation = Path(record["allocation"]["path"])
    plan = read_json(allocation)
    plan.update(settlement_sha256=file_sha256(settlement), remaining_before_allocation=4945)
    plan["allocations"][0].update(formal_updates=4945, source_sha256=file_sha256(cp))
    write_json(allocation, plan)
    record.update(settlement=ref(settlement), allocation=ref(allocation))
    write_json(record_path, record)
    job = replace(
        job,
        initialization=replace(job.initialization, checkpoint=cp, sha256=file_sha256(cp)),
        limits=replace(job.limits, formal_updates=4945),
        assets={
            **job.assets,
            "branch_initialization": ref(record_path),
            "original_online_limit": 10097,
            "new_independent_authorization": False,
            "motion_model_property_reset": "motion_physx_property_reset_v1",
        },
    )
    assert require_allocated(job)["formal_updates"] == 4945
    actual = _resolve_source(job, None).payload
    assert actual["motion_course_state"] == course and actual["course_updates"] == 1100
    assert (
        "completed_episode_statistics" not in actual and "pending_training_candidate" not in actual
    )
    for name in ("actor", "critic", "optimizer", "std", "training_rng", "warmup_updates_done"):
        equal_tree(source[name], actual[name])
    with pytest.raises(ValueError, match="同课程、奖励与采样布局"):
        _resolve_source(replace(job, runtime=replace(job.runtime, envs=4096)), None)


@pytest.mark.parametrize("identity_mismatch", [None, "logical_run", "model_update", "run_path"])
def test_stair_reselection_uses_earlier_indexed_full_state_and_final_charges(
    tmp_path, identity_mismatch
):
    from native_stand.artifacts.checkpoint import save_full

    job, source, _ = allocated(tmp_path, reward_version=CRUISE_REWARD)
    original = Path(job.assets["branch_initialization"]["path"])
    record = read_json(original)

    def reference(path):
        return dict(path=str(path), sha256=file_sha256(path))

    run, snapshot = (Path(record[k]["path"]) for k in ("source_run", "observed_state"))
    run_info, state = read_json(run), read_json(snapshot)
    parent = tmp_path / run_info["run_id"]
    source.update(
        run_identity=str(parent), logical_run_id="old-stair", counters={"new_run_updates": 3000}
    )
    if identity_mismatch == "logical_run":
        source["logical_run_id"] = "another-stair-run"
    elif identity_mismatch == "model_update":
        source["counters"]["new_run_updates"] = 2999
    elif identity_mismatch == "run_path":
        source["run_identity"] = str(tmp_path / "another-stair-run")
    chosen = parent / "checkpoints/model_update_3000.pt"
    final = chosen.with_name("model_update_3055.pt")
    save_full(chosen, source)
    save_full(final, {**source, "update": 3055})
    selection = dict(checkpoint=str(chosen), sha256=file_sha256(chosen), update=3000)
    terminal = dict(checkpoint=str(final), sha256=file_sha256(final), update=3055)
    state["latest_model"] = terminal
    write_json(snapshot, state)
    run_info["logical_run_id"] = "old-stair"
    original_reward = run_info["config"]["reward"]
    original_reward.update(version=SUPPORT_REWARD)
    original_reward["fields"]["stair"] = configuration(SUPPORT_REWARD)
    run_info["config"]["assets"]["stair_scene"] = job.assets["stair_scene"]
    write_json(run, run_info)
    index = tmp_path / "inventory.json"
    write_json(index, {"checkpoints": [selection, terminal]})
    settlement = Path(record["settlement"]["path"])
    write_json(
        settlement,
        dict(
            state=reference(snapshot),
            budget=record["observed_budget"],
            consumed_total=5152,
            retired_remaining_updates=0,
        ),
    )
    allocation = Path(record["allocation"]["path"])
    plan = read_json(allocation)
    plan.update(settlement_sha256=file_sha256(settlement), remaining_before_allocation=4945)
    plan["allocations"][0].update(formal_updates=4945, source_sha256=selection["sha256"])
    write_json(allocation, plan)
    record.pop("new_authorization")
    record.update(
        version=CONTINUED_COURSE,
        selected_checkpoint_inventory=reference(index),
        source_run=reference(run),
        observed_state=reference(snapshot),
        source={**reference(chosen), "model_local_update": 3000, "full_checkpoint": True},
        retired_remaining_updates=0,
        allocation=reference(allocation),
        settlement=reference(settlement),
    )
    record["reward_transition"].update(
        source_version=SUPPORT_REWARD, source_sha256=json_digest(original_reward)
    )
    write_json(original, record)
    job = replace(
        job,
        initialization=replace(job.initialization, checkpoint=chosen, sha256=selection["sha256"]),
        limits=replace(job.limits, formal_updates=4945),
        assets={
            **job.assets,
            "branch_initialization": reference(original),
            "original_online_limit": 10097,
            "new_independent_authorization": False,
        },
    )
    assert require_allocated(job)["formal_updates"] == 4945
    if identity_mismatch is not None:
        # Bind every file SHA to the supplied bytes: the production load boundary
        # must reject actual source identity mismatch, not merely stale metadata.
        before = {str(p): file_sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
        with pytest.raises(ValueError, match="逻辑run或模型进度不同"):
            _resolve_source(job, None)
        assert before == {str(p): file_sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
        return
    loaded = _resolve_source(job, None)
    assert loaded.path == chosen and read_json(snapshot)["latest_model"] == terminal
    assert loaded.payload["online_updates_including_smoke"] == 5097
    for key in ("actor", "critic", "optimizer", "std", "training_rng"):
        equal_tree(source[key], loaded.payload[key])
    write_json(index, {"checkpoints": [terminal]})  # rehashing an incomplete list still rejects
    record["selected_checkpoint_inventory"] = reference(index)
    write_json(original, record)
    job.assets["branch_initialization"] = reference(original)
    with pytest.raises(ValueError, match="清单不一致"):
        require_allocated(job)


@pytest.mark.parametrize("change", ["PD", "reward_base", "reward_SHA", "budget"])
def test_explicit_stair_semantic_transition_does_not_loosen_other_contracts(tmp_path, change):
    job, _, _ = allocated(tmp_path)
    if change == "PD":
        job = replace(job, control=replace(job.control, leg_kp=41))
    elif change == "reward_base":
        job = replace(job, reward=replace(job.reward, weights=tuple([1.0] * 14)))
    elif change == "reward_SHA":
        job.reward.fields["stair"]["success_bonus"] += 1
    else:
        job = replace(job, limits=replace(job.limits, formal_updates=10001))
    with pytest.raises(ValueError):
        require_allocated(job)
        _resolve_source(job, None)
