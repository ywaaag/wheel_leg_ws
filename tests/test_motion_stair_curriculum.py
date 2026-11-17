"""Stair scene, actual CLI assembly and completion gates without physical integration."""

import copy
import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from native_stand.artifacts.io import file_sha256
from native_stand.simulation.motion_replication_probe import command_at, validate
from native_stand.simulation.stair_scene import VERSION, load_scene
from native_stand.tasks.motion.stair_curriculum import SPEED2_VERSION, configuration, score

FROZEN_TEST_SCOPE = "PORTABLE"


def scene(tmp_path):
    xml = ET.Element("mujoco")
    world = ET.SubElement(xml, "worldbody")
    for i in range(3):
        ET.SubElement(
            world,
            "geom",
            type="box",
            size=f"2.5 2.5 {(i + 1) * .1}",
            pos=f"{2.5 + i * 5} 0 {(i + 1) * .1}",
        )
    (tmp_path / "source.xml").write_text(ET.tostring(xml, encoding="unicode"))
    (tmp_path / "source.usdc").write_bytes(b"fixture identity; not USD parser evidence")
    metadata = dict(
        units="metres",
        up_axis="Z",
        ascent_direction="+X",
        rise_m=0.2,
        tread_length_m=5,
        tread_width_m=5,
        count=3,
        ground_included=False,
    )
    (tmp_path / "source.json").write_text(json.dumps(metadata))
    return dict(
        version=VERSION,
        selected_steps=[1],
        asset_x_to_world="+Y",
        approach_length_m=6.0,
        friction=[0.5, 0.0, 0.0],
        **{
            name: dict(path=str(tmp_path / file), sha256=file_sha256(tmp_path / file))
            for name, file in [
                ("metadata", "source.json"),
                ("mjcf", "source.xml"),
                ("usd", "source.usdc"),
            ]
        },
    )


def protocol(tmp_path):
    case = dict(
        name="single020",
        scenario="stair020",
        role="development",
        seed=42,
        duration_s=12.0,
        score_window_s=[10.0, 12.0],
        spawn_xy=[0.0, -1.0],
        stair_trial=True,
        command_interpolation="linear",
        events=[],
        commands=[[0, 0, 0, 0.34], [3.5, 0, 0, 0.4], [5.5, 0, 0, 0.4], [6.5, 0.3, 0, 0.4]],
    )
    return dict(
        version="motion_stair_probe_v1",
        plant=dict(motion_vm1_contract={"path": "bound"}),
        actor={"sha256": "a" * 64},
        actor_packet_age_ms=20,
        stair_scene=scene(tmp_path),
        stair_curriculum=configuration(),
        cases=[case],
        output=str(tmp_path / "never_created"),
        wall_s=60,
        max_physics_steps=12000,
        max_output_bytes=16 * 2**20,
    )


def test_actual_scene_preserves_riser_and_collision_mask(tmp_path):
    cfg = scene(tmp_path)
    before = file_sha256(cfg["mjcf"]["path"])
    loaded = load_scene(cfg)
    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", contype="2", conaffinity="1")
    loaded.author(root, world, None)
    stair = world.find("geom[@name='motion_stair020']")
    assert stair.get("size") == "2.5 2.5 .1" and stair.get("pos") == "0 2.5 .1"
    assert stair.get("contype") == "2" and stair.get("conaffinity") == "1"
    assert file_sha256(cfg["mjcf"]["path"]) == before
    loaded.check_bounds(np.array([[0.0, -6.0], [0.0, 5.0]]))
    with pytest.raises(ValueError, match="Outside"):
        loaded.check_bounds(np.array([[0.0, 5.01]]))
    cfg["usd"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA"):
        load_scene(cfg)


def test_source_orientation_cannot_be_ignored_even_with_matching_sha(tmp_path):
    cfg = scene(tmp_path)
    xml = ET.parse(cfg["mjcf"]["path"])
    xml.find("worldbody/geom").set("axisangle", "1 0 0 20")
    xml.write(cfg["mjcf"]["path"])
    cfg["mjcf"]["sha256"] = file_sha256(cfg["mjcf"]["path"])
    with pytest.raises(ValueError, match="horizontal"):
        load_scene(cfg)


def test_ramp_raises_before_travel_and_rejects_contract_changes(tmp_path):
    cfg = protocol(tmp_path)
    validate(cfg)
    c = cfg["cases"][0]
    np.testing.assert_allclose(command_at(c, 2), [0, 0, 0.34 + 0.06 * 2 / 3.5])
    np.testing.assert_allclose(command_at(c, 6), [0.15, 0, 0.4])
    assert command_at(c, 3.5)[0] == 0
    changed = copy.deepcopy(cfg)
    changed["stair_curriculum"]["leg_halfwidth_rad"] = 1.0
    with pytest.raises(ValueError, match="curriculum"):
        validate(changed)


def test_speed2_uses_explicit_version_and_preserves_old_speed_limit(tmp_path):
    cfg = protocol(tmp_path)
    cfg["cases"][0]["commands"][-1][1] = 2.0
    with pytest.raises(ValueError, match="speed/height scope"):
        validate(cfg)
    cfg["version"] = "motion_stair_probe_v2"
    with pytest.raises(ValueError, match="versions differ"):
        validate(cfg)
    cfg["stair_curriculum"] = configuration(SPEED2_VERSION)
    validate(cfg)
    np.testing.assert_allclose(command_at(cfg["cases"][0], 6), [1.0, 0, 0.4])
    cfg["cases"][0]["commands"][-1][1] = 0.8
    with pytest.raises(ValueError, match="explicitly request 2"):
        validate(cfg)
    changed = copy.deepcopy(cfg)
    changed["cases"][0]["commands"][1][1] = 0.3
    with pytest.raises(ValueError, match="raising"):
        validate(changed)


def trace():
    n = 2000
    z = np.zeros(n)
    result = dict(
        time=(np.arange(n) + 1) * 0.001,
        command=np.tile([0.3, 0, 0.4], (n, 1)),
        roll=z.copy(),
        pitch=z.copy(),
        root_z=z + 0.6,
        vx=z + 0.3,
        yaw=z.copy(),
        wheel_rear_forward_m=np.ones((n, 2)) * 0.2,
        wheel_bottom_z_m=np.ones((n, 2)) * 0.2,
        whole_robot_rear_forward_m=z + 0.1,
        upper_support_N=np.ones((n, 2)) * 30,
        forbidden_contact_N=z.copy(),
        self_penetration_m=z.copy(),
        terrain_penetration_m=z.copy(),
        riser_contact_N=z.copy(),
        chassis_contact_N=z.copy(),
    )
    result["wheel_rear_forward_m"][:500] = -0.2
    result["wheel_bottom_z_m"][:500] = 0
    result["whole_robot_rear_forward_m"][:500] = -0.3
    result["upper_support_N"][:500] = 0
    result["riser_contact_N"][400:500] = 20
    return result


def test_complete_single_step_still_cannot_become_teacher_without_mechanical_audit():
    result = score(trace(), dict(duration_s=2), None, configuration())
    assert result["passed"] and result["full_single_step"]
    assert not result["teacher_eligible"] and not result["independent_certificate"]


@pytest.mark.parametrize("failure", [None, "slow", "body_projection", "height", "no_contact"])
def test_speed2_requires_actual_world_speed_and_height_before_contact(failure):
    t = trace()
    t["root_velocity_world_mps"] = np.tile([0, 2, 0], (len(t["time"]), 1))
    t["root_z"][:500] = 0.4
    t["command"][:500, 0] = 2.0
    if failure == "slow":
        t["root_velocity_world_mps"][:, 1] = 0.8
    elif failure == "body_projection":
        # A reported body vx of 2m/s must not qualify a slow horizontal approach.
        t["vx"][:500] = 2.0
        t["root_velocity_world_mps"][:, 1] = 0.8
    elif failure == "height":
        t["root_z"][:500] = 0.34
    elif failure == "no_contact":
        t["riser_contact_N"][:] = 0
    result = score(t, dict(duration_s=2), None, configuration(SPEED2_VERSION))
    assert result["passed"] is (failure is None)
    assert result["approach"]["qualified"] is (failure is None)
    if failure != "no_contact":
        assert result["approach"]["command_at_contact_mps"] == 2.0


@pytest.mark.parametrize(
    "failure",
    [
        "wheel",
        "whole_body",
        "one_wheel",
        "pose_rms",
        "self",
        "penetration",
        "chassis",
        "late_fall",
        "partial",
        "upper_birth",
        "no_contact",
    ],
)
def test_root_height_or_local_success_cannot_substitute_for_full_pass(failure):
    t = trace()
    termination = None
    if failure == "wheel":
        t["wheel_rear_forward_m"][:] = -0.01
    elif failure == "whole_body":
        t["whole_robot_rear_forward_m"][:] = -0.01
    elif failure == "one_wheel":
        t["upper_support_N"][:, 1] = 0
    elif failure == "pose_rms":
        t["roll"][:] = np.deg2rad(4)
    elif failure == "self":
        t["self_penetration_m"][500] = 0.003
    elif failure == "penetration":
        t["terrain_penetration_m"][500] = 0.006
    elif failure == "chassis":
        t["chassis_contact_N"][500] = 151
    elif failure == "late_fall":
        t["pitch"][-50:] = 0.2
    elif failure == "upper_birth":
        t["wheel_rear_forward_m"][:] = 0.2
        t["wheel_bottom_z_m"][:] = 0.2
    elif failure == "no_contact":
        t["riser_contact_N"][:] = 0
    else:
        termination = "wall_limit"
    assert not score(t, dict(duration_s=2), termination, configuration())["passed"]


@pytest.mark.parametrize("version", ["motion_stair_probe_v1", "motion_stair_probe_v2"])
def test_cli_dry_run_consumes_stair_configuration_without_player_or_output(
    tmp_path, capsys, version
):
    from native_stand.cli import main

    cfg = protocol(tmp_path)
    if version == "motion_stair_probe_v2":
        cfg["version"] = version
        cfg["stair_curriculum"] = configuration(SPEED2_VERSION)
        cfg["cases"][0]["commands"][-1][1] = 2.0
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(cfg))
    with (
        patch(
            "native_stand.simulation.motion_replication_probe.prepare",
            return_value=(SimpleNamespace(record=lambda: {}), None),
        ),
        patch("native_stand.simulation.control_core.build", side_effect=AssertionError),
        patch("native_stand.simulation.mujoco_playback.MotionPlayer", side_effect=AssertionError),
    ):
        assert main(["diagnose", "--config", str(path), "--dry-run", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["PPO_updates"] == 0 and not result["writes"] and not result["starts_engine"]
    assert result["stair_curriculum"]["single_actor"] and not result["training_ready"]
    assert not (tmp_path / "never_created").exists()


@pytest.mark.parametrize("kind", ["flat", "stair", "H1"])
def test_shared_vm1_factory_keeps_explicit_flat_stair_and_H1_geometry(tmp_path, monkeypatch, kind):
    """Construct actual MuJoCo models; never integrate or start a viewer."""
    from types import SimpleNamespace

    import mujoco

    from native_stand.artifacts.io import write_json

    from native_stand.simulation import motion_vm1_plant
    from native_stand.simulation.playback_terrain import Atlas
    from native_stand.tasks.motion.encoding import CHANNELS

    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="ground", type="plane", size="10 10 .1")
    actuators = ET.SubElement(root, "actuator")
    for i, name in enumerate(CHANNELS):
        body = ET.SubElement(world, "body", name="body_" + name, pos=f"{i} 0 1")
        ET.SubElement(body, "joint", name=name, type="hinge")
        ET.SubElement(body, "geom", type="sphere", size=".1", mass="1")
        ET.SubElement(actuators, "motor", joint=name)
    xml = tmp_path / "reference.xml"
    xml.write_text(ET.tostring(root, encoding="unicode"))
    digest = file_sha256(xml)
    monkeypatch.setattr(motion_vm1_plant, "XML_SHA", digest)
    contract = tmp_path / "reference.json"
    write_json(contract, dict(
        version=motion_vm1_plant.VERSION,
        solver_profile="closure_contact_tight_v1",
        members=[dict(role="mjcf", asset_name="reference.xml", path=str(xml), sha256=digest)],
    ))
    terrain = None
    if kind == "stair":
        terrain = load_scene(scene(tmp_path))
    elif kind == "H1":
        terrain = Atlas([np.zeros((151, 301), np.float32) for _ in range(4)], 0.02)
    mechanics = dict(joint_names=list(CHANNELS))
    for field in ("armature", "damping", "friction_loss_Nm"):
        mechanics[field] = dict.fromkeys(CHANNELS, 0.0)
    model, _refs, metadata = motion_vm1_plant.make_model(
        dict(path=str(contract), sha256=file_sha256(contract)),
        description=dict(joints=[dict(name=n, limited=False) for n in CHANNELS]),
        mechanics=mechanics,
        V4_contract=dict(sides={s: dict(body_changes=[]) for s in ("L", "R")}),
        motor_caps=[40, 40, 4.8, 40, 40, 4.8],
        terrain=terrain,
        scene=SimpleNamespace(friction=0.5),
    )
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)}
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    assert ground >= 0
    assert model.geom_type[ground] == (mujoco.mjtGeom.mjGEOM_HFIELD if kind == "H1" else mujoco.mjtGeom.mjGEOM_PLANE)
    assert ("motion_stair020" in names) == (kind == "stair")
    assert model.nhfield == (4 if kind == "H1" else 0)
    if kind == "stair":
        assert metadata["effective_version"] == "motion_vm1_stair020_overlay_v1"
    elif kind == "H1":
        assert metadata["terrain_extension"] == "vM1_robot_with_SHA_bound_H1_patches_v1"
    else:
        assert "effective_version" not in metadata and "terrain_extension" not in metadata
    np.testing.assert_allclose(model.actuator_ctrlrange[:, 1], [40, 40, 4.8, 40, 40, 4.8])
    assert file_sha256(xml) == digest
