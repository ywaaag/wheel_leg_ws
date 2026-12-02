"""Capability failures must reach the real summary and incumbent selection."""

import copy

import numpy as np
import pytest
import torch
from test_motion_signed_turn import fixture

from native_stand.tasks.motion.capability_matrix import validate
from native_stand.tasks.motion.replication_metrics import summarize
from native_stand.tasks.motion.teacher_domain import mask
from native_stand.tasks.motion.teacher_domain import validate as validate_domain

FROZEN_TEST_SCOPE = "PORTABLE"


def capability(mode="straight"):
    return dict(
        version="motion_capability_acceptance_v2",
        ability="M02" if mode == "straight" else "M03",
        mode=mode,
        limits=dict(
            roll_rms_rad=0.05236,
            roll_peak_rad=0.08727,
            roll_std_rad=0.02618,
            pitch_rms_rad=0.05236,
            pitch_peak_rad=0.08727,
            vx_mae_mps=0.2,
            vx_fraction=0.15,
            yaw_mae_rad_s=0.2,
            dq_hf_rad_s=0.15,
            height_mae_m=0.035,
        ),
    )


def flat_trace():
    trace, case, gates = fixture(vx=2, yaw=0)
    trace["roll"][:] = 0
    case.pop("turn_fidelity")
    case["capability"] = capability()
    case["capability"]["limits"].update(mirror_rms_rad=0.06, mirror_peak_rad=0.12)
    return trace, case, gates


@pytest.mark.parametrize("field,value", [("roll", 0.1), ("pitch", 0.1), ("vx", 1), ("yaw", 0.3)])
def test_flat_quality_reaches_summary_eligibility(field, value):
    trace, case, gates = flat_trace()
    assert summarize(trace, case, None, gates)["teacher_eligible"]
    trace[field][:] = value
    result = summarize(trace, case, None, gates)
    assert not result["teacher_eligible"] and not result["capability"]["passed"]


def test_low_frequency_roll_and_asymmetry_are_not_hidden_by_hf_or_mean():
    trace, case, gates = flat_trace()
    trace["roll"] = 0.08 * np.sin(np.arange(6000) * 0.001 * np.pi * 2)
    assert not summarize(trace, case, None, gates)["capability"]["checks"]["roll_std_rad"]
    trace["roll"][:] = 0
    trace["q"][:, 0] = 0.2
    assert not summarize(trace, case, None, gates)["capability"]["checks"]["mirror_rms_rad"]


def test_spin_peak_drift_not_cancelled_by_opposite_velocity_and_no_symmetry():
    trace, case, gates = flat_trace()
    case["capability"] = capability("spin")
    case["capability"]["limits"].update(
        speed_peak_mps=1, speed_rms_mps=1, wheel_differential_fraction=0.95
    )
    case["commands"] = [[0, 0, 1, 0.34]]
    trace["command"][:] = [0, 1, 0.34]
    trace["vx"][:] = 0
    trace["yaw"][:] = 1
    trace["dq"][:, [2, 5]] = [-3, 3]
    trace["q"][:, 0] = 0.4
    assert summarize(trace, case, None, gates)["capability"]["passed"]
    trace["vx"][:] = np.sin(np.arange(6000) * 0.001 * np.pi * 2) * 1.2
    assert not summarize(trace, case, None, gates)["capability"]["checks"]["speed_peak_mps"]
    trace["vx"][:] = 0
    trace["dq"][:, [2, 5]] = [3, -3]
    assert not summarize(trace, case, None, gates)["capability"]["checks"][
        "wheel_differential_fraction"
    ]


def test_bank_and_terrain_reject_accidental_straight_constraints():
    c = capability("spin")
    c["limits"]["mirror_rms_rad"] = 0.06
    with pytest.raises(ValueError, match="symmetry"):
        validate(c)
    c["mode"] = "turn"
    c["limits"].pop("mirror_rms_rad")
    with pytest.raises(ValueError, match="inward"):
        validate(c)


def test_router_selects_old_spin_by_current_command_not_instantaneous_motion():
    config = dict(
        version="motion_capability_teacher_domain_v2",
        role="retained_vm1",
        reference_height_m=0.34,
        command_tolerance=1e-5,
        retained_max_vx_mps=1,
        spin_max_vx_mps=0.05,
        spin_max_yaw_rad_s=2,
    )
    validate_domain(config)
    obs = torch.zeros(6, 31)
    obs[:, 24] = 0.68
    obs[:, 22:24] = torch.tensor([[0, 2], [0, -2], [0, 0], [2, 0], [2, 1], [0, 2]]) / 4
    obs[-1, 24] = 0.4
    obs[:, 12] = 2  # disturbance does not change the visible command route
    result = mask(obs, config)
    assert result.tolist() == [True, True, True, False, False, False]
    other = copy.deepcopy(config)
    other["role"] = "extended_u2200"
    assert torch.equal(mask(obs, other), ~result)


def test_closed_loop_reference_uses_identical_per_row_router_without_changing_previous():
    from types import SimpleNamespace

    from native_stand.learning.distillation.routing import ActionLabels, RoutedReference, Teacher

    domain = dict(
        version="motion_capability_teacher_domain_v2",
        role="retained_vm1",
        reference_height_m=0.34,
        command_tolerance=1e-5,
        retained_max_vx_mps=1,
        spin_max_vx_mps=0.05,
        spin_max_yaw_rad_s=2,
    )
    calls = []

    def mean(value, states):
        calls.append(states.clone())
        return torch.full((len(states), 6), value)

    old = Teacher(
        "old",
        SimpleNamespace(mean=lambda x: mean(0.2, x)),
        ActionLabels("affine", gains=(2,) * 6, center=(0,) * 6),
        1,
        {},
        observation_domain=domain,
    )
    new = Teacher(
        "new",
        SimpleNamespace(mean=lambda x: mean(-0.3, x)),
        ActionLabels("affine", gains=(2,) * 6, center=(0,) * 6),
        1,
        {},
        observation_domain={**domain, "role": "extended_u2200"},
    )
    actor = RoutedReference(
        [old, new], dict(kind="affine", gains=(4,) * 6, center=(0,) * 6), "tanh"
    )
    states = torch.zeros(2, 31)
    states[:, 24] = 0.68
    states[0, 23] = 0.25
    states[1, 22] = 0.5
    states[:, 16:22] = torch.arange(6) / 10
    before = states.clone()
    out = actor({"student_actor": states}, stochastic_output=False)
    torch.testing.assert_close(out[0], torch.full((6,), 0.1))
    torch.testing.assert_close(out[1], torch.full((6,), -0.15))
    assert len(calls) == 2 and torch.equal(states, before)


def test_terrain_patch_layout_has_real_planar_approaches_without_overlapping_rough_cells():
    import xml.etree.ElementTree as ET
    from types import SimpleNamespace

    from native_stand.simulation.playback_terrain import Atlas

    terrain = Atlas([np.zeros((151, 301), np.float32) for _ in range(4)], 0.02)
    xml = ET.Element("mujoco")
    world = ET.SubElement(xml, "worldbody")
    terrain.author(xml, world, SimpleNamespace(friction=0.5), flat_approaches=True)
    fields = xml.findall("./asset/hfield")
    assert len(fields) == 4 and all(
        x.get("nrow") == "301" and x.get("ncol") == "151" for x in fields
    )
    flat = [g for g in world.findall("geom") if g.get("name").startswith("ground_flat_")]
    assert len(flat) == 7 and all(g.get("type") == "box" for g in flat)
    assert len(world.findall("geom[@type='hfield']")) == 4


def test_v3_mirror_checks_hip_and_active_separately_and_keeps_v2_identity():
    trace, case, gates = flat_trace()
    trace["q"][:, 0] = 0.08
    legacy = summarize(trace, case, None, gates)["capability"]
    assert legacy["checks"]["mirror_rms_rad"]
    case["capability"]["version"] = "motion_capability_acceptance_v3"
    result = summarize(trace, case, None, gates)["capability"]
    assert not result["checks"]["mirror_rms_rad"]
    assert result["values"]["mirror_hip_rms_rad"] == pytest.approx(0.08)
    assert result["values"]["mirror_active_rms_rad"] == 0


def test_v3_spin_checks_world_speed_during_start_and_stop():
    trace, case, gates = flat_trace()
    case["capability"] = capability("spin")
    case["capability"]["version"] = "motion_capability_acceptance_v3"
    case["capability"]["limits"].update(speed_peak_mps=1.0)
    case["commands"] = [[0, 0, 1, 0.34]]
    trace["command"][:] = [0, 1, 0.34]
    trace["vx"][:] = 0
    trace["yaw"][:] = 1
    assert not summarize(trace, case, None, gates)["capability"]["checks"][
        "world_velocity_evidence"
    ]
    trace["vx_world"] = np.zeros(6000)
    trace["vy_world"] = np.zeros(6000)
    assert summarize(trace, case, None, gates)["capability"]["passed"]
    trace["vy_world"][5] = 1.01  # Outside the steady scoring window.
    assert not summarize(trace, case, None, gates)["capability"]["checks"]["speed_peak_mps"]


def test_v3_ramp_scores_low_speed_band_without_high_speed_dilution():
    trace, case, gates = flat_trace()
    case["capability"]["version"] = "motion_capability_acceptance_v3"
    case["capability"]["limits"].update(ramp_mae_mps=0.35, ramp_peak_error_mps=0.9)
    trace["command"][:, 0] = np.linspace(0, 3.6, 6000)
    trace["vx"] = trace["command"][:, 0].copy()
    trace["vx"][:800] += 0.3
    result = summarize(trace, case, None, gates)["capability"]
    assert result["checks"]["ramp_mae_mps"]
    assert not result["checks"]["ramp_speed_bands"]


def test_current_recipe_covers_core_matrix_and_routes_by_current_commands_only():
    from pathlib import Path

    from native_stand.experiments.config import load_job_config

    job = load_job_config(
        Path(__file__).parents[1] / "configs/jobs/motion050_full_capability_auto_v2.json"
    )
    recipe = job.supervision
    names = set(recipe.iteration["sampling"])
    assert len(names) == 111
    for sign in (-1, 1):
        for speed in (0.1, 0.25, 0.5, 1, 2, 3, 3.6):
            assert f"straight_{sign*speed:+g}" in names
        assert f"spin_{sign*2:+g}" in names
    old = next(t for t in recipe.teachers if t.name == "vM1")
    new = next(t for t in recipe.teachers if t.name == "u2200")
    obs = torch.zeros(7, 31)
    obs[:, 24] = 0.68
    obs[:, 22:24] = (
        torch.tensor([[0, 0], [0, 2], [0, -2], [0.1, 0], [-0.1, 0], [3.6, 0], [2, -1]]) / 4
    )
    result = mask(obs, old.observation_domain)
    assert result.tolist() == [True, True, True, False, False, False, False]
    assert torch.equal(mask(obs, new.observation_domain), ~result)


def test_replication_three_teacher_partition_preserves_spin_and_uses_signed_commands():
    common = dict(
        version="motion_replication_teacher_domain_v3",
        reference_height_m=0.34,
        command_tolerance=1e-5,
        core_forward_mps=0.5,
        core_reverse_mps=1.0,
        spin_max_yaw_rad_s=2.0,
        quiet_c0_enabled=True,
        quiet_gyro_rad_s=0.25,
        quiet_leg_dq_rad_s=0.25,
        quiet_wheel_dq_rad_s=5.0,
        quiet_tilt_rad=0.04,
    )
    obs = torch.zeros(9, 31)
    obs[:, 4] = -1
    obs[:, 24] = 0.68
    obs[:, 22:24] = (
        torch.tensor([[0, 0], [0, 0], [0, 2], [0, -2], [0.5, 0], [-1, 0], [1, 0], [1, 1], [0, 0]])
        / 4
    )
    obs[1, 0] = 0.4  # disturbed standing selects vM1, not quiet C0
    obs[-1, 24] = 0.4  # another height selects u2200
    result = []
    for role in ("quiet_c0", "core_vm1", "new_u2200"):
        config = dict(common, role=role)
        validate_domain(config)
        result.append(mask(obs, config))
    masks = torch.stack(result)
    assert masks.sum(0).tolist() == [1] * 9
    assert masks.int().argmax(0).tolist() == [0, 1, 1, 1, 1, 1, 2, 2, 2]
    disturbed = obs.clone()
    disturbed[:, 12] = 10  # wheel speed cannot choose the high-speed command Teacher
    assert torch.equal(mask(disturbed, dict(common, role="new_u2200")), result[2])


def test_brake_teacher_uses_signed_mean_of_actual_wheel_dq_only():
    config = dict(
        version="motion_command_regions_v1",
        regions=[dict(vx=[-0.02, 0.02], yaw=[-0.02, 0.02], wheel_dq_mean=[-70, -6])],
    )
    validate_domain(config)
    obs = torch.zeros(6, 31)
    obs[:, [12, 15]] = (
        torch.tensor(
            [[-38.0, -42.0], [38.0, 42.0], [-40.0, 40.0], [-6.0, -6.0], [-40.0, -40.0], [0.0, 0.0]]
        )
        / 20
    )
    obs[4, 22] = 3 / 4  # cruise command, not a brake request
    obs[5, 20:22] = -0.4  # previous target alone is not measured speed
    assert mask(obs, config).tolist() == [True, False, False, True, False, False]
