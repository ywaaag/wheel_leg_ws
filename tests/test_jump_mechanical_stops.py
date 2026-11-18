"""Exercise the new flight window through both production reward consumers."""

from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from test_jump_attempt_entry import control, library  # noqa: F401
from test_jump_physics_transition import transition_env
from test_jump_skill_course import jump_packet, scorer
from test_jump_unified import feedback, packet

from native_stand.tasks.jump.device_reward import DeviceReward
from native_stand.tasks.jump.outcome import ISAAC_CONTACT_CONFIG_ID
from native_stand.tasks.jump.unified_reward import UnifiedReward

FROZEN_TEST_SCOPE = "PORTABLE"


def compare(physical, scalar, device):
    host = scalar.step(physical)
    values = {
        f.name: torch.as_tensor(np.array([getattr(physical, f.name)])) for f in fields(physical)
    }
    result = device.run(values, torch.ones(1, dtype=torch.bool))
    for kind in ("terminated", "course_success", "active_jump_success"):
        assert result[kind].item() == host[kind]
    assert result["total"].item() == pytest.approx(host["total"], abs=1e-6)
    return host


def setup(objective):
    sample = scorer(objective)
    cfg = replace(
        sample.config, airborne_recovery=True, maximum_body_omega_rad_s=1.0, w_body_omega=1.0
    )
    reward = UnifiedReward.start(sample.spec, packet(dt_s=0), cfg)
    return reward, DeviceReward([reward], "cpu")


def test_takeoff_keeps_flight_samples_and_tolerates_correctable_rate_until_touchdown():
    scalar, device = setup(0)
    for tick in range(101):
        velocity = (1.25, 0, 0) if 20 <= tick <= 100 else (0.0, 0, 0)
        out = compare(replace(jump_packet(tick), omega_rad_s=velocity), scalar, device)
        assert out["terminated"] == (tick == 100)
        if tick >= 39:
            assert out["actual_takeoff"]
        if 20 <= tick < 100:
            assert out["terms"]["body_omega"] < 0 and out["terms"]["failure"] == 0
    assert out["course_success"] and scalar.has_landed


@pytest.mark.parametrize(
    "changes",
    [{"fault": True}, {"leg_length_m": (0.124, 0.23)}, {"spring_length_m": (0.1548, 0.18)}],
)
def test_hard_failure_still_ends_midflight(changes):
    scalar, device = setup(1)
    for tick in range(42):
        compare(jump_packet(tick), scalar, device)
    assert scalar.has_taken_off
    out = compare(replace(jump_packet(42), **changes), scalar, device)
    assert out["terminated"] and not out["course_success"] and out["terms"]["failure"] < 0


def test_actual_ground_speed_boundary_still_applies_before_takeoff():
    scalar, device = setup(1)
    out = compare(replace(jump_packet(0), omega_rad_s=(1.1, 0, 0)), scalar, device)
    assert out["terminated"] and out["terms"]["failure"] < 0


def test_mechanical_transition_drops_advanced_course_evidence_only_with_explicit_restart(tmp_path):
    env, state = transition_env(tmp_path)
    state["courses"][0]["level"] = 1
    with pytest.raises(ValueError, match="full-state Jump physics transition"):
        env.initialize_from_training_state(state)
    transition = env.job.assets["jump_physics_transition"]
    env.physical_contract["mechanical_stops"] = {"version": "jump_bilateral_knee_stops_v1"}
    transition["target_physical_contract"] = env.physical_contract
    transition["course_restart"] = "fresh_takeoff_to_touchdown"
    env.initialize_from_training_state(state)
    assert env.reset_calls == 1 and [c.level for c in env.courses] == [0, 0]
    for new, old in zip(env.courses, state["courses"], strict=True):
        assert new.rng.bit_generator.state == old["rng"]
        assert new.episodes == old["episodes"]
        assert not any(new.windows.values()) and not new.pending


def test_real_c_keeps_entry_estimation_but_uses_measured_contact_when_on_the_stops(library):  # noqa: F811
    c = control(library)
    c.config.config_id = ISAAC_CONTACT_CONFIG_ID
    for tick in range(0, 20, 5):
        i = feedback(tick)
        i.key_down = 1
        i.support_mask = 0x10F
        assert c.step([i]) == 0
    assert c.states[0].phase == 2 and c.states[0].epoch == 1
    for tick in range(20, 95, 5):
        i = feedback(tick)
        i.support_mask = 0x133  # real bilateral clearance, inverse Jacobian singular
        i.support_J[:] = [0.0] * 8
        i.accel[:] = [0.0, 12.0, 0.0]
        i.leg_length[:] = [0.128, 0.28]
        assert c.step([i]) == 0
        assert c.states[0].phase == (2 if tick < 30 else 3)
    for tick in range(95, 110, 5):
        i = feedback(tick)
        i.support_mask = 0x10F
        i.support_J[:] = [0.0] * 8
        assert c.step([i]) == 0
    assert c.states[0].phase == 4 and c.states[0].airborne
    i = feedback(110)
    i.support_mask = 0x10F
    i.leg_length[0] = 0.124
    assert c.step([i]) == 1
    assert c.states[0].phase == 8 and c.states[0].fault == 13


def test_no_measured_flags_cannot_activate_contact_controller(library):  # noqa: F811
    c = control(library)
    c.config.config_id = ISAAC_CONTACT_CONFIG_ID
    assert c.step([feedback(0)]) == 1
    assert c.states[0].phase == 8 and c.states[0].fault == 1
