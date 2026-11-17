"""Signed-turn gates through diagnostic validation, summary and model selection."""

import copy

import numpy as np
import pytest

from native_stand.simulation.motion_replication_probe import validate
from native_stand.tasks.motion.replication_metrics import summarize
from native_stand.tasks.motion.replication_selection import compare

FROZEN_TEST_SCOPE = "PORTABLE"


def fixture(vx=2, yaw=-1):
    contract = dict(
        version="motion_signed_bank_v1",
        min_command_vx_mps=0.5,
        min_command_yaw_rad_s=0.25,
        min_inward_roll_rad=0.017,
        min_inward_fraction=0.95,
        min_response_fraction=0.95,
        min_yaw_gain=0.5,
        max_yaw_gain=1.5,
        minimum_samples=1000,
    )
    case = dict(
        name="turn",
        scenario="turn",
        role="development",
        seed=31,
        duration_s=6,
        score_window_s=[4, 6],
        commands=[[0, vx, yaw, 0.34]],
        events=[],
        turn_fidelity=contract,
    )
    z = np.zeros(6000)
    trace = dict(
        time=np.arange(6000) * 0.001,
        vx=z + vx,
        vy=z,
        yaw=z + yaw,
        roll=z - 0.1 * np.sign(vx * yaw),
        pitch=z,
        height=z + 0.34,
        command=np.tile([vx, yaw, 0.34], (6000, 1)),
        q=np.zeros((6000, 6)),
        dq=np.zeros((6000, 6)),
        normal_force_N=np.ones((6000, 2)) * 30,
        position_xy=np.zeros((6000, 2)),
        raw=np.zeros((6000, 6)),
        motor=np.zeros((6000, 6)),
        requested=np.zeros((6000, 6)),
        adopted=np.zeros((6000, 6)),
    )
    gates = dict(
        support_force_N=2,
        longest_support_loss_s=0.15,
        height_MAE_m=0.035,
        dual_support_fraction=0.6,
        support_fraction_comparison="gt",
        attitude_rad=0.35,
        vx_MAE_floor_mps=0.3,
        vx_MAE_fraction=0.25,
        yaw_MAE_rad_s=0.5,
        absolute_stationary_speed_mps=0.15,
        response_tolerance_mps=0.15,
        quiet_dq_rad_s=0.25,
        quiet_hf_rad_s=0.25,
        quiet_speed_mps=0.30,
        quiet_roll_rad=0.05,
        quiet_pitch_rad=0.10,
    )
    return trace, case, gates


@pytest.mark.parametrize("vx,yaw", [(2, 1), (2, -1), (-2, 1), (-2, -1)])
def test_all_quadrants_signed_bank_is_part_of_teacher_eligibility(vx, yaw):
    trace, case, gates = fixture(vx, yaw)
    result = summarize(trace, case, None, gates)
    assert result["teacher_eligible"] and result["turn_fidelity"]["passed"]
    trace["roll"] *= -1
    result = summarize(trace, case, None, gates)
    assert result["turn_fidelity"]["outward_fraction"] == 1
    assert not result["teacher_eligible"]
    del case["turn_fidelity"]
    assert summarize(trace, case, None, gates)["teacher_eligible"]


@pytest.mark.parametrize("field,value", [("roll", 0), ("yaw", 0), ("yaw", 1), ("vx", -2)])
def test_zero_bank_or_wrong_actual_response_fails(field, value):
    trace, case, gates = fixture()
    trace[field][:] = value
    assert not summarize(trace, case, None, gates)["teacher_eligible"]


def test_optional_contract_is_validated_before_engine():
    _, case, _ = fixture()
    cfg = dict(
        version="motion_replication_probe_v2",
        plant=dict(motion_vm1_contract={"path": "x"}),
        cases=[case],
        wall_s=60,
        max_physics_steps=6000,
        max_output_bytes=8 * 2**20,
    )
    validate(cfg)
    case["turn_fidelity"]["min_inward_fraction"] = 1.1
    with pytest.raises(ValueError, match="fractions"):
        validate(cfg)


def test_comparison_fails_closed_for_missing_signed_metrics_and_mismatched_contract():
    trace, case, gates = fixture()
    result = {**summarize(trace, case, None, gates), "case": case, "initial_state": {"q": [0]}}
    relative = dict(
        vx_MAE_additive_mps=0.08,
        yaw_MAE_additive_rad_s=0.15,
        dq_hf_factor=1.25,
        dq_hf_additive_rad_s=0.005,
        dq_full_factor=1.25,
        dq_full_additive_rad_s=0.05,
    )

    def paired(student):
        return compare({"turn": student}, {"turn": result}, {"turn": "new"}, relative)

    assert paired(result)["all_passed"]
    student = copy.deepcopy(result)
    del student["turn_fidelity"]
    assert not paired(student)["all_passed"]
    student = copy.deepcopy(result)
    student["case"]["turn_fidelity"]["min_inward_fraction"] = 0.5
    assert not paired(student)["rows"][0]["checks"]["paired"]
