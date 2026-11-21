"""Selected Jump launch shape contract through C, task reward, and PPO consumers."""

import ctypes as C
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_jump_landing_recovery import job as landing_job
from test_jump_landing_recovery import packed
from test_jump_skill_course import jump_packet
from test_jump_skill_policy import sample, update
from test_jump_unified import feedback, packet

from native_stand.artifacts.io import file_sha256, read_json
from native_stand.learning.policies.factory import build_policy
from native_stand.simulation.jump_backend import validate_execution_sources
from native_stand.simulation.jump_build import build
from native_stand.simulation.jump_isaac_scene import cylinder_bottom
from native_stand.simulation.jump_shared_c import Frame
from native_stand.simulation.jump_unified import UnifiedJump, job_controller_config
from native_stand.tasks.jump import skill_course
from native_stand.tasks.jump.device_reward import DeviceReward
from native_stand.tasks.jump.outcome import controller_record
from native_stand.tasks.jump.spec import build_task
from native_stand.tasks.jump.unified_reward import LaunchShapePacket, UnifiedReward

FROZEN_TEST_SCOPE = "PORTABLE"
ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = ROOT / "configs/jobs/jump_launch_shape_isaac_overrides.json"


def shape_job():
    old = landing_job()
    fields = read_json(OVERRIDES)
    new_refs = {
        k: dict(v, path=str((OVERRIDES.parent / v["path"]).resolve()))
        for k, v in fields["assets"]["jump_bindings"].items()
    }
    refs = dict(old.assets["jump_bindings"], **new_refs)
    return replace(
        old,
        model=replace(old.model, **fields["model"]),
        observation=replace(old.observation, **fields["observation"]),
        reward=replace(old.reward, version=fields["reward"]["version"]),
        assets=dict(
            old.assets,
            jump_bindings=refs,
            jump_critic_schema=read_json(refs["critic_schema"]["path"]),
            jump_launch_shape=fields["assets"]["jump_launch_shape"],
        ),
    )


def test_launch_shape_keeps_the_existing_control_contract_and_new_critic():
    job = shape_job()
    task = build_task(job)
    original = landing_job()
    assert job.control == original.control
    assert task.contract == build_task(original).contract
    assert controller_record(job) == controller_record(original)
    validate_execution_sources(job)
    for ref in job.assets["jump_bindings"].values():
        if Path(ref["path"]).is_relative_to(ROOT / "configs/contracts"):
            assert file_sha256(ref["path"]) == ref["sha256"]
    with pytest.raises(ValueError, match="motor caps"):
        build_task(
            replace(
                job,
                control=replace(job.control, effort_limits_nm=(300, 300, 4.8, 300, 300, 4.8)),
            )
        )
    with pytest.raises(ValueError, match="causal Critic"):
        build_task(replace(job, model=original.model))


def test_real_c_push_retains_the_physical_motor_caps(tmp_path):
    job = shape_job()
    binding = build(tmp_path / "control.so")
    cfg = job_controller_config(job)
    control = UnifiedJump(binding["path"], 1, config=cfg, library_sha=binding["sha256"])
    q = feedback()
    q.q[:] = (0.383, 0.384, -0.383, 0.384)
    s = control.states[0]
    s.owner, s.phase, s.adopted_valid = 2, 2, 1
    s.adopted[:] = (-1.5, -1.5, 80, 1.5, -1.5, -80)
    q.leg_length[:] = (0.225, 0.23)
    q.support_mask = 0x10F
    result = Frame()
    assert control.lib.RLJumpPd(C.byref(s), C.byref(q), C.byref(result)) == 0
    np.testing.assert_allclose(
        result.final_model_nm, [-40, -40, 4.8, 40, -40, -4.8], atol=1e-6, rtol=0
    )


def frame(*, guide=0.17, guide_contact=False, **changes):
    return LaunchShapePacket(
        **asdict(packet(**changes)), guide_clearance_m=guide, guide_contact=guide_contact
    )


def scorer(objective=1):
    return UnifiedReward.start(
        skill_course.SkillTaskSpec(
            "ground_active_jump", 6, 20, target_rise_m=0.02, target_clearance_m=0.005,
            objective=objective,
        ),
        frame(dt_s=0.0),
        skill_course.reward_config(shape_job()),
    )


def launch(*, work=40.0, dq=1.0, support=(True, True), compress=True):
    if compress:
        yield frame(phase=2, leg_length_m=(0.25, 0.25), COM_velocity_m_s=(0, 0, -0.5))
    yield frame(
        phase=2,
        leg_length_m=(0.252, 0.252) if compress else (0.30, 0.30),
        COM_velocity_m_s=(0, 0, 0.8),
        contact=support,
        actual_motor_Nm=(work, work, 0, work, work, 0),
        actual_dq_rad_s=(1.0, 1.0, 0, dq, dq, 0),
    )
    for t in range(20):
        yield frame(
            phase=3,
            COM_height_m=0.4 + t * 0.0008,
            COM_velocity_m_s=(0, 0, 0.8),
            contact=(False, False),
            tire_clearance_m=(0.02, 0.023),
        )


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, 8.0),
        ({"work": 20}, 4.0),
        ({"compress": False}, 0.0),
        ({"dq": 0}, 0.0),
        ({"dq": -1}, 0.0),
        ({"support": (True, False)}, 0.0),
    ],
)
def test_supported_bilateral_work_is_paid_once_after_true_takeoff(kwargs, expected):
    r = scorer()
    out = [r.step(p) for p in launch(**kwargs)]
    assert all(not row["actual_takeoff"] for row in out[:-1])
    assert out[-1]["actual_takeoff"]
    assert sum(row["terms"].get("push_effort_progress", 0) for row in out) == expected
    assert sum(row["terms"]["crouch_progress"] for row in out) == 0


def test_ascent_progress_needs_real_guide_geometry_and_leaves_landing_window():
    r = scorer()
    assert r.step(frame(phase=2, leg_length_m=(0.35, 0.35)))["terms"]["premature_extension"] < 0
    for p in launch():
        r.step(p)
    tuck = frame(
        phase=3,
        guide=0.11,
        COM_height_m=0.44,
        COM_velocity_m_s=(0, 0, 0.3),
        contact=(False, False),
        tire_clearance_m=(0.107, 0.108),
        leg_length_m=(0.18, 0.18),
        leg_swing_rad=(-0.9, -0.9),
    )
    assert r.step(replace(tuck, tilt_rad=(0.4, 0)))["terms"]["tuck_progress"] == 0
    remaining = 4.0 * (1.0 - r.best["tuck"])
    assert r.step(tuck)["terms"]["tuck_progress"] == pytest.approx(remaining)
    assert r.step(tuck)["terms"]["tuck_progress"] == 0
    assert (
        r.step(replace(tuck, COM_velocity_m_s=(0, 0, -0.4)))["terms"].get("tuck_progress", 0) == 0
    )
    assert r.step(tuck)["terms"].get("tuck_progress", 0) == 0
    assert r.best["best_guide_gap_m"] == pytest.approx(0.003)
    assert r.step(frame(phase=9, leg_length_m=(0.28, 0.30)))["terms"]["symmetry"] < 0
    assert r.best["length_asymmetry_peak_m"] == pytest.approx(0.02)


def test_guide_support_cannot_be_mistaken_for_real_takeoff():
    rows = [scorer(), scorer()]
    device = DeviceReward([scorer(), scorer()], "cpu")
    last = None
    for p in launch():
        still_supported = replace(p, guide_contact=True) if p.phase == 3 else p
        last = device.step(packed([p, still_supported]), torch.ones(2, dtype=torch.bool))
        for i, item in enumerate((p, still_supported)):
            assert last["total"][i].item() == pytest.approx(rows[i].step(item)["total"], abs=1e-12)
    assert rows[0].has_taken_off and not rows[1].has_taken_off
    assert device.state["has_taken_off"].tolist() == [1.0, 0.0]


def test_complete_jump_requires_symmetry_even_in_preparation():
    rows = [scorer(2), scorer(2)]
    device = DeviceReward([scorer(2), scorer(2)], "cpu")
    symmetric = frame(phase=9)
    asymmetric = replace(symmetric, leg_length_m=(0.26, 0.30))
    setup = [symmetric, asymmetric]
    out = device.step(packed(setup), torch.ones(2, dtype=torch.bool))
    for i, p in enumerate(setup):
        assert out["total"][i].item() == pytest.approx(rows[i].step(p)["total"], abs=1e-12)
    for tick in range(400):
        p = LaunchShapePacket(
            **asdict(jump_packet(tick)), guide_clearance_m=0.17, guide_contact=False
        )
        out = device.step(packed([p, p]), torch.ones(2, dtype=torch.bool))
        for i, row in enumerate(rows):
            ref = row.step(p)
            assert out["total"][i].item() == pytest.approx(ref["total"], abs=1e-12)
    assert out["active_jump_success"].tolist() == [True, False]


def test_scalar_device_match_and_partial_reset_clears_only_its_launch_and_tuck_history():
    rows = [scorer(2), scorer()]
    device = DeviceReward([UnifiedReward.restore(r.state_dict()) for r in rows], "cpu")
    for p in launch():
        bad = replace(p, leg_swing_rad=(0.24, -0.24))
        values = device.step(packed([p, bad]), torch.ones(2, dtype=torch.bool))
        for i, row in enumerate((p, bad)):
            assert values["total"][i].item() == pytest.approx(rows[i].step(row)["total"], abs=1e-12)
    device.export([0, 1], rows)
    assert rows[0].has_taken_off and rows[0].best["push"] == 1.0
    assert rows[1].best["swing_asymmetry_peak_rad"] == pytest.approx(0.48)
    rows[0] = scorer(2)
    device.reset([0], rows)
    assert device.best["compressed"].tolist() == [0.0, 1.0]
    assert device.state["has_taken_off"].tolist() == [0.0, 1.0]
    assert device.critic_values()["dense.previous.guide_clearance_m"].tolist() == [0.17, 0.17]


def test_finite_cylinder_width_is_included_when_guide_tilts():
    az = torch.tensor([0.0, 0.6, 1.0], dtype=torch.float64)
    actual = cylinder_bottom(0.25, az, 0.06, 0.0165)
    torch.testing.assert_close(
        actual, torch.tensor([0.19, 0.25 - 0.0099 - 0.048, 0.2335], dtype=torch.float64)
    )


def test_new_critic_can_save_and_resume_while_old_critic_cannot_supply_full_state():
    job = shape_job()
    old = build_policy(landing_job(), sample())
    obs = sample()
    obs["student_critic"] = torch.zeros(2, job.model.critic_input)
    new = build_policy(job, obs)
    with pytest.raises(ValueError, match="Critic|semantics|contract"):
        new["restore"](old["capture"]({"updates": 1}))
    update(new, obs)
    saved = new["capture"]({"updates": 1})
    restored = build_policy(job, obs)
    restored["restore"](saved)
    assert restored["ppo"].optimizer.actor.state and restored["ppo"].optimizer.critic.state
