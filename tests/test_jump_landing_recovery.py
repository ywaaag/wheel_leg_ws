"""Regression for confirmed launch credit and the landing lesson on normal PPO."""

import copy
from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from test_jump_push_effort import drive, effort_job
from test_jump_skill_consumer import scripted_env
from test_jump_skill_course import episode, jump_packet, scorer
from test_jump_skill_policy import equal, sample, update
from test_jump_unified import packet

from native_stand.learning.policies.factory import build_policy
from native_stand.tasks.jump import skill_course
from native_stand.tasks.jump.adaptive_course import AdaptiveCourse, CourseConfig
from native_stand.tasks.jump.device_reward import DeviceReward
from native_stand.tasks.jump.outcome import ISAAC_CONTACT_PROFILE, controller_record
from native_stand.tasks.jump.unified_reward import UnifiedReward

FROZEN_TEST_SCOPE = "PORTABLE"


def job(new=True):
    base = effort_job()
    prior = base.assets["jump_course"]
    return replace(
        base,
        reward=replace(
            base.reward,
            version=skill_course.LANDING_RECOVERY_REWARD
            if new
            else skill_course.MECHANICAL_STOPS_REWARD,
        ),
        assets=dict(
            base.assets,
            jump_course=dict(prior, config=dict(prior["config"], takeoff_landing_every=2))
            if new
            else prior,
            jump_push_effort=skill_course.CONFIRMED_LAUNCH if new else skill_course.PUSH_EFFORT,
            jump_contact_feedback=ISAAC_CONTACT_PROFILE,
            jump_mechanical_stops={"version": "fixture"},
            jump_compute="cuda_firmware_warp_inverse_v1",
        ),
    )


def reward(objective=1):
    r = scorer(objective)
    return UnifiedReward.start(r.spec, r.previous, skill_course.reward_config(job()))


def packed(packets):
    return {
        f.name: torch.as_tensor(np.asarray([getattr(p, f.name) for p in packets]))
        for f in fields(packets[0])
    }


def air(vz, height=0.40):
    return packet(
        phase=3,
        contact=(False, False),
        tire_clearance_m=(0.015, 0.02),
        COM_height_m=height,
        COM_velocity_m_s=(0, 0, vz),
    )


def test_three_strokes_only_the_last_confirmed_launch_can_pay_and_gets_its_own_motor_credit():
    r = reward()
    for _ in range(2):
        for _ in range(3):
            for p in (drive(vz=0.9), air(0.4), drive(vz=-0.25)):
                out = r.step(p)["terms"]
                assert out["push_progress"] == out.get("push_effort_progress", 0) == 0
        assert not r.has_taken_off
    r.step(drive(torque=20, vz=0.60))
    for i in range(20):
        out = r.step(air(0.5))
        assert out["actual_takeoff"] == (i == 19)
    target_vz = (2 * 9.81 * 0.02) ** 0.5
    assert out["terms"]["push_progress"] == pytest.approx(3 * 0.5 / target_vz)
    assert out["terms"]["push_effort_progress"] == pytest.approx(1.5 * 0.5 / target_vz)
    assert r.step(air(0.6))["terms"].get("push_effort_progress", 0) == 0


def test_apex_before_contact_dwell_is_recovered_only_if_the_takeoff_is_real():
    r = reward()
    r.step(drive(vz=0.18))
    for i in range(20):
        p = air(0.17 - i * 0.012, height=0.4 + min(i, 7) * 0.00015)
        out = r.step(p)
    assert out["actual_takeoff"] and r.apex_paid and r.rise_m == pytest.approx(0.00105)
    assert out["terms"]["apex"] > 0
    assert reward().step(air(-0.3))["terms"]["apex"] == 0


def test_soft_landing_has_bounded_progress_but_a_rebound_and_contact_chatter_do_not_pass():
    r = reward()
    for i in range(100):
        r.step(jump_packet(i))
    assert r.apex_paid
    normal = (98.1, 98.1)
    rebound = packet(
        phase=4, contact=(True, True), wheel_normal_force_N=normal, COM_velocity_m_s=(0, 0, 0.30)
    )
    out = r.step(rebound)
    assert out["terms"]["cushion_progress"] == 0
    single = replace(
        rebound,
        contact=(True, False),
        wheel_normal_force_N=(98.1, 0),
        COM_velocity_m_s=(0, 0, -0.02),
    )
    credit = r.step(single)["terms"]
    assert credit["cushion_progress"] > 0 and credit["settle_progress"] == 0
    good = replace(single, contact=(True, True), wheel_normal_force_N=normal)
    for _ in range(120):
        out = r.step(good)
        assert not out["course_success"]
    assert r.step(single)["terms"]["settle_progress"] == 0 and r.stable_s == 0
    for i in range(200):
        out = r.step(good)
        assert out["course_success"] == (i == 199)
    assert out["terms"]["landing_stable"] == 10 and out["terms"]["own_completion"] == 0


def test_v5_actual_device_reward_consumer_matches_scalar_including_first_fault_and_reset():
    rows = [reward(level) for level in (0, 1, 2, 1)]
    batched = DeviceReward(copy.deepcopy(rows), "cpu")
    live = [True] * len(rows)
    for tick in range(415):
        ps = [jump_packet(tick, fault=(i == 3 and tick == 150)) for i in range(len(rows))]
        if tick < 20:
            ps = [drive(vz=0.8 if tick < 8 else -0.1 if tick < 12 else 0.42) for _ in rows]
        got = batched.run(packed(ps), torch.tensor(live))
        for i, row in enumerate(rows):
            if not live[i]:
                assert got["total"][i] == 0
                continue
            expected = row.step(ps[i])
            assert got["total"][i].item() == pytest.approx(expected["total"], abs=1e-10)
            assert got["terminated"][i].item() == expected["terminated"]
            assert got["course_success"][i].item() == expected["course_success"]
            live[i] = not expected["terminated"]
    batched.export([0, 1, 2, 3], rows)
    for row in rows:
        equal(row.state_dict(), UnifiedReward.restore(row.state_dict()).state_dict())
    rows[0] = reward(1)
    before = batched.state["elapsed_s"][1:].clone()
    batched.reset([0], rows)
    assert torch.equal(before, batched.state["elapsed_s"][1:])
    assert batched.state["elapsed_s"][0].item() == batched.best["push"][0].item() == 0


def test_takeoff_fallback_keeps_every_other_real_episode_for_landing_without_false_promotion():
    course = AdaptiveCourse(
        seed=3,
        plant_id="measured",
        DR_id="nominal",
        config=CourseConfig(
            window_episodes=2, require_landing_rehearsal=False, takeoff_landing_every=2
        ),
        levels=[skill_course.SkillLevel(str(k), 1, 0.02, 0.005, 0.18, k) for k in range(3)],
    )
    for i in range(8):
        course = AdaptiveCourse.restore(course.state_dict())
        r = course.next_episode()
        practice = bool(i % 2)
        assert r["kind"] == "ground_active_jump" and r["objective"] == int(practice)
        assert bool(r.get("landing_practice")) == practice
        course.record(r, jump_control_s=1, success=not practice, fault=practice)
        if i < 6:
            assert course.level == 0
        # The eighth lesson starts as regular landing if seventh promoted.
        if course.level == 1:
            break
    assert course.level == 1 and course.episodes == 7
    for _ in range(4):
        r = course.next_episode()
        assert r["objective"] == 1 and not r.get("landing_practice")
        course.record(r, jump_control_s=1, success=False, fault=True)
    assert course.level == 0 and course.next_episode()["landing_practice"]


def test_landing_stage_practices_complete_jump_without_moving_its_own_gate():
    template = reward(skill_course.LANDING)
    course = AdaptiveCourse(
        seed=3,
        plant_id="measured",
        DR_id="nominal",
        config=CourseConfig(
            window_episodes=4, require_landing_rehearsal=False, landing_complete_every=4
        ),
        levels=[skill_course.SkillLevel(str(k), 1, 0.02, 0.005, 0.18, k) for k in range(3)],
    )
    course.level = 1
    for i in range(8):
        course = AdaptiveCourse.restore(course.state_dict())
        r = course.next_episode()
        is_practice = i % 4 == 3
        assert r["kind"] == "ground_active_jump" and r["drop_m"] == 0.0 and r["level"] == 1
        assert r.get("complete_practice", False) == is_practice
        assert r["objective"] == (skill_course.COMPLETE if is_practice else skill_course.LANDING)
        assert r["target_rise_m"] == 0.02
        course.record(r, jump_control_s=1.0, success=not is_practice, fault=is_practice)

    assert course.level == 1 and course.generation == 0
    assert course.windows["ground_active_jump"] == [
        {"success_fraction": 1.0, "fault_fraction": 0.0, "episodes": 4}
    ]
    assert len(course.buffers["ground_active_jump"]) == 2  # Six normal lessons, two practices.
    assert course.episodes == course.control_s["ground_active_jump"] == 8

    # Exercise the real existing success and terminal contract, not a new score.
    regular = episode(template)
    complete = episode(reward(skill_course.COMPLETE))
    assert len(complete) > len(regular)
    assert regular[-1]["landing_stable"] and not regular[-1]["active_jump_success"]
    assert complete[-1]["active_jump_success"] and complete[-1]["terms"]["own_completion"] == 42
    failed = episode(reward(skill_course.COMPLETE), fault_tick=len(regular) + 1)
    assert len(failed) == len(regular) + 2 and not failed[-1]["active_jump_success"]


@pytest.mark.parametrize("c_fault", [0, 9])
def test_midstep_physical_fall_is_learnable_but_controller_failure_is_not(c_fault):
    env = scripted_env(fault=True)
    env.stationary_motion = True
    env.reward_config = reward().config
    for r in env.rewards:
        r.config = env.reward_config
    env.execution.c.states[0].fault = c_fault
    original_host = env.host
    env.host = lambda: dict(original_host(), restricted=np.array([True, False]))
    env.device_reward = DeviceReward(env.rewards, "cpu")
    result = env.step(torch.zeros(2, 6))
    assert result["extras"]["episode_physics_steps"] == [1, 10]
    assert result["extras"]["transition_valid"].tolist() == [not c_fault, True]
    assert env.completed[0]["failure_kind"] == ("C_fault" if c_fault else "nonwheel_contact")


@pytest.mark.parametrize("practice", [False, True])
def test_learning_migration_preserves_checkpoint_members_and_rejects_unrelated_changes(practice):
    prev, target, obs = job(practice), job(), sample()
    course_restart = skill_course.LANDING_RESTART
    if practice:
        old_course = target.assets["jump_course"]
        target = replace(
            target,
            assets=dict(
                target.assets,
                jump_statistics="cohort_sufficient_statistics_v1",
                jump_course=dict(
                    old_course, config=dict(old_course["config"], landing_complete_every=4)
                ),
            ),
        )
        course_restart = skill_course.COMPLETE_PRACTICE_RESTART
    h = build_policy(prev, obs)
    update(h, obs)
    physical = {"solver": {"position_iterations": 64}}
    execution = dict(
        identity="source",
        physical_contract=physical,
        training_semantics={"reward": prev.reward.version, "controller": controller_record(prev)},
    )
    saved = h["capture"]({"updates": 35}, execution_state=execution)
    new = build_policy(target, obs)
    declared = new["capture"]({"updates": 0})["jump_learning_semantics"]
    transition = dict(
        force_new_cohort=True,
        course_restart=course_restart,
        source_checkpoint_sha256="a" * 64,
        source_execution_identity="source",
        source_training_semantics=execution["training_semantics"],
        source_physical_contract=physical,
        target_physical_contract=physical,
        target_training_semantics=dict(
            reward=target.reward.version, controller=declared["controller"]
        ),
        source_learning_semantics=saved["jump_learning_semantics"],
        target_learning_semantics=declared,
    )
    target = replace(
        target,
        initialization=replace(target.initialization, mode="full", sha256="a" * 64),
        assets=dict(target.assets, jump_physics_transition=transition),
    )
    new = build_policy(target, obs)
    new["restore"](saved)
    restored = new["capture"]({"updates": 35}, execution_state=execution)
    for k in ("actor", "critic", "optimizer", "std", "training_rng"):
        equal(saved[k], restored[k])
    for key, value in (
        ("source_checkpoint_sha256", "0" * 64),
        ("target_physical_contract", {}),
        ("course_restart", "preserve_stage_new_solver"),
        ("force_new_cohort", False),
    ):
        bad = replace(
            target,
            assets=dict(target.assets, jump_physics_transition=dict(transition, **{key: value})),
        )
        with pytest.raises(ValueError, match="semantics differ"):
            build_policy(bad, obs)["restore"](saved)
    if practice:
        course = copy.deepcopy(target.assets["jump_course"])
        course["config"]["window_episodes"] = 17
        bad = replace(
            target,
            assets=dict(
                target.assets,
                jump_course=course,
                jump_physics_transition=dict(
                    transition, target_learning_semantics=dict(declared, course=course)
                ),
            ),
        )
        with pytest.raises(ValueError, match="semantics differ"):
            build_policy(bad, obs)["restore"](saved)
