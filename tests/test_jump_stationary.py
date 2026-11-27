"""Stationary Jump limits through C, reward, PPO and full-state boundaries."""

import copy
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_jump_attempt_entry import control, library  # noqa: F401
from test_jump_skill_consumer import scripted_env
from test_jump_skill_course import jump_packet, scorer
from test_jump_skill_policy import equal, sample, small_job, update
from test_jump_terminal_device import device_boundary
from test_jump_unified import feedback, packet

from native_stand.learning.policies.factory import build_policy
from native_stand.learning.ppo.performance import Measurement
from native_stand.simulation.engine import GenericPPOAdapter
from native_stand.tasks.jump import skill_course
from native_stand.tasks.jump.dense_reward import RewardConfig, motion_limit_violation
from native_stand.tasks.jump.device_reward import MEMORY, DeviceReward
from native_stand.tasks.jump.outcome import (
    STATIONARY_CONFIG_ID,
    STATIONARY_PROFILE,
    controller_record,
)
from native_stand.tasks.jump.unified_reward import UnifiedReward

FROZEN_TEST_SCOPE = "PORTABLE"


def stationary_job():
    job = small_job()
    return replace(
        job,
        reward=replace(job.reward, version=skill_course.STATIONARY_REWARD),
        assets=dict(
            job.assets,
            jump_entry_profile=STATIONARY_PROFILE,
            jump_stationary_motion=skill_course.STATIONARY,
        ),
    )


def config():
    return skill_course.reward_config(stationary_job())


@pytest.mark.parametrize(
    "velocity,omega,expected",
    [
        ((0.6, 0.8, 4), (0, 0, 1), None),
        ((1, 0.001, 0), (0, 0, 0), "horizontal_speed_limit"),
        ((0, 0, 4), (0.6, 0.8, 0), None),
        ((0, 0, 0), (0.8, 0.8, 0), "body_angular_speed_limit"),
    ],
)
def test_explicit_units_norms_inclusive_boundary_and_vertical_speed(velocity, omega, expected):
    p = packet(COM_velocity_m_s=velocity, omega_rad_s=omega)
    assert motion_limit_violation(p, config()) == expected
    assert motion_limit_violation(p, RewardConfig()) is None
    with pytest.raises(ValueError, match="positive wheel"):
        replace(config(), wheel_speed_reference_rad_s=0)


@pytest.mark.parametrize("tick", [39, 60, 299, 399])
@pytest.mark.parametrize("violation", ["horizontal", "angular"])
def test_motion_failure_wins_over_each_positive_skill_event(tick, violation):
    reward = scorer()
    reward.config = config()
    for t in range(tick):
        reward.step(jump_packet(t))
    p = replace(
        jump_packet(tick),
        **(
            {"COM_velocity_m_s": (1.001, 0, 0.4)}
            if violation == "horizontal"
            else {"omega_rad_s": (0, 1.001, 0)}
        ),
    )
    out = reward.step(p)
    assert out["terminated"] and reward.failure_paid and not out["course_success"]
    assert out["terms"]["failure"] == -40
    for name in ("takeoff", "air_rise_progress", "apex", "landing_stable", "own_completion"):
        assert out["terms"][name] == 0
    equal(reward.state_dict(), UnifiedReward.restore(reward.state_dict()).state_dict())


def test_scalar_device_agree_across_phases_masks_export_and_partial_reset():
    rows = [scorer() for _ in range(4)]
    for row in rows:
        row.config = config()
    dev = DeviceReward(copy.deepcopy(rows), "cpu")
    for phase in (9, 2, 3, 4, 5):
        packets = [
            packet(
                phase=phase,
                COM_velocity_m_s=(0.6, 0.8, 2),
                omega_rad_s=(0, 0, 1),
                actual_dq_rad_s=(0, 0, 16.6, 0, 0, -16.6),
            ),
            packet(phase=phase, COM_velocity_m_s=(0, 1.01, 0)),
            packet(phase=phase, omega_rad_s=(0.8, 0.8, 0)),
            packet(phase=phase, COM_velocity_m_s=(9, 0, 0)),
        ]
        packed = {
            f.name: torch.as_tensor(np.array([getattr(p, f.name) for p in packets]))
            for f in fields(packets[0])
        }
        enabled = torch.tensor([True, True, True, False])
        out = dev.step(packed, enabled)
        for i in range(3):
            ref = rows[i].step(packets[i])
            assert float(out["total"][i]) == pytest.approx(ref["total"], abs=2e-12)
            assert bool(out["terminated"][i]) == ref["terminated"]
        assert out["total"][3] == 0 and not out["terminated"][3]
    dev.export([0, 1, 2], rows)
    for i in range(3):
        for key in MEMORY:
            assert float(dev.state[key][i]) == pytest.approx(float(getattr(rows[i], key)))
    prior = {k: v[0].clone() for k, v in dev.state.items()}
    rows[1] = scorer()
    rows[1].config = config()
    dev.reset([1], rows)
    for key in MEMORY:
        assert torch.equal(prior[key], dev.state[key][0])


@pytest.mark.parametrize(
    "wheels,omega,allowed",
    [(16.666666, (0.6, 0.8, 0), True), (74, (0, 0, 0), True), (0, (0.8, 0.8, 0), False)],
)
def test_real_C_stationary_entry_uses_body_gyro_L2_without_false_wheel_speed_proxy(
    library, wheels, omega, allowed  # noqa: F811
):
    c = control(library)
    c.config.config_id = STATIONARY_CONFIG_ID
    for tick in range(0, 35, 5):
        p = feedback(tick)
        p.key_down = 1
        p.dq[2], p.dq[5] = wheels, -wheels
        p.gyro[:] = omega
        assert c.step([p]) >= 0
        if c.states[0].phase == 2:
            break
    assert (c.states[0].phase == 2) == allowed


@pytest.mark.parametrize("device", [False, True])
def test_early_speed_failure_is_an_actor_learning_sample_with_pre_reset_terminal(device):
    env = scripted_env()
    env.stationary_motion = True
    env.reward_config = config()
    for reward in env.rewards:
        reward.config = config()
    env.device_reward = DeviceReward(env.rewards, "cpu")
    original = env.device_packet

    def packet_values():
        values = original()
        values["COM_velocity_m_s"][0, 0] = 1.01
        return values

    env.device_packet = packet_values
    if device:
        device_boundary(env)
    job = stationary_job()
    job = replace(job, runtime=replace(job.runtime, steps_per_env=1))
    handle = build_policy(job, env.observations())
    adapter = GenericPPOAdapter.__new__(GenericPPOAdapter)
    adapter.job, adapter.env, adapter.ppo = job, env, handle["ppo"]
    adapter.measurement = Measurement(False, "cpu")
    adapter._warmup, adapter._steps_per_env = 0, 1
    adapter.update_once(SimpleNamespace(updates_used=0), 0)
    ended = env.completed[0]
    assert ended["failure_kind"] == "horizontal_speed_limit"
    assert ended["fault"] and not ended["course_success"] and env.courses[0].level == 0
    assert env.reset_ids == [0]
    assert adapter.ppo.storage.observations["recovery_actor_valid"][0, 0, 0]
    assert adapter.ppo.mask_summary["valid_actor_samples"] == 2


def test_new_reward_requires_explicit_full_learning_transition_and_preserves_two_adam_rng():
    old_job, job, obs = small_job(), stationary_job(), sample()
    old = build_policy(old_job, obs)
    update(old, obs)
    execution = dict(identity="source", training_semantics=dict(reward=old_job.reward.version))
    saved = old["capture"]({"updates": 1}, execution_state=execution)
    original = copy.deepcopy(saved)
    target = build_policy(job, obs)["capture"]({"updates": 0})["jump_learning_semantics"]
    transition = dict(
        source_checkpoint_sha256="a" * 64,
        source_execution_identity="source",
        source_training_semantics=execution["training_semantics"],
        target_training_semantics=dict(controller=controller_record(job)),
        source_learning_semantics=saved["jump_learning_semantics"],
        target_learning_semantics=target,
        force_new_cohort=True,
    )
    job = replace(
        job,
        initialization=replace(job.initialization, mode="full", sha256="a" * 64),
        assets=dict(job.assets, jump_physics_transition=transition),
    )
    new = build_policy(job, obs)
    new["restore"](saved)
    restored = new["capture"]({"updates": 1}, execution_state=execution)
    for key in (
        "actor",
        "critic",
        "optimizer",
        "std",
        "training_rng",
        "optimizer_parameter_binding",
    ):
        equal(saved[key], restored[key])
    equal(saved, original)
    for field in (
        "source_learning_semantics",
        "target_learning_semantics",
        "source_checkpoint_sha256",
    ):
        bad = replace(
            job, assets=dict(job.assets, jump_physics_transition=dict(transition, **{field: None}))
        )
        with pytest.raises(ValueError, match="semantics differ"):
            build_policy(bad, obs)["restore"](saved)
    same = replace(
        job, assets={k: v for k, v in job.assets.items() if k != "jump_physics_transition"}
    )
    build_policy(same, obs)["restore"](restored)


@pytest.mark.parametrize(
    "motion", [dict(COM_velocity_m_s=(1.01, 0, 0)), dict(omega_rad_s=(0, 1.01, 0))]
)
def test_shared_player_stops_on_the_same_truth_motion_limit(motion):
    from native_stand.simulation.jump_player import JumpPlayer
    from native_stand.tasks.jump.spec import build_task

    player = JumpPlayer.__new__(JumpPlayer)
    player.terrain = None
    player.motion_limits = config()
    player.plan = SimpleNamespace(output_contract=build_task(stationary_job()).contract)
    player.records = []
    player.execution = SimpleNamespace(tick=1, update=lambda *_: None)
    player.plant = SimpleNamespace(
        command=np.zeros(3),
        feedback=lambda: None,
        integrate_control=lambda: None,
        readback=lambda: dict(time_s=0.001),
        scoring_packet=lambda *_args, **_kw: packet(**motion),
    )
    with pytest.raises(RuntimeError, match="Stationary Jump task violation"):
        player.step(SimpleNamespace(vx=0, yaw=0, jump_requested=False))
    assert len(player.records) == 1
