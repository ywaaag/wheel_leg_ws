"""Effective leg effort through reward, device memory and full PPO restore."""

import copy
import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_jump_skill_course import episode, scorer
from test_jump_skill_policy import equal, sample, update
from test_jump_stationary import stationary_job
from test_jump_unified import packet

from native_stand.experiments.config import load_job_config
from native_stand.experiments.plan import build_plan
from native_stand.learning.policies.factory import build_policy
from native_stand.simulation.dispatch import execution_service
from native_stand.simulation.jump_unified import job_controller_config
from native_stand.tasks.jump import skill_course
from native_stand.tasks.jump.device_reward import BEST, MEMORY, DeviceReward
from native_stand.tasks.jump.outcome import STATIONARY_CONFIG_ID, controller_record
from native_stand.tasks.jump.spec import build_task
from native_stand.tasks.jump.unified_reward import UnifiedReward

FROZEN_TEST_SCOPE = "PORTABLE"


def effort_job():
    job = stationary_job()
    return replace(
        job,
        reward=replace(job.reward, version=skill_course.PUSH_EFFORT_REWARD),
        assets=dict(job.assets, jump_push_effort=skill_course.PUSH_EFFORT),
    )


def reward(objective=0):
    result = scorer(objective)
    result.config = skill_course.reward_config(effort_job())
    return result


def drive(*, torque=40, vz=0.4, **changes):
    return packet(
        phase=2,
        COM_velocity_m_s=(0, 0, vz),
        actual_motor_Nm=(torque, torque, 0, torque, torque, 0),
        actual_dq_rad_s=(1, 1, 0, 1, 1, 0),
        **changes,
    )


def test_prepared_recipe_uses_official_backend_zero_allocation_and_local_execution_bindings():
    from native_stand.artifacts.io import file_sha256

    root = Path(__file__).resolve().parents[1]
    job = load_job_config(root / "configs/jobs/jump_effective_push_isaac_prepared.json")
    plan = build_plan(job)
    assert plan["total_updates"] == 0 and not plan["stages"]
    assert not plan["writes"] and not plan["starts_engine"]
    assert job.runtime.samples_per_update == 4096 * 64
    assert job.storage.checkpoint_every_updates == 100
    assert job.assets["jump_ground"] == "native_plane_v1"
    assert job.reward.version == skill_course.PUSH_EFFORT_REWARD
    assert build_task(job).contract["control"]["final_motor_caps"] == [40, 40, 4.8, 40, 40, 4.8]
    assert execution_service(job)["module"] == "native_stand.simulation.jump_backend"
    assert job_controller_config(job).config_id == STATIONARY_CONFIG_ID
    for name, local in (
        ("execution_manifest", "jump_control_source/manifest.json"),
        ("execution_jump_response", "jump_response.py"),
    ):
        ref = job.assets["jump_bindings"][name]
        assert ref["path"] == str(root / "src/native_stand/simulation" / local)
        assert file_sha256(ref["path"]) == ref["sha256"]
    invalid = replace(job, assets=dict(job.assets, jump_push_effort="unversioned"))
    with pytest.raises(ValueError, match="effort profile"):
        build_task(invalid)
    with pytest.raises(ValueError, match="distinct identities"):
        build_task(replace(job, reward=replace(job.reward, version=skill_course.STATIONARY_REWARD)))


def test_cap_effort_is_rewarded_more_without_torque_or_target_change_cost():
    paid = []
    for torque in (0, 10, 20, 40):
        r = reward()
        out = r.step(drive(torque=torque, adopted_target=(0.8,) * 6))
        paid.append(out["terms"]["push_effort_progress"])
        assert out["terms"]["push_progress"] > 0
        assert out["terms"]["torque"] == out["terms"]["target_change"] == 0
    assert paid == sorted(set(paid))
    assert paid[-1] == pytest.approx(4 * 0.4 / math.sqrt(2 * 9.81 * 0.02))
    assert list(effort_job().control.effort_limits_nm) == [40, 40, 4.8, 40, 40, 4.8]


@pytest.mark.parametrize("dq", [(0,) * 6, (1, 1, 80, -1, -1, -80)])
def test_stationary_or_opposing_leg_work_and_wheel_spin_cannot_earn_motor_credit(dq):
    out = reward().step(replace(drive(), actual_dq_rad_s=dq))
    assert out["terms"]["push_effort_progress"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        dict(COM_velocity_m_s=(0, 0, 0)),
        dict(COM_velocity_m_s=(0, 0, -0.4)),
        dict(COM_velocity_m_s=(1.001, 0, 0.4)),
        dict(omega_rad_s=(0, 1.001, 0)),
        dict(fault=True),
        dict(contact=(True, False)),
        dict(external_takeoff_assist=True),
        dict(phase=3),
    ],
)
def test_effort_credit_requires_safe_unassisted_supported_upward_push(changes):
    out = reward().step(replace(drive(), **changes))
    assert out["terms"].get("push_effort_progress", 0) == 0
    assert out["terms"].get("push_progress", 0) == 0


def test_oscillation_and_repeated_pushes_only_pay_new_velocity_records():
    r = reward(1)
    paid = 0
    for vz in (0.2, 0.4, 0.1, 0.4, 0.3, 0.8, 0.1, 0.9):
        out = r.step(drive(vz=vz))
        paid += out["terms"]["push_progress"] + out["terms"]["push_effort_progress"]
        if vz in (0.1, 0.3, 0.9):
            assert out["terms"]["push_effort_progress"] == 0
    assert paid == pytest.approx(8)
    # No takeoff: a full-cap torque hold cannot keep banking process reward.
    for _ in range(3000):
        out = r.step(drive(vz=0))
        if out["terminated"]:
            break
    assert out["terms"]["timeout"] == -80 and not out["course_success"]


def test_real_airborne_height_credit_is_doubled_and_full_completion_stays_required():
    r = reward(2)
    seq = episode(r)
    assert sum(x["terms"]["air_rise_progress"] for x in seq) == 2  # 8 * complete scale .25
    assert seq[-1]["active_jump_success"] and seq[-1]["terms"]["own_completion"] == 42
    ground = reward()
    out = ground.step(replace(drive(), COM_height_m=0.8))
    assert out["terms"].get("air_rise_progress", 0) == 0
    assert not out["actual_takeoff"]


def test_scalar_device_memory_masks_export_and_restore_match_with_full_motor_effort():
    rows = [reward(i % 3) for i in range(5)]
    device = DeviceReward(copy.deepcopy(rows), "cpu")
    for tick in range(190):
        packets = []
        for i in range(5):
            air = tick >= 130
            p = replace(
                drive(torque=10 * i, vz=min(tick / 100, 0.8)),
                phase=3 if air else 2,
                COM_height_m=0.4 + max(tick - 130, 0) / 1000,
                contact=(not air, not air),
                tire_clearance_m=(0.01, 0.01) if air else (0, 0),
                omega_rad_s=(0, 1.01 if i == 3 and tick >= 100 else 0, 0),
            )
            packets.append(p)
        packed = {
            f.name: torch.as_tensor(np.array([getattr(p, f.name) for p in packets]))
            for f in fields(packets[0])
        }
        enabled = torch.tensor([not r.failure_paid and not r.has_taken_off for r in rows])
        enabled[4] = tick < 80
        out = device.step(packed, enabled)
        for i, active in enumerate(enabled):
            if active:
                ref = rows[i].step(packets[i])
                assert float(out["total"][i]) == pytest.approx(ref["total"], abs=2e-12)
                assert bool(out["course_success"][i]) == ref["course_success"]
            else:
                assert out["total"][i] == 0
            for name in MEMORY:
                assert float(device.state[name][i]) == pytest.approx(
                    float(getattr(rows[i], name)), abs=2e-12
                )
            for name in BEST:
                assert float(device.best[name][i]) == pytest.approx(rows[i].best[name], abs=2e-12)
    device.export(list(range(5)), rows)
    for r in rows:
        state = r.state_dict()
        assert state["version"] == skill_course.PUSH_EFFORT_REWARD
        equal(UnifiedReward.restore(state).state_dict(), state)
        with pytest.raises(ValueError, match="version mismatch"):
            UnifiedReward.restore(dict(state, version=skill_course.STATIONARY_REWARD))
    before = {k: v.clone() for k, v in device.best.items()}
    rows[0] = reward()
    device.reset([0], rows)
    for name in BEST:
        assert torch.equal(before[name][1:], device.best[name][1:])


def test_full_learning_transition_keeps_both_adam_rng_and_rejects_same_run_reward_change():
    old_job, job, obs = stationary_job(), effort_job(), sample()
    old = build_policy(old_job, obs)
    update(old, obs)
    execution = dict(identity="source", training_semantics=dict(reward=old_job.reward.version))
    saved = old["capture"]({"updates": 1200}, execution_state=execution)
    original = copy.deepcopy(saved)
    target = build_policy(job, obs)["capture"]({"updates": 0})["jump_learning_semantics"]
    transition = dict(
        source_checkpoint_sha256="b" * 64,
        source_execution_identity="source",
        source_training_semantics=execution["training_semantics"],
        target_training_semantics=dict(controller=controller_record(job)),
        source_learning_semantics=saved["jump_learning_semantics"],
        target_learning_semantics=target,
        force_new_cohort=True,
    )
    with pytest.raises(ValueError, match="semantics differ"):
        build_policy(job, obs)["restore"](saved)
    job = replace(
        job,
        initialization=replace(job.initialization, mode="full", sha256="b" * 64),
        assets=dict(job.assets, jump_physics_transition=transition),
    )
    handle = build_policy(job, obs)
    handle["restore"](saved)
    restored = handle["capture"]({"updates": 1200}, execution_state=execution)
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
        "source_checkpoint_sha256",
        "source_learning_semantics",
        "target_learning_semantics",
    ):
        bad = replace(
            job, assets=dict(job.assets, jump_physics_transition=dict(transition, **{field: None}))
        )
        with pytest.raises(ValueError, match="semantics differ"):
            build_policy(bad, obs)["restore"](saved)
