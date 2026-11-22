"""Portable causal, actuation and outcome checks for the formal relay recipe."""

import ctypes
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from native_stand.experiments.config import job_from_record, load_job_config
from native_stand.learning.policies.factory import build_policy
from native_stand.simulation.dispatch import (
    DispatchError,
    execution_service,
    require_supported,
)
from native_stand.simulation.jump_build import build
from native_stand.simulation.jump_relay_backend import preflight
from native_stand.simulation.jump_relay_execution import compensation_model, spread_geometric
from native_stand.simulation.jump_shared_c import declared_input
from native_stand.simulation.jump_unified import UnifiedJump
from native_stand.tasks.jump import relay

FROZEN_TEST_SCOPE = "PORTABLE"


def prepared():
    return load_job_config(
        Path(__file__).parents[1] / "configs/jobs/jump_relay_isaac_prepared.json"
    )


def test_formal_relay_uses_generic_policy_and_rejects_a_stale_contract():
    job = prepared()
    assert execution_service(job)["module"].endswith(".jump_relay_backend")
    require_supported(job, "train")
    with pytest.raises(DispatchError, match="仅接入训练"):
        require_supported(job, "evaluate")
    with pytest.raises(ValueError, match="cannot launch"):
        preflight(job)
    with pytest.raises(ValueError, match="fixed-time"):
        relay.build_task(replace(job, runtime=replace(job.runtime, steps_per_env=64)))
    with pytest.raises(ValueError, match="fixed-time"):
        relay.build_task(replace(job, assets={**job.assets, "jump_contact_feedback": "unsafe"}))
    # Distinct from legacy Jump's 37D direct policy and 5,591+ privileged columns.
    td = TensorDict(
        dict(
            student_actor=torch.zeros(2, 33),
            student_critic=torch.zeros(2, 576),
            recovery_actor_valid=torch.ones(2, 1, dtype=torch.bool),
        ),
        batch_size=[2],
    )
    job = replace(job, runtime=replace(job.runtime, envs=2))
    h = build_policy(job, td)
    assert h["ppo"].actor(td).shape == (2, 6)
    assert h["ppo"].critic(td).shape == (2, 1)
    assert [g["lr"] for g in h["ppo"].optimizer.param_groups] == [6e-5, 1.2e-4]


def test_worker_run_record_preserves_empty_course_and_evaluation_contract():
    job = prepared()
    restored = job_from_record(job.as_run_record())
    require_supported(restored, "train")
    assert relay.build_task(restored).contract == relay.build_task(job).contract
    bad = replace(restored, evaluation=replace(restored.evaluation, conditions=[{"bad": 1}]))
    with pytest.raises(ValueError, match="fixed-time"):
        require_supported(bad, "train")


def test_actual_c_mapping_and_unsaturated_v4_input(tmp_path):
    ref = build(tmp_path / "control.so")
    c = UnifiedJump(ref["path"], 1, library_sha=ref["sha256"])
    q = torch.tensor([[0.21, 0.23, 0.0, -0.57, 0.54, 0.0]])
    signs = np.array([-1.0, -1.0, 1.0, -1.0])
    legs = [0, 1, 3, 4]
    spread = spread_geometric(q)[0].numpy()
    for length in (0.18, 0.28, 0.36):
        i = declared_input(
            now=10,
            gyro=[0, 0, 0],
            gravity=[0, -1, 0],
            accel=[0, -9.81, 0],
            q=q[0, legs].tolist(),
            dq=[0.0] * 6,
            adopted=q[0].tolist(),
            adopted_sequence=1,
            command=[2.0, 0.0, 0.34],
            sensor_tick=10,
            imu_tick=10,
            feedback_ticks=[10] * 6,
            driver_tau=[0.0] * 4,
            internal_tau=[0.0] * 4,
            support_J=np.tile(np.eye(2), (2, 1)),
            support_tick=10,
            support_valid=3,
            leg_length=[length, 0.36],
            leg_spread=spread,
            motion_entry=1,
        )
        for force in (-95.0, 13.3, 95.0):
            target = q[0].numpy().copy()
            target[legs] += force / 40 * signs
            target[[2, 5]] = [80.0, -80.0]
            f = c.FrameType()
            assert (
                c.lib.RLJumpMotorCommand(ctypes.byref(i), target.ctypes.data, ctypes.byref(f)) == 0
            )
            comp = compensation_model(torch.tensor([list(f.compensation_motor_nm)]))[0].numpy()
            motor = np.array(f.final_model_nm)
            pd = np.array(f.pd_nm)
            projected = comp[legs] * signs
            expected = np.clip(
                (-83.121 * np.array([length, 0.36]) + 40.242) * 0.8, 16.5, 27.0
            ) * np.sin(spread)
            np.testing.assert_allclose(projected, -np.repeat(expected[::-1], 2), atol=5e-6)
            np.testing.assert_allclose(
                motor[legs], np.clip(pd[legs] + comp[legs], -40, 40), atol=5e-6
            )
            np.testing.assert_allclose(motor[[2, 5]], [4.8, -4.8], atol=5e-7)
            if force == 13.3:
                np.testing.assert_allclose((motor - comp)[legs], pd[legs], atol=5e-6)


def packet(*, contact, guide=False, h=0.0, vz=0.0, forward=1.0):
    normal = torch.tensor([[100.0, 100.0]]) if contact else torch.zeros(1, 2)
    return dict(
        COM=torch.tensor([[0.0, 0.0, h + 0.3]]),
        COMv=torch.tensor([[0.0, forward, vz]]),
        normal=normal,
        restricted=torch.tensor([False]),
        guide_contact=torch.tensor([guide]),
        clearance=torch.ones(1, 2) * h,
        guide_clearance=torch.ones(1) * h,
        root=torch.tensor([[0.0, 0.4 + forward * 0.1, 0.34]]),
        length=torch.full((1, 2), 0.28),
        swing=torch.full((1, 2), -0.4),
        tilt=torch.zeros(1, 2),
        omega=torch.zeros(1, 3),
    )


def test_first_flight_requires_real_clearance_and_progress_cannot_be_replayed():
    v = torch.tensor([1.0])
    valid = torch.tensor([True])
    a = relay.AirProgress(v)
    assert a.tick(packet(contact=True), 1, valid, v, v).item() == 0
    for t in range(2, 40):
        a.tick(packet(contact=False, guide=True, h=0.10, vz=0.5), t, valid, v, v)
    assert not a.taken.any() and a.rise.item() == 0
    for t in range(40, 59):
        a.tick(packet(contact=False, h=0.01, vz=0.5), t, valid, v, v)
    assert not a.taken.any()
    assert a.tick(packet(contact=False, h=0.02, vz=0.6), 59, valid, v, v).item() > 0
    assert a.takeoff_ms.item() == 40
    assert a.tick(packet(contact=False, h=0.25, vz=0.0), 60, valid, v, v).item() > 0
    assert a.rise.item() > 0.20  # No 2 cm reward ceiling.
    assert a.tick(packet(contact=False, h=0.20), 61, valid, v, v).item() == 0
    a.tick(packet(contact=True, h=0.0), 62, valid, v, v)
    assert a.landed.item()
    assert a.tick(packet(contact=False, h=0.5, vz=0.8), 63, valid, v, v).item() == 0
    catch = relay.Catch(v)
    for t in range(1, 1901):
        catch.tick(packet(contact=True), t, 1900, v, v)
    assert catch.success(a, valid).item()
    assert not catch.success(relay.AirProgress(v), valid).item()


def test_observation_and_timer_blend_keep_motion_columns_and_previous():
    previous = torch.full((1, 6), 0.25)
    goal = torch.full_like(previous, 0.85)
    motion = torch.arange(31, dtype=torch.float)[None]
    obs = relay.actor_input(motion, 350, 700)
    torch.testing.assert_close(obs[:, :31], motion)
    torch.testing.assert_close(obs[:, 31:], torch.tensor([[0.35, 0.5]]))
    assert [
        relay.blend_target(previous, goal, t)[0, 0].item() for t in (0, 10, 20, 30)
    ] == pytest.approx([0.45, 0.65, 0.85, 0.85])
    assert previous[0, 0].item() == 0.25


def test_dr_unlock_counts_failed_approaches_and_requires_moving_clearance():
    c = relay.CourseWindow()
    too_few = [(500, 8, 8, 8, 8, 8, 0)] * 3
    for _ in range(20):
        c.record(too_few)
    assert c.level == 0
    success = [(100, 100, 90, 80, 70, 40, 0)] * 3
    for _ in range(19):
        c.record(success)
    saved = c.state_dict()
    other = relay.CourseWindow()
    other.restore(saved)
    other.record(success)
    assert other.level == 1 and other.cohorts == 0
