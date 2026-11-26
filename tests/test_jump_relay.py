"""Portable causal, actuation and outcome checks for the formal relay recipe."""

import ctypes
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from native_stand.artifacts.checkpoint import save_full
from native_stand.artifacts.io import file_sha256, json_digest, read_jsonl, write_json
from native_stand.artifacts.metrics import MetricsWriter
from native_stand.experiments.config import job_from_record, load_job_config
from native_stand.learning.policies.factory import build_policy
from native_stand.simulation.dispatch import (
    DispatchError,
    execution_service,
    require_supported,
)
from native_stand.simulation.jump_build import build
from native_stand.simulation.jump_isaac_scene import IsaacScene, TickDerivatives
from native_stand.simulation.jump_relay_backend import (
    allocation,
    learner_binding,
    preflight,
    validate_repaired_source,
)
from native_stand.simulation.jump_relay_execution import (
    compensation_model,
    equivalent_request,
    spread_geometric,
)
from native_stand.simulation.jump_relay_isaac import IsaacRelay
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
    with pytest.raises(ValueError, match="fixed-time"):
        relay.build_task(replace(job, ppo=replace(job.ppo, gamma=0.9)))
    # Distinct from legacy Jump's 37D direct policy and 5,591+ privileged columns.
    td = TensorDict(
        dict(
            student_actor=torch.zeros(2, 33),
            student_critic=torch.zeros(2, 580),
            recovery_actor_valid=torch.ones(2, 1, dtype=torch.bool),
        ),
        batch_size=[2],
    )
    job = replace(job, runtime=replace(job.runtime, envs=2))
    h = build_policy(job, td)
    assert h["ppo"].actor(td).shape == (2, 6)
    assert h["ppo"].critic(td).shape == (2, 1)
    assert [g["lr"] for g in h["ppo"].optimizer.param_groups] == [1e-4, 1.2e-4]
    assert job.ppo.minibatches == 16 and job.ppo.epochs == 4
    old = replace(job, action=replace(job.action, version="jump_relay_150_80_v1"))
    with pytest.raises(DispatchError):
        require_supported(old, "train")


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
            limited = torch.tensor(list(f.limited_nm))
            motor = torch.tensor(motor, dtype=torch.float32)
            comp = torch.tensor(comp)
            nominal_jump = equivalent_request(motor, comp, 1.0, jump_owned=True)
            nominal_motion = equivalent_request(limited, comp, 1.0, jump_owned=False)
            if force == 13.3:
                torch.testing.assert_close(
                    nominal_jump[legs], torch.tensor(pd, dtype=torch.float)[legs]
                )
                torch.testing.assert_close(nominal_jump, nominal_motion)
            # DR cannot change the difference caused by switching motor law,
            # including when one motor law saturates first.
            for scale in (0.7, 1.3):
                jump = equivalent_request(motor, comp, scale, jump_owned=True)
                motion = equivalent_request(limited, comp, scale, jump_owned=False)
                torch.testing.assert_close(jump - motion, nominal_jump - nominal_motion)
                torch.testing.assert_close(motion - nominal_motion, (1 - scale) * comp)


def test_absolute_action_envelope_and_forward_sign_match_firmware(tmp_path):
    ctrl = build(tmp_path / "control.so")
    lib = ctypes.CDLL(ctrl["path"])
    leg_center = torch.tensor([[-0.15, -0.13, 0.15, -0.13]])
    center = relay.jump_reference(leg_center, torch.tensor([2.0]))
    scale, cap = relay.jump_action_bounds(center)
    zero = relay.jump_target(torch.zeros_like(center), center, scale, cap)
    torch.testing.assert_close(zero[:, [0, 1, 3, 4]], leg_center)
    torch.testing.assert_close(zero[:, [2, 5]], torch.full((1, 2), -2.0 / 0.06))
    high = relay.jump_target(torch.tensor([[2, 2, -2, 2, 2, -2]]), center, scale, cap)
    torch.testing.assert_close(high[:, [0, 1, 3, 4]], leg_center + 1.5)
    torch.testing.assert_close(high[:, [2, 5]], torch.full((1, 2), -80.0))
    low = relay.jump_target(-torch.ones_like(center), center, scale, cap)
    torch.testing.assert_close(low[:, [0, 1, 3, 4]], leg_center - 1.5)
    # The physical left motor is backward-positive, the right is
    # forward-positive. Both model channels have the same negative sign.
    target, joints, wheels = (
        (ctypes.c_float * 6)(*zero[0]),
        (ctypes.c_float * 4)(),
        (ctypes.c_float * 2)(),
    )
    assert lib.RLMotion31MapPolicyTargets(target, joints, wheels) == 0
    assert list(wheels) == pytest.approx([-2.0 / 0.06, 2.0 / 0.06])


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


def air_tick(air, sample, elapsed_ms, jump_ms, valid, forward, command):
    return air.tick(
        sample,
        elapsed_ms,
        jump_ms,
        valid,
        forward,
        command,
        leg_q=forward.new_zeros((len(forward), 4)),
        observed=valid,
    )


def test_next_cohort_can_reset_derivatives_created_by_inference_rollout():
    d = TickDerivatives(0.001)
    stopped = torch.zeros(1, 12)
    moving = torch.full_like(stopped, 0.1)
    d.sample(0, stopped)
    with torch.inference_mode():
        d.sample(1, moving)
    assert d.previous.is_inference() and d.acceleration.is_inference()

    # Stub engine I/O; keep prepare_rollout -> _begin -> IsaacScene.reset ->
    # TickDerivatives.reset_rows on the actual production call path.
    scene = IsaacScene.__new__(IsaacScene)
    scene.device, scene._ordered_reset, scene.dt = "cpu", False, 0.001
    scene.actual_ticks, scene.reset_epoch, scene.derivatives = 1, 0, d
    scene.ids = scene.all_ids = list(range(6))
    data = SimpleNamespace(
        default_root_state=torch.zeros(1, 13),
        default_joint_pos=torch.zeros(1, 6),
        root_link_lin_vel_w=moving[:, :3].clone(),
        root_link_ang_vel_w=moving[:, 3:6].clone(),
        joint_pos=torch.zeros(1, 6),
        joint_vel=moving[:, 6:].clone(),
    )

    def root_velocity(*, root_velocity, env_ids):
        data.root_link_lin_vel_w[env_ids.long()] = root_velocity[:, :3]
        data.root_link_ang_vel_w[env_ids.long()] = root_velocity[:, 3:]

    def joint_state(*, position, velocity, env_ids):
        data.joint_pos[env_ids.long()] = position
        data.joint_vel[env_ids.long()] = velocity

    scene.robot = SimpleNamespace(
        data=data,
        joint_names=[f"joint_{i}" for i in range(6)],
        write_root_link_pose_to_sim_index=lambda **kw: None,
        write_root_com_velocity_to_sim_index=root_velocity,
        write_joint_state_to_sim_index=joint_state,
    )
    scene.scene = SimpleNamespace(
        env_origins=torch.zeros(1, 3),
        reset=lambda ids: None,
        write_data_to_sim=lambda: None,
        update=lambda dt: None,
    )
    scene.sim = SimpleNamespace(forward=lambda: None)
    scene.measured = lambda: {**packet(contact=True), "joint": torch.zeros(1, 3, 6)}

    env = IsaacRelay.__new__(IsaacRelay)
    env._start_frame = None
    env.max_approach_reuses = 0
    env.fast_tick = None
    env.start_rule = {}
    env.rolling_start = False
    env.scene = scene
    env.scene_requests = [{"drop_m": 0.0}]
    env.pose = SimpleNamespace(q={}, root_support_height_m=0.34)
    env._sample_dr = lambda nominal: torch.ones(1, 1)
    env.approach_range = (0, 0)
    env.rng = np.random.default_rng(7)
    env.command = torch.zeros(1, 3)
    env.command_v = torch.zeros(1)
    env.control_fault = torch.zeros(1, dtype=torch.bool)
    env.measurement = SimpleNamespace(section=lambda _: nullcontext())
    reseeded = []
    env.drive = SimpleNamespace(
        adopted=torch.zeros(1, 6),
        ids=torch.arange(1),
        tick=1,
        fresh_episode=lambda q, dq, scale: reseeded.append(dq.clone()),
    )
    env.anchor = torch.zeros_like(env.drive.adopted)
    env.leg_center = torch.zeros(1, 4)
    env.form_joint_cols = torch.tensor([0, 1, 3, 4])
    assert not torch.is_inference_mode_enabled()
    env.prepare_rollout()
    assert scene.reset_epoch == 1 and scene.actual_ticks == d.tick == env.episode_start == 1
    torch.testing.assert_close(d.previous, stopped)
    assert d.acceleration.count_nonzero() == 0
    assert len(reseeded) == 1 and reseeded[0].count_nonzero() == 0
    assert env.mode == "jump" and env.drive.jump_owned and env.air.form_ticks.item() == 1


def test_first_flight_requires_real_clearance_and_progress_cannot_be_replayed():
    v = torch.tensor([1.0])
    valid = torch.tensor([True])
    a = relay.AirProgress(v)
    jump_ms = 700
    assert air_tick(a, packet(contact=True), 1, jump_ms, valid, v, v).item() == 0
    for t in range(2, 40):
        air_tick(a, packet(contact=False, guide=True, h=0.10, vz=0.5), t, jump_ms, valid, v, v)
    assert not a.taken.any() and a.rise.item() == 0
    for t in range(40, 59):
        air_tick(a, packet(contact=False, h=0.01, vz=0.5), t, jump_ms, valid, v, v)
    assert not a.taken.any()
    assert air_tick(a, packet(contact=False, h=0.02, vz=0.6), 59, jump_ms, valid, v, v).item() > 0
    assert a.takeoff_ms.item() == 40
    assert air_tick(a, packet(contact=False, h=0.25, vz=0.0), 60, jump_ms, valid, v, v).item() > 0
    assert a.rise.item() > 0.20  # No 2 cm reward ceiling.
    assert air_tick(a, packet(contact=False, h=0.20), 61, jump_ms, valid, v, v).item() == 0
    air_tick(a, packet(contact=True, h=0.0), 62, jump_ms, valid, v, v)
    assert a.landed.item()
    assert air_tick(a, packet(contact=False, h=0.5, vz=0.8), 63, jump_ms, valid, v, v).item() == 0
    catch = relay.Catch(v)
    for t in range(1, 1201):
        catch.tick(packet(contact=True), t, 1200, v, v)
    assert catch.success(a, valid).item()
    assert not catch.success(relay.AirProgress(v), valid).item()


def test_height_cannot_pay_for_a_crash_and_tuck_turns_off_before_landing():
    v = torch.tensor([1.0])
    valid = torch.tensor([True])
    a = relay.AirProgress(v)
    rewards = []
    for ms in range(1, 41):
        rewards.append(air_tick(a, packet(contact=True, vz=2.5), ms, 700, valid, v, v).item())
    for ms in range(41, 62):
        rewards.append(
            air_tick(a, packet(contact=False, h=0.02, vz=1), ms, 700, valid, v, v).item()
        )
    rewards.append(air_tick(a, packet(contact=False, h=0.25, vz=1), 100, 700, valid, v, v).item())
    tuck = a.tuck.clone()
    rewards.append(
        air_tick(a, packet(contact=False, h=0.65, vz=-0.1), 120, 700, valid, v, v).item()
    )
    assert torch.equal(a.tuck, tuck)
    rewards.append(air_tick(a, packet(contact=False, h=1.0, vz=0.1), 551, 700, valid, v, v).item())
    assert torch.equal(a.tuck, tuck)
    assert a.wheel.item() == pytest.approx(1.0)
    mass = torch.tensor([12.0])
    failed = a.terminal_reward(~valid, mass).item()
    caught = a.terminal_reward(valid, mass).item()
    assert failed == -20
    assert sum(rewards) < 4
    assert sum(rewards) + 0.997**69 * failed < 0
    assert caught == pytest.approx(20 + 20 * a.rise.item() + 16 * a.wheel.item())
    assert relay.landing_pose_error(packet(contact=True)).item() == 0
    assert relay.landing_pose_error(packet(contact=False, h=0.15)).item() > 0


def test_form_tracks_measured_mirror_wrap_and_level_on_the_first_fault_frame():
    v = torch.tensor([1.0])
    observed = torch.tensor([True])
    air = relay.AirProgress(v)
    nominal = packet(contact=True)
    air.observe_form(nominal, torch.tensor([[-0.2, 0.15, 0.2, 0.15]]), observed)
    fault = {
        **packet(contact=True),
        "length": torch.tensor([[0.30, 0.26]]),
        "swing": torch.tensor([[torch.pi - 0.02, -torch.pi + 0.02]]),
        "tilt": torch.tensor([[0.10, 0.16]]),  # pitch, roll
    }
    air.tick(
        fault,
        1,
        700,
        ~observed,
        v,
        v,
        leg_q=torch.tensor([[-0.3, 0.21, 0.5, 0.15]]),
        observed=observed,
    )
    air.observe_form({**fault, "tilt": torch.tensor([[2.0, 1.5]])}, torch.ones(1, 4), ~observed)
    torch.testing.assert_close(
        air.form_peak[0],
        torch.tensor([0.04, 0.04, 0.16, 0.10, 0.20, 0.06]),
        atol=4e-7,
        rtol=0,
    )
    torch.testing.assert_close(air.level_rms()[0], torch.tensor([0.16, 0.10]) / 2**0.5)
    assert air.form_ticks.item() == 2
    symmetric, level, quality = air.form_quality()
    assert not symmetric.item() and not level.item()
    air.rise.fill_(0.2)
    air.wheel.fill_(0.25)
    mass = torch.tensor([12.0])
    expected = 20 + 8 * quality.item()
    assert 20 < expected < 28
    assert air.terminal_reward(observed, mass).item() == pytest.approx(expected)


def test_yaw_is_not_damped_and_interrupted_cost_reserves_missing_ticks():
    v = torch.tensor([1.0])
    valid = torch.tensor([True])
    air = relay.AirProgress(v)
    p = packet(contact=True)
    air.observe_form(p, torch.zeros(1, 4), valid)
    p["omega"][0, 1] = 5.0
    assert air_tick(air, p, 1, 700, valid, v, v).item() == 0.0
    p["omega"][0, (0, 2)] = 1.0
    assert air_tick(air, p, 2, 700, valid, v, v).item() == pytest.approx(-2 / 3000)
    budget = 700 * 0.001 * relay.PROCESS_COST_RATE_BOUND
    debit = air.settle_interrupted_process_cost(valid, 700).item()
    assert debit == pytest.approx(budget * 698 / 700)
    assert air.process_cost.item() < budget < 10.0


def test_catch_rejects_six_degree_tilt_and_keeps_the_new_upright_gate():
    v = torch.tensor([1.0])
    air = relay.AirProgress(v)
    air.taken.fill_(True)
    air.landed.fill_(True)
    for rad, ok in ((0.085, True), (0.105, False)):
        catch = relay.Catch(v)
        p = {**packet(contact=True), "tilt": torch.tensor([[0.0, rad]])}
        for ms in range(1, 1201):
            catch.tick(p, ms, 1200, v, v)
        assert catch.success(air, torch.tensor([True])).item() is ok


@pytest.mark.parametrize(
    ("takeoff", "fall_at", "expected_ms"),
    [
        ([False, False], None, 0),
        ([True, False], 10, 50),
        ([True, True], 10, 1200),
    ],
)
def test_return_skips_only_an_impossible_catch(takeoff, fall_at, expected_ms):
    env = IsaacRelay.__new__(IsaacRelay)
    env.fast_tick = None
    env.drive = SimpleNamespace(jump_owned=True, adopted=torch.full((2, 6), 0.25))
    env.anchor = torch.zeros_like(env.drive.adopted)
    env.eligible = torch.tensor([True, True])
    env.failed = torch.tensor([False, False])
    v = torch.ones(2)
    env.air = relay.AirProgress(v)
    env.air.taken.copy_(torch.tensor(takeoff))
    env.air.landed.copy_(env.air.taken)
    env.catch = relay.Catch(v)
    env.sample = {
        k: value.repeat((2,) + (1,) * (value.ndim - 1)) for k, value in packet(contact=True).items()
    }
    env.catch_ms = 1200
    env.measurement = SimpleNamespace(section=lambda _: nullcontext())
    env._motion_target = lambda: torch.full_like(env.anchor, 0.85)
    seen = []

    def interval(target, ms, *, catching=False):
        assert catching and not env.drive.jump_owned
        seen.append(target)
        for t in range(ms + 1, ms + 11):
            env.catch.tick(env.sample, t, env.catch_ms, v, v)
        if ms == fall_at:
            env.failed[0] = True

    env._interval = interval
    _, success = env._motion_return()
    assert env.catch_executed_ms == expected_ms
    assert env.mode == "motion_return" and not env.drive.jump_owned
    assert success.tolist() == [False, expected_ms == 1200]
    if seen:
        torch.testing.assert_close(seen[0], torch.full_like(env.anchor, 0.45))


def test_last_jump_step_credits_full_catch_and_charges_each_failure_once():
    env = IsaacRelay.__new__(IsaacRelay)
    env.mode, env.phase_ms, env.jump_ms = "jump", 690, 700
    env.live, env.failed = torch.tensor([True, False, True]), torch.tensor([False, True, False])
    env.air = relay.AirProgress(torch.zeros(3))
    env.air.form_ticks.fill_(701)
    env.air.rise[0], env.air.wheel[0] = 0.2, 0.25
    env.episode_return = torch.tensor([1.0, -19.0, 0.8])
    env.scene = SimpleNamespace(physics=SimpleNamespace(mass=torch.ones(3, 4)))
    env.jump_reference = env.anchor = torch.zeros(3, 6)
    env.action_scale, env.action_cap = relay.jump_action_bounds(env.anchor)
    env._motion_return = lambda: ({}, torch.tensor([True, False, False]))

    def interval(_, ms, *, jumping=False):
        assert jumping and ms == 690
        env.failed[2] = True
        return torch.zeros_like(env.episode_return)

    finished = []
    env._interval = interval
    env._record_outcomes = lambda *_: finished.append(env.episode_return.clone())
    transition = env.step(torch.zeros_like(env.anchor))
    assert transition["terminated"].all()
    assert transition["extras"]["transition_valid"].tolist() == [True, False, True]
    torch.testing.assert_close(transition["rewards"], torch.tensor([28.0, 0.0, -20.0]))
    torch.testing.assert_close(finished[0], torch.tensor([29.0, -19.0, -19.2]))


def test_relay_metrics_keep_real_zeros_measured_populations_and_tensorboard(tmp_path):
    takeoff = torch.tensor([True, False, True])
    caught = torch.tensor([False, False, True])
    zero = torch.zeros_like(takeoff)
    ones = ~zero
    marks = dict.fromkeys(relay.OUTCOME_FIELDS, zero)
    marks.update(attempted=ones, eligible=ones, took_off=takeoff, caught=caught)
    _, summary = relay.summarise_outcomes(
        torch.tensor([0, 2, 2]),
        marks,
        dict(
            COM_rise_m=(torch.tensor([0.25, 999.0, 0.15]), takeoff),
            caught_aligned_clearance_m=(torch.tensor([0.20, 999.0, 0.10]), caught),
            high_speed_entry_in_1p8_to_2p0=(torch.tensor([0.0, 0.0, 1.0]), ones),
            max_jump_roll_rad=(torch.tensor([0.10, 0.20, 0.05]), ones),
            impact_N=(torch.tensor([0.0, 1.0, 999.0]), zero),
        ),
    )
    assert summary["means"]["COM_rise_m"] == pytest.approx(0.20)
    assert summary["maxima"]["COM_rise_m"] == pytest.approx(0.25)
    assert summary["means"]["impact_N"] is None
    target = tmp_path / "metrics.jsonl"
    writer = MetricsWriter(target, every_updates=1, tensorboard=False)
    logged = {}
    writer._board = SimpleNamespace(add_scalar=lambda k, v, update: logged.update({k: (v, update)}))
    writer.write(
        dict(update=7, jump_relay=summary, jump_relay_course={"level": 0}, valid_actor_samples=123)
    )
    row = read_jsonl(target)[0]
    assert row["jump_relay"] == summary and row["jump_relay_course"]["level"] == 0
    assert row["valid_actor_samples"] == 123
    assert logged["jump_relay/rates/takeoff_rate"] == (2 / 3, 7)
    assert logged["jump_relay/rates/catch_rate"] == (1 / 3, 7)
    assert logged["jump_relay/course_level"] == (0.0, 7)
    assert logged["jump_relay/maxima/max_jump_roll_rad"] == (pytest.approx(0.20), 7)
    assert logged["jump_relay/means/caught_aligned_clearance_m"] == (pytest.approx(0.10), 7)
    assert logged["jump_relay/means/high_speed_entry_in_1p8_to_2p0"] == (1 / 3, 7)
    assert logged["jump_relay/counts/failed_positive_return"] == (0.0, 7)
    assert logged["valid_actor_samples"] == (123.0, 7)


def test_successor_allocation_conserves_the_paused_run_budget(tmp_path):
    def bound(name, value):
        path = write_json(tmp_path / name, value)
        return dict(path=str(path), sha256=file_sha256(path))

    state = bound("state.json", dict(run_id="old", status="STOPPED_BOUNDED", updates_used=1))
    budget = bound(
        "budget.json", dict(limits=dict(formal=10000, smoke=0), used=dict(formal=1, smoke=0))
    )
    prior = dict(
        state=state, budget=budget, run_id="old", total_PPO_updates=10000, used_PPO_updates=1
    )
    job = prepared()
    for updates, valid in ((9999, True), (10000, False)):
        ref = bound(
            "allocation.json",
            dict(
                run_id="new",
                total_PPO_updates=updates,
                chain_wall_s=None,
                legacy_not_a_resume_source=True,
                prior_allocation=prior,
            ),
        )
        j = replace(
            job,
            limits=replace(job.limits, formal_updates=updates),
            assets=dict(
                relay_authorization=ref, jump_isaac=dict(resource_policy=dict(authorization=ref))
            ),
        )
        if valid:
            assert allocation(j)["run_id"] == "new"
        else:
            with pytest.raises(ValueError, match="remaining allocation"):
                allocation(j)


def test_failed_predecessor_can_recover_latest_save_without_refunding_updates(tmp_path):
    def bound(name, value):
        path = write_json(tmp_path / name, value)
        return dict(path=str(path), sha256=file_sha256(path))

    job = prepared()
    job = replace(job, assets={**job.assets, "jump_bindings": {}})
    config, source = job.as_run_record(), {"modules_sha256": "bound source"}
    checkpoint = save_full(
        tmp_path / "checkpoints/model_update_1.pt",
        dict(
            actor={},
            critic={},
            optimizer={"param_groups": [{}, {}]},
            std=torch.ones(6),
            rng=torch.get_rng_state(),
            training_rng={"torch": torch.get_rng_state()},
            warmup_updates_done=0,
            counters={"updates": 1},
            run_identity=str(tmp_path),
            source_identity=source,
            relay_binding=learner_binding(job),
            config_contract_sha256=json_digest(
                {
                    k: config[k]
                    for k in (
                        "model",
                        "observation",
                        "action",
                        "control",
                        "reward",
                        "curriculum",
                        "ppo",
                    )
                }
            ),
            runtime_state=dict(
                version=relay.EXECUTION,
                physical_restore=False,
                course={"version": job.curriculum.version},
            ),
        ),
    )
    digest = file_sha256(checkpoint)
    state = dict(
        run_id="old",
        status="FAILED",
        failure="checkpoint enqueue failed",
        updates_used=100,
        latest_model=dict(checkpoint=str(checkpoint), sha256=digest, update=1),
    )
    prior = dict(
        run_id="old",
        total_PPO_updates=9989,
        used_PPO_updates=100,
        checkpoint_update=1,
        uncheckpointed_updates=99,
        checkpoint=dict(path=str(checkpoint), sha256=digest),
        run=bound("run.json", dict(run_id="old", config=config, source=source)),
        state=bound("state.json", state),
        budget=bound(
            "budget.json", dict(limits=dict(formal=9989, smoke=0), used=dict(formal=100, smoke=0))
        ),
    )
    grant = dict(
        run_id="new",
        total_PPO_updates=9889,
        chain_wall_s=None,
        legacy_not_a_resume_source=True,
        prior_allocation=prior,
    )
    auth = bound("allocation.json", grant)
    job = replace(
        job,
        limits=replace(job.limits, formal_updates=9889),
        initialization=replace(
            job.initialization, mode="full", checkpoint=checkpoint, sha256=digest
        ),
        assets={
            **job.assets,
            "relay_authorization": auth,
            "jump_isaac": {"resource_policy": {"authorization": auth}},
        },
    )
    validate_repaired_source(job, allocation(job))
    with pytest.raises(ValueError, match="saved and charged updates separately"):
        validate_repaired_source(
            job, {**grant, "prior_allocation": {**prior, "uncheckpointed_updates": 0}}
        )
    settled = bound("state.json", {**state, "status": "STOPPED_BOUNDED", "failure": None})
    with pytest.raises(ValueError, match="saved and charged updates separately"):
        validate_repaired_source(job, {**grant, "prior_allocation": {**prior, "state": settled}})
    newer = bound("state.json", {**state, "latest_model": {**state["latest_model"], "update": 2}})
    with pytest.raises(ValueError, match="latest save"):
        validate_repaired_source(job, {**grant, "prior_allocation": {**prior, "state": newer}})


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

    def rates(**marks):
        entire = dict(
            attempted=100,
            eligible=100,
            took_off=90,
            fast=80,
            caught=70,
            virtual_clear=40,
            symmetric_takeoff=70,
            level_takeoff=60,
            quality_caught=50,
            quality_virtual_clear=31,
        )
        return [({**entire, **marks}).get(key, 0) for key in relay.OUTCOME_FIELDS]

    for bad in (
        [rates(attempted=500)] * 3,
        [rates(quality_caught=0)] * 3,
        [rates(), rates(), rates(quality_virtual_clear=10)],
    ):
        for _ in range(20):
            c.record(bad)
        assert c.level == 0
    success = [rates()] * 3
    for _ in range(19):
        c.record(success)
    saved = c.state_dict()
    other = relay.CourseWindow()
    other.restore(saved)
    other.record(success)
    assert other.level == 1 and other.cohorts == 0
