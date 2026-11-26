"""Portable checks for the BC-bootstrapped PPO and its actual outcome gates."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from test_jump_relay import air_tick, packet, prepared

from native_stand.artifacts.checkpoint import load_actor_source
from native_stand.artifacts.io import file_sha256
from native_stand.experiments.config import InitializationConfig, job_from_record, load_job_config
from native_stand.learning.inference import build_actor
from native_stand.learning.policies.factory import build_policy
from native_stand.learning.ppo.networks import initial_std
from native_stand.learning.ppo.performance import Measurement
from native_stand.simulation.jump_isaac_scene import IsaacScene, batched_joint_wrench
from native_stand.simulation.jump_relay_execution import RelayDrive
from native_stand.simulation.jump_relay_isaac import IsaacRelay
from native_stand.simulation.jump_response import Response
from native_stand.simulation.recovery_isaac.execution import Execution
from native_stand.tasks.jump import relay, relay_supervision

FROZEN_TEST_SCOPE = "PORTABLE"


def tuck_job(extended=False):
    variant = "extended_tuck" if extended else "tuck"
    path = Path(__file__).parents[1] / f"configs/jobs/jump_relay_{variant}_isaac_prepared.json"
    return load_job_config(path)


def test_frame_start_is_bounded_and_does_not_change_the_policy_contract():
    base = tuck_job()
    valid = dict(version="measured_motion_frame_v1", max_reuses=3)
    job = replace(base, assets={**base.assets, "jump_relay_start": valid})
    assert relay.approach_reuses(job_from_record(job.as_run_record())) == 3
    assert relay.build_task(job).contract == relay.build_task(base).contract
    assert relay.approach_reuses(base) == 0
    for limit in (True, 0, 8):
        j = replace(job, assets={**job.assets, "jump_relay_start": {**valid, "max_reuses": limit}})
        with pytest.raises(ValueError, match="1 to 7 reuses"):
            relay.build_task(j)
    seven = {**valid, "max_reuses": 7}
    with pytest.raises(ValueError, match="1.6–1.8 s"):
        relay.build_task(replace(job, assets={**job.assets, "jump_relay_start": seven}))
    seven["high_speed_approach_ms"] = [1600, 1800]
    assert (
        relay.approach_reuses(replace(job, assets={**job.assets, "jump_relay_start": seven})) == 7
    )
    old = prepared()
    with pytest.raises(ValueError, match="tuck course"):
        relay.build_task(replace(old, assets={**old.assets, "jump_relay_start": valid}))


def test_frame_start_restores_measured_state_and_runs_exactly_one_motion_step():
    env = IsaacRelay.__new__(IsaacRelay)
    env.tuck_enabled = True
    env.approach_range = (800, 800)
    env.start_rule = {}
    env.rolling_start = False
    env.fast_tick = None
    env.max_approach_reuses = 1
    env._start_frame = None
    env._start_frame_uses = 0
    env.rng = np.random.default_rng(7)
    env.course = relay.TuckCourseWindow()
    env.measurement = Measurement()
    env.command_v = torch.tensor([1.0])
    env.command = torch.zeros(1, 3)
    env.anchor = torch.zeros(1, 6)
    env.leg_center = torch.zeros(1, 4)
    env.control_fault = torch.zeros(1, dtype=torch.bool)
    env.form_joint_cols = torch.tensor([0, 1, 3, 4])
    drive = env.drive = RelayDrive.__new__(RelayDrive)
    drive.n, drive.tick = 1, 0
    drive.caps, drive.ids = torch.tensor([[40.0, 40.0, 4.8] * 2]), torch.arange(1)
    drive.adopted = torch.zeros(1, 6)
    drive.targets = torch.zeros(128, 1, 6)
    drive.leg = SimpleNamespace(tick=0, queue=torch.zeros(128, 2, 2))
    scene = env.scene = IsaacScene.__new__(IsaacScene)
    scene.actual_ticks = 0
    data = SimpleNamespace(
        root_link_pose_w=torch.zeros(1, 7),
        root_com_vel_w=torch.ones(1, 6),
        joint_pos=torch.zeros(1, 38),
        joint_vel=torch.full((1, 38), 0.5),
    )
    scene.robot = SimpleNamespace(data=data)
    fresh_starts = []
    restored = []
    calls = []

    def fresh():
        env.sample_level = env.course.level
        fresh_starts.append(scene.actual_ticks)
        env._reset_rollout()
        env.sample = scene.measured()

    def write(rows, *frame):
        assert rows.tolist() == [0]
        restored.append(tuple(x.clone() for x in frame))
        for key, value in zip(vars(data), frame, strict=True):
            getattr(data, key).copy_(value)
        env.sample = scene.measured()

    def measured():
        return {
            **packet(contact=True),
            "COMv": torch.tensor([[0.0, 1.0, 0.0]]),
            "joint": torch.stack((data.joint_pos, data.joint_vel), 1),
        }

    def interval(target, ms):
        assert not drive.jump_owned and env.mode == "approach"
        assert drive.tick == drive.leg.tick
        calls.append((ms, target.clone(), drive.leg.queue[2].clone()))
        scene.actual_ticks += 10
        drive.tick += 10
        drive.leg.tick += 10
        drive.adopted.add_(0.001)
        drive.targets[2].add_(0.001)
        drive.leg.queue[2].add_(0.002)
        data.root_link_pose_w.add_(0.001)
        data.joint_pos.add_(0.002)
        env.sample = scene.measured()

    env._begin = fresh
    scene._write_reset_state = write
    scene.measured = measured
    env._motion_target = lambda: drive.targets[2]
    env._interval = interval
    env.prepare_rollout()
    assert len(calls) == 80 and env.approach_ms == 800
    expected = calls[-1]
    old_anchor = env.anchor.clone()
    data.joint_vel.zero_()
    data.root_com_vel_w.zero_()
    drive.tick += 1900
    drive.leg.tick += 1900
    drive.adopted.zero_()
    drive.targets.zero_()
    drive.leg.queue.zero_()
    scene.actual_ticks += 1900
    env.prepare_rollout()
    assert env.mode == "jump" and drive.jump_owned and env.phase_ms == 0
    assert len(calls) == 81 and env.approach_ms == 10 and env.approach_replayed
    assert drive.tick == drive.leg.tick == 800 and scene.actual_ticks == 2710
    assert calls[-1][0] == expected[0] == 790
    torch.testing.assert_close(calls[-1][1:], expected[1:])
    torch.testing.assert_close(env.anchor, old_anchor)
    assert restored[-1][1].tolist() == [[1.0] * 6]
    assert restored[-1][-1].tolist() == [[0.5] * 38]
    env.prepare_rollout()
    assert len(fresh_starts) == 2 and not env.approach_replayed
    env.course.level = 1
    env.prepare_rollout()
    assert len(fresh_starts) == 3 and env.approach_ms == 1400


def test_batched_wrench_preserves_ordered_channel_sums():
    gen = torch.Generator().manual_seed(41)
    q = torch.nn.functional.normalize(torch.randn(32, 11, 4, generator=gen), dim=-1)
    tau = torch.randn(32, 6, generator=gen)
    axes = torch.randn(6, 3, generator=gen)
    parents = torch.tensor([0, 0, 1, 0, 0, 6])
    children = [2, 3, 4, 5, 7, 8]
    anchors = list(zip(parents.tolist(), children, axes, strict=True))

    def rotate(quat, vec):
        xyz = quat[..., :3]
        v = xyz.cross(vec, dim=-1) * 2
        return vec + quat[..., 3:4] * v + xyz.cross(v, dim=-1)

    expected = q.new_zeros((32, 11, 3))
    for k, (parent, child, axis) in enumerate(anchors):
        x = rotate(q[:, parent], axis.expand(32, -1)) * tau[:, k : k + 1]
        expected[:, parent] -= x
        expected[:, child] += x
    actual = torch.empty_like(expected)
    batched_joint_wrench(rotate, q, parents, axes, anchors, tau, actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _response_fit():
    names = tuple(f"p{i}" for i in range(13))
    values = [1.0, 0.1, 0.2, 4.0, 6.0, 1.0, -1.0, 2.0, 3.0, 0.4, 0.0, 0.0, 0.0]
    observer = dict(
        transport_ms=8, q_age_ms=2, v_age_ms=4, q_reference=[0.0, 0.0], velocity_tau_ms=3.0
    )
    side = dict(parameters=dict(zip(names, values, strict=True)), effective_observer=observer)
    return dict(parameter_names=names, sides={"L": side, "R": side}), observer, values


def test_rolling_rebases_only_a_failed_rows_sensor_and_torque_history():
    fit, _, _ = _response_fit()
    d = RelayDrive.__new__(RelayDrive)
    Execution.__init__(d, fit, Response, 2, effort_caps=[40, 40, 4.8, 40, 40, 4.8])
    d.scale = torch.ones(2, 1)
    d.c_motor = d.native = d.extra = torch.zeros(2, 6)
    d.pd_ok = torch.ones(2, dtype=torch.bool)
    d.fault = torch.zeros_like(d.pd_ok)
    d.motor_queue = d.leg.queue.clone()
    d.motor_actual = d.leg.actual.clone()
    q = torch.tensor([[0.1, -0.2, 0.0, 0.3, 0.4, 0.0], [0.2, 0.3, 0.0, -0.5, 0.1, 0.0]])
    dq = q * 0.4
    d.fresh_episode(q, dq, d.scale.clone())
    for moment in range(190):
        if moment % 10 == 0:
            d.submit(q * (moment / 100.0))
            d.report(q.new_full((2, 16), float(moment)), q, dq)
        d.step(q, dq, fault_mask=d.fault)
        if moment == 129:
            captured = d.capture_approach_frame()
    before = d.capture_approach_frame()
    d.restore_approach_rows(captured, torch.tensor([1]))
    assert d.tick == d.leg.tick == 190
    assert d.observed_tick.tolist() == [
        int(before["tensors"]["observed_tick"][0]),
        int(captured["tensors"]["observed_tick"][1]) + 60,
    ]
    for key in ("targets", "wheel_queue", "packet", "motor_queue"):
        buf = getattr(d, key)
        shift = 60 if len(buf) == 128 else 6
        old = captured["tensors"][key]
        torch.testing.assert_close(buf[:, 0], before["tensors"][key][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(buf[:, 1], old[:, 1].roll(shift, 0), rtol=0, atol=0)
    for key in ("qhist", "vhist", "queue"):
        buf = getattr(d.leg, key)
        torch.testing.assert_close(buf[:, :2], before["leg"][key][:, :2], rtol=0, atol=0)
        torch.testing.assert_close(
            buf[:, 2:], captured["leg"][key][:, 2:].roll(60, 0), rtol=0, atol=0
        )
    torch.testing.assert_close(d.adopted[0], before["tensors"]["adopted"][0], rtol=0, atol=0)
    torch.testing.assert_close(d.adopted[1], captured["tensors"]["adopted"][1], rtol=0, atol=0)


@pytest.mark.parametrize("extended", [False, True])
def test_bc_actor_bootstrap_uses_declared_policy_and_fresh_learner(tmp_path, extended):
    job = tuck_job(extended)
    assert relay.build_task(job_from_record(job.as_run_record())).contract == relay.contract(job)
    assert job.model.critic_input == sum(width for _, width in relay.critic_fields(job))
    assert job.model.critic_input == (586 if extended else 585)
    if extended:
        assert relay.contract(job) == relay.contract(tuck_job())
        with pytest.raises(ValueError, match="causal Critic"):
            relay.build_task(replace(job, reward=tuck_job().reward))
    spec = relay_supervision.inference_spec(prepared())
    teacher = build_actor(spec)
    path = tmp_path / "actor.pt"
    torch.save(dict(actor=teacher.state_dict(), inference_spec=spec.record()), path)
    job = replace(job, initialization=InitializationConfig("actor_only", path, file_sha256(path)))
    assert relay.build_task(job)
    td = TensorDict(
        dict(
            student_actor=torch.linspace(-1.0, 1.0, 66).reshape(2, 33),
            student_critic=torch.zeros(2, job.model.critic_input),
            recovery_actor_valid=torch.ones(2, 1, dtype=torch.bool),
        ),
        batch_size=[2],
    )
    src = load_actor_source(path)
    learner = build_policy(job, td, source=src)["ppo"]
    torch.testing.assert_close(learner.actor(td), teacher(td), rtol=0, atol=0)
    torch.testing.assert_close(learner.actor.log_std.exp(), initial_std(job))
    assert not torch.equal(learner.actor.log_std, teacher.log_std)
    assert len(learner.optimizer.param_groups) == 2 and not learner.optimizer.state_dict()["state"]
    assert learner.critic(td).shape == (2, 1)
    wrong = {**src.payload, "optimizer": {}}
    torch.save(wrong, path)
    job = replace(job, initialization=replace(job.initialization, sha256=file_sha256(path)))
    with pytest.raises(ValueError, match="only the declared inference Actor"):
        build_policy(job, td, source=load_actor_source(path))


def test_tuck_rewards_real_progress_outside_old_gap_and_cannot_reward_repetitions():
    v = torch.tensor([1.0])
    ok = torch.tensor([True])
    a, old = relay.AirProgress(v, tuck_course=True), relay.AirProgress(v)

    def air(*, length, gap, height=0.06, vz=0.3):
        s = packet(contact=False, h=height, vz=vz)
        s["length"].fill_(length)
        s["guide_clearance"].fill_(height + gap)
        return s

    paid = 0.0
    for trace in (a, old):
        air_tick(trace, packet(contact=True, vz=2.4), 1, 700, ok, v, v)
        assert trace.tuck.item() == 0
        for t in range(2, 22):
            reward = air_tick(trace, air(length=0.30, gap=0.16), t, 700, ok, v, v)
            if trace is a:
                paid += reward.item()
        assert trace.taken.item()
    assert old.tuck.item() == 0 < a.tuck.item()
    initial = a.tuck.item()
    improve = air_tick(a, air(length=0.28, gap=0.14), 22, 700, ok, v, v).item()
    assert improve > 0 and a.tuck.item() > initial
    assert air_tick(a, air(length=0.28, gap=0.14), 23, 700, ok, v, v).item() == 0
    paid += improve
    for t in range(24, 44):
        paid += air_tick(a, air(length=0.26, gap=0.11), t, 700, ok, v, v).item()
        assert a.tuck_ready.item() == (t == 43)
    assert a.tuck_memory().shape == (1, 5)
    assert a.guide_gap_min.item() == pytest.approx(0.11)
    score = a.tuck.item()
    for t, vz in ((44, -0.1), (551, 1.0)):
        air_tick(a, air(length=0.18, gap=0.0, height=0.3, vz=vz), t, 700, ok, v, v)
        assert a.tuck.item() == score
    air_tick(a, packet(contact=True), 560, 700, ok, v, v)
    assert air_tick(a, air(length=0.18, gap=0.0), 561, 700, ok, v, v).item() <= 0
    assert a.tuck.item() == score
    assert paid + relay.PUSH_SPEED_CAP * relay.PUSH < 4.0
    assert a.terminal_reward(~ok, torch.tensor([20.0])).item() == relay.FAILURE
    assert a.terminal_reward(ok, torch.tensor([20.0])).item() > relay.CATCH + 5 * score


def test_extended_tuck_credits_only_same_tick_clearance_and_preserves_failure_bound():
    v, ok = torch.tensor([1.0]), torch.tensor([True])
    a = relay.AirProgress(v, tuck_course=True, extended_tuck=True)

    def step(t, height, gap, vz, *, contact=False):
        s = packet(contact=contact, h=height, vz=vz)
        s["length"].fill_(0.26)
        s["guide_clearance"].fill_(height + gap)
        return air_tick(a, s, t, 700, ok, v, v).item()

    paid = step(1, 0.0, 0.0, 2.4, contact=True)
    for t in range(2, 22):
        paid += step(t, 0.03, 0.02, 0.4)
    assert a.taken.item() and not a.tuck_measured.item()
    assert a.aligned_clearance.item() == 0.0
    paid += step(22, 0.19, 0.17, 0.2)
    paid += step(23, 0.12, 0.14, -0.45)
    assert a.aligned_clearance.item() == pytest.approx(0.06)
    assert a.process_cost.item() == 0.0  # still in the tuck window
    assert step(24, 0.15, 0.05, -0.451) < 0.0
    assert a.aligned_clearance.item() == pytest.approx(0.06)
    paid += step(550, 0.08, 0.12, -0.1)
    assert a.aligned_clearance.item() == pytest.approx(0.08)
    assert step(551, 0.17, 0.02, 0.1) < 0.0
    assert a.aligned_clearance.item() == pytest.approx(0.08)
    step(552, 0.0, 0.0, 0.0, contact=True)
    step(553, 0.20, 0.02, 0.5)
    assert a.aligned_clearance.item() == pytest.approx(0.08)
    assert not a.tuck_ready.item()  # one aligned tick is not the 20 ms milestone

    mass = torch.tensor([20.0])
    wanted = 20 + 20 * a.rise.item() + 16 * 0.19 + 8 * 0.08 + 12 * a.tuck.item()
    assert a.terminal_reward(ok, mass).item() == pytest.approx(wanted)
    assert relay.POSITIVE_SHAPING_BOUND == pytest.approx(4.0)
    assert paid <= relay.POSITIVE_SHAPING_BOUND
    assert a.terminal_reward(~ok, mass).item() + paid <= -16.0
    debit = a.settle_interrupted_process_cost(ok, 700).item()
    assert debit > 0.0 and a.process_cost.item() < 9.32


def test_tuck_course_requires_consecutive_windows_and_measured_high_speed_before_dr():
    c = relay.TuckCourseWindow()
    speed = c.commands(np.random.default_rng(15), 2048)
    assert (speed == 0).sum() == (speed > 1.32).sum() == 256
    assert ((speed >= 0.32) & (speed <= 1.32)).sum() == 1536

    def window(course, *, tuck=26, virtual=30, actual=30, high=False):
        marks = dict(
            attempted=100,
            fast=65,
            caught=55,
            quality_caught=21,
            caught_tuck=tuck,
            quality_virtual_clear=virtual,
            high_command_attempted=50,
            high_actual_entry=actual,
        )
        row = [marks.get(k, 0) for k in relay.TUCK_OUTCOME_FIELDS]
        for _ in range(course.window):
            course.record([row, row, row if high else [0] * len(row)])

    window(c, tuck=0)
    assert (c.level, c.qualified_windows) == (0, 0)
    window(c)
    assert (c.level, c.qualified_windows) == (0, 1)
    restored = relay.TuckCourseWindow()
    restored.restore(c.state_dict())
    window(restored, tuck=0)
    assert restored.qualified_windows == 0
    window(restored)
    window(restored)
    assert (restored.level, restored.qualified_windows) == (1, 0)
    window(restored, actual=0, high=True)
    window(restored, virtual=0, high=True)
    assert (restored.level, restored.qualified_windows) == (1, 0)
    window(restored, high=True)
    window(restored, high=True)
    assert (restored.level, restored.qualified_windows) == (2, 0)
    with pytest.raises(ValueError, match="saved state differs"):
        restored.restore(relay.CourseWindow().state_dict())


def test_batched_physical_anchors_preserve_individual_spring_and_loop_distances():
    scene = IsaacScene.__new__(IsaacScene)
    scene.num_envs = 5
    scene.anchor_pair_bodies = torch.tensor([0, 2, 0, 3, 1, 3, 2, 0])
    gen = torch.Generator().manual_seed(22)
    scene.anchor_pair_locals = torch.randn(8, 3, generator=gen) * 0.2
    scene.spring_anchors = [None, None]
    pos = torch.randn(5, 4, 3, generator=gen)
    quat = torch.nn.functional.normalize(torch.randn(5, 4, 4, generator=gen), dim=-1)

    def rotate(q, x):
        yz = q[..., :3]
        t = yz.cross(x, dim=-1) * 2.0
        return x + q[..., 3:4] * t + yz.cross(t, dim=-1)

    scene.apply = rotate
    spring, loop = scene._relay_anchor_distances(pos, quat)
    order = scene.anchor_pair_bodies.tolist()
    expected = [
        pos[:, b] + rotate(quat[:, b], u.expand(scene.num_envs, -1))
        for b, u in zip(order, scene.anchor_pair_locals, strict=True)
    ]
    expected = torch.stack(
        [(expected[k] - expected[k + 1]).norm(dim=-1) for k in range(0, len(expected), 2)], -1
    )
    torch.testing.assert_close(torch.cat((spring, loop), -1), expected, rtol=0.0, atol=0.0)


def test_nonfinite_device_targets_are_latched_before_entering_the_queue():
    e = Execution.__new__(Execution)
    e.n, e.tick = 3, 50
    e.range_hi = torch.tensor([1.5, 1.5, 100.0] * 2)
    e.range_lo = -e.range_hi
    for key in ("raw", "range_request", "requested"):
        setattr(e, key, torch.zeros(3, 6))
    e.adopted = torch.ones(3, 6) * 0.2
    e.request_tick = torch.zeros(3, dtype=torch.long)
    e.lower, e.upper = -torch.ones(3, 6), torch.ones(3, 6)
    raw = torch.full((3, 6), 2.0)
    raw[1, 1] = float("nan")
    with pytest.raises(ValueError, match="Finite raw"):
        e.submit(raw)
    fault = torch.tensor([False, False, True])
    target = e.submit(raw, fault_mask=fault)
    assert fault.tolist() == [False, True, True]
    torch.testing.assert_close(target[0], torch.ones(6))
    torch.testing.assert_close(target[1:], e.adopted[1:])
    assert e.request_tick.tolist() == [50, 50, 50]


@pytest.mark.parametrize("replayed", [False, True])
@pytest.mark.parametrize("extended", [False, True])
def test_completed_relay_publishes_tuck_counts_in_their_real_bands(replayed, extended):
    e = IsaacRelay.__new__(IsaacRelay)
    e.tuck_enabled = True
    e.command_v = torch.tensor([0.0, 0.8, 1.9])
    e.trigger_speed = torch.tensor([0.1, 0.75, 1.79 if extended else 1.8])
    e.speed_band = torch.arange(3)
    e.eligible = torch.tensor([True, True, True])
    e.failed = torch.tensor([False, True, False])
    e.plant_fault = torch.tensor([False, True, False])
    e.episode_return = torch.tensor([20.0, -20.0, 23.0])
    e.sample_level = 0
    e.approach_ms, e.jump_ms, e.catch_ms, e.catch_executed_ms = 1000, 700, 1200, 1200
    e.approach_replayed = replayed
    e.start_rule = {"version": "measured_motion_frame_v1"}
    e.rolling_start = False
    e._start_frame = SimpleNamespace(approach_ms=1000)
    e._start_frame_uses = int(replayed)
    e.course = relay.TuckCourseWindow()
    e.air = a = relay.AirProgress(e.command_v, tuck_course=True, extended_tuck=extended)
    a.taken[:] = torch.tensor([True, False, True])
    a.landed.copy_(a.taken)
    a.tuck_ready[2] = True
    a.tuck_measured.copy_(a.taken)
    a.guide_gap_min[a.taken] = torch.tensor([0.15, 0.07])
    a.span[2] = 0.14
    a.form_ticks[:] = 701
    handoff = {
        key: value.expand(3, *value.shape[1:]) for key, value in packet(contact=True).items()
    }
    e._record_outcomes(handoff, torch.tensor([True, False, True]))
    b0, b1, b2 = e.last["speed_bands"]
    assert b0["caught"] == 1 and b0["caught_tuck"] == 0
    assert b1["plant_fault"] == 1 and b1["caught"] == 0
    assert b2["high_command_attempted"] == b2["high_actual_entry"] == b2["caught_tuck"] == 1
    assert e.last["counts"]["attempted"] == 3 and e.last["counts"]["caught"] == 2
    assert e.last["rates"]["high_actual_entry_rate"] == 1.0
    window = "tuck_window" if extended else "ascent"
    assert e.last["means"][f"{window}_min_main_to_guide_gap_m"] == pytest.approx(0.11)
    if extended:
        assert e.last["means"]["high_speed_entry_in_1p8_to_2p0"] == 0.0
        assert e.last["maxima"]["high_speed_entry_shortfall_m_s"] == pytest.approx(0.01, abs=1e-7)
    assert e.course.cohorts == int(not replayed) and e.course.counts[2][
        relay.TUCK_OUTCOME_FIELDS.index("caught_tuck")
    ] == int(not replayed)
    assert e.last["course_consumed"] is not replayed
