"""Portable checks for the BC-bootstrapped PPO and its actual outcome gates."""

from dataclasses import replace
from pathlib import Path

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
from native_stand.simulation.jump_isaac_scene import IsaacScene
from native_stand.simulation.jump_relay_isaac import IsaacRelay
from native_stand.simulation.recovery_isaac.execution import Execution
from native_stand.tasks.jump import relay, relay_supervision

FROZEN_TEST_SCOPE = "PORTABLE"


def tuck_job():
    return load_job_config(
        Path(__file__).parents[1] / "configs/jobs/jump_relay_tuck_isaac_prepared.json"
    )


def test_bc_actor_bootstrap_uses_declared_policy_and_fresh_learner(tmp_path):
    job = tuck_job()
    assert relay.build_task(job_from_record(job.as_run_record())).contract == relay.contract(job)
    assert job.model.critic_input == relay.TUCK_CRITIC_DIM == 585
    spec = relay_supervision.inference_spec(prepared())
    teacher = build_actor(spec)
    path = tmp_path / "actor.pt"
    torch.save(dict(actor=teacher.state_dict(), inference_spec=spec.record()), path)
    job = replace(job, initialization=InitializationConfig("actor_only", path, file_sha256(path)))
    assert relay.build_task(job)
    td = TensorDict(
        dict(
            student_actor=torch.linspace(-1.0, 1.0, 66).reshape(2, 33),
            student_critic=torch.zeros(2, 585),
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


def test_completed_relay_publishes_tuck_counts_in_their_real_bands():
    e = IsaacRelay.__new__(IsaacRelay)
    e.tuck_enabled = True
    e.command_v = torch.tensor([0.0, 0.8, 1.9])
    e.trigger_speed = torch.tensor([0.1, 0.75, 1.8])
    e.speed_band = torch.arange(3)
    e.eligible = torch.tensor([True, True, True])
    e.failed = torch.tensor([False, True, False])
    e.plant_fault = torch.tensor([False, True, False])
    e.episode_return = torch.tensor([20.0, -20.0, 23.0])
    e.sample_level = 0
    e.approach_ms, e.jump_ms, e.catch_ms, e.catch_executed_ms = 1000, 700, 1200, 1200
    e.course = relay.TuckCourseWindow()
    e.air = a = relay.AirProgress(e.command_v, tuck_course=True)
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
    assert e.last["means"]["ascent_min_main_to_guide_gap_m"] == pytest.approx(0.11)
    assert (
        e.course.cohorts == 1
        and e.course.counts[2][relay.TUCK_OUTCOME_FIELDS.index("caught_tuck")] == 1
    )
