"""CPU contract and consumer checks for the five-frame Jump teacher."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_jump_relay import air_tick, packet
from test_jump_relay_tuck import tuck_job

from native_stand.experiments.config import load_job_config
from native_stand.learning.ppo.assembly import build_actor
from native_stand.learning.ppo.jump_relay import adjust_actor_rate, widen_time33_teacher
from native_stand.simulation.dispatch import execution_service
from native_stand.simulation.jump_relay_execution import varied_motor
from native_stand.simulation.jump_relay_isaac import MotionFrameBank
from native_stand.tasks.jump import relay, relay_history

FROZEN_TEST_SCOPE = "PORTABLE"


def history_job():
    return load_job_config(
        Path(__file__).parents[1] / "configs/jobs/jump_relay_history_teacher_isaac_prepared.json"
    )


def test_pretrigger_history_restores_and_is_causal_across_motion_handoff():
    ring = relay_history.History(torch.zeros(2))
    for ms in range(0, 60, 10):
        ring.push(torch.full((2, 22), float(ms)), ms)
    start = ring.snapshot()
    ring.push(torch.full((2, 22), -10.0), 50)  # no repeated read at a policy tick
    ring.push(torch.full((2, 22), 60.0), 60)
    ring.restore(start)
    ring.push(torch.full((2, 22), 60.0), 60)
    cmd = torch.tensor([[0.4, 0.0, 0.68], [0.25, 0.0, 0.68]])
    x = ring.observation(cmd, 0, 700)
    assert x.shape == (2, 115)
    torch.testing.assert_close(x[:, :110:22], torch.arange(20.0, 70.0, 10.0).expand(2, -1))
    torch.testing.assert_close(x[:, -5:-2], cmd)
    assert x[:, -2:].count_nonzero() == 0
    with pytest.raises(ValueError, match="skipped"):
        ring.push(torch.zeros(2, 22), 80)


def test_widened_history_actor_preserves_u100_style_mean_without_copying_std():
    job = history_job()
    assert execution_service(job)["module"] == "native_stand.simulation.jump_relay_backend"
    assert relay.build_task(job).job.model.critic_input == 675
    teacher, student = build_actor(tuck_job(extended=True)), build_actor(job)
    student.log_std.data.fill_(-2)
    gen = torch.Generator().manual_seed(28)
    x = torch.randn(64, 115, generator=gen)
    cmd = torch.rand(64, 3, generator=gen)
    cmd[:, 2] = 0.34
    x[:, -5:-2] = cmd / torch.tensor([4.0, 4.0, 0.5])
    x[:, -2:] = torch.tensor([0.33, 0.33 / 0.7])
    y = relay_history.time33(x, cmd, 330, 700)
    widen_time33_teacher(teacher, student)
    torch.testing.assert_close(student.mean(x), teacher.mean(y), rtol=2e-6, atol=2e-6)
    assert (student.log_std == -2).all()


def test_frame_bank_and_curriculum_count_distinct_new_cohorts():
    bank = MotionFrameBank(4, 7)
    for i in range(4):
        assert bank.choose(0) is None
        bank.append(SimpleNamespace(level=0, row=i))
    assert [bank.choose(0).row for _ in range(7)] == [0, 1, 2, 3, 0, 1, 2]
    assert bank.choose(0) is None
    bank.append(SimpleNamespace(level=0, row=4))
    assert {bank.choose(0).row for _ in range(4)} == {1, 2, 3, 4}
    assert bank.choose(1) is None and not bank.frames

    course = relay.TeacherCourseWindow()
    entries = dict(attempted=200, fast=150, caught=140, quality_caught=100, caught_tuck=55)
    counts = [entries.get(k, 0) for k in relay.TUCK_OUTCOME_FIELDS]
    for i in range(8):
        course.record([counts] * 3)
        assert course.level == int(i == 7)
    with pytest.raises(ValueError, match="saved state"):
        course.restore(relay.TuckCourseWindow().state_dict())


def test_height_reward_values_alignment_below_old_limit_and_preserves_failure_bounds():
    job = history_job()
    longer = replace(
        job,
        runtime=replace(job.runtime, steps_per_env=85),
        assets={**job.assets, "jump_relay": {**job.assets["jump_relay"], "jump_ms": 850}},
    )
    relay.build_task(longer)
    assert 0.85 * relay.PROCESS_COST_RATE_BOUND * relay.process_time_scale(
        850, True
    ) == pytest.approx(9.31)
    assert -relay.FAILURE * job.ppo.gamma**84 > relay.POSITIVE_SHAPING_BOUND + 9.31
    v, ok = torch.ones(1), torch.tensor([True])
    air = relay.AirProgress(v, tuck_course=True, extended_tuck=True, teacher=True)
    air_tick(air, packet(contact=True), 1, 850, ok, v, v)
    for ms in range(2, 22):
        s = packet(contact=False, h=0.10, vz=0.4)
        s["guide_clearance"].fill_(0.22)
        air_tick(air, s, ms, 850, ok, v, v)
    first = air.aligned_clearance.item()
    s["guide_clearance"].fill_(0.12)
    air_tick(air, s, 22, 850, ok, v, v)
    assert first < air.aligned_clearance.item() == pytest.approx(0.10)
    assert air.terminal_reward(~ok, v * 20).item() == relay.FAILURE
    assert air.terminal_reward(ok, v * 20).item() > relay.TEACHER_CATCH


def test_motor_randomization_respects_nominal_compensation_and_rated_limits():
    caps = torch.tensor([[40, 40, 4.8] * 2])
    p = torch.tensor([[60, -30, 3, -60, 30, -3.0]])
    d = torch.tensor([[-4, 1, 0, 4, -1, 0.0]])
    pd = p + d
    comp = torch.tensor([[-14, 10, 0, 14, -10, 0.0]])
    nominal = torch.ones(1, 3)
    for jump in (False, True):
        torch.testing.assert_close(
            varied_motor(pd, p, d, comp, nominal, caps, jump_owned=jump),
            (pd + (comp if jump else 0)).clamp(-caps, caps),
        )
    weak = varied_motor(pd, p, d, comp, torch.tensor([[1.0, 1.0, 0.9]]), caps, jump_owned=True)
    assert (weak.abs() <= 0.9 * caps).all()
    strong = varied_motor(pd, p, d, comp, torch.full_like(nominal, 1.1), caps, jump_owned=True)
    assert (strong.abs() <= caps).all()


def test_actor_rate_reacts_to_measured_kl_without_affecting_critic():
    job = history_job()
    actor, critic = job.ppo.learning_rate, job.ppo.critic_learning_rate
    ppo = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{"lr": actor}, {"lr": critic}]))
    assert adjust_actor_rate(ppo, job, job.ppo.kl_limit * 2) == pytest.approx(0.8 * actor)
    assert adjust_actor_rate(ppo, job, 0.0) == pytest.approx(1.05 * 0.8 * actor)
    assert ppo.optimizer.param_groups[1]["lr"] == critic
