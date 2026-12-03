"""Exercise the v9 reward, cohort/curriculum, PPO seed and delivered metrics on CPU."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from native_stand.artifacts.checkpoint import FULL_STATE_KEYS, SCHEMA_VERSION, LoadedSource
from native_stand.artifacts.io import read_jsonl
from native_stand.artifacts.metrics import MetricsWriter
from native_stand.experiments.config import InitializationConfig, load_job_config
from native_stand.learning.ppo import assembly, jump_relay
from native_stand.simulation.dispatch import require_supported
from native_stand.tasks.jump import relay, relay_height
from native_stand.tasks.jump import relay_robust as r

FROZEN_TEST_SCOPE = "PORTABLE"
ROOT = Path(__file__).resolve().parents[1]


def job_for(version):
    return load_job_config(ROOT / "configs/jobs" / f"jump_relay_{version}_isaac_prepared.json")


def tick_packet(n, *, vz, normal, clearance=0.0, z=0.34):
    ref = torch.zeros(n)
    root = ref.new_zeros((n, 13))
    root[:, [3, 6]] = math.sqrt(0.5)  # CAD forward to world +Y, CAD up to world +Z.
    return dict(
        root=root,
        COM=ref.new_tensor([0, 0, z]).repeat(n, 1),
        COMv=ref.new_tensor([0, 0, vz]).repeat(n, 1),
        clearance=ref.new_full((n, 2), clearance),
        normal=ref.new_tensor(normal).repeat(n, 1),
        support_force_N=ref.new_full((n,), sum(normal)),
        whole_clearance=ref.new_full((n,), clearance),
        guide_clearance=ref.new_full((n,), 0.2),
        length=ref.new_full((n, 2), 0.30),
        swing=ref.new_zeros((n, 2)),
        tilt=ref.new_zeros((n, 2)),
        omega=ref.new_zeros((n, 3)),
        restricted=ref.bool(),
        guide_contact=ref.bool(),
    )


def test_v9_actor_only_keeps_v8_mean_at_every_clock_phase(tmp_path):
    before = job_for("whole_height_v8")
    after = job_for("robust_v9")
    require_supported(after, "train")
    assert relay.build_task(after).contract["schedule"]["jump_ms"] == 850
    assert relay.build_task(after).contract["schedule"]["blend_ms"] == 30
    assert (after.model.actor_input, after.model.critic_input) == (115, 730)
    assert after.ppo.critic_warmup_updates == 8
    old = assembly.build_actor(before)
    full = dict.fromkeys(FULL_STATE_KEYS)
    full.update(
        schema_version=SCHEMA_VERSION,
        actor=old.state_dict(),
        counters={"updates": 1100},
        update=1100,
        critic_privileged_version=relay.WHOLE_CRITIC,
        action_version=before.action.version,
        interface_version=before.model.interface,
        runtime_state=dict(version=relay.EXECUTION, course=dict(version=relay.WHOLE_COURSE)),
        output_contract=relay.contract(before),
    )
    path = tmp_path / "v8-u1100.pt"
    sha = "a" * 64
    after = replace(after, initialization=InitializationConfig("actor_only", path, sha))
    model = jump_relay.bootstrap_actor(after, LoadedSource(full, path, sha))
    x = torch.rand(85, 115)
    x[:, -2] = torch.arange(85) / 100
    x[:, -1] = x[:, -2] / 0.85
    torch.testing.assert_close(model.mean(x), old.mean(x), rtol=0, atol=0)
    full.update(update=1142, counters={"updates": 1142})
    with pytest.raises(ValueError, match="v8 full u1100"):
        jump_relay.bootstrap_actor(after, LoadedSource(full, path, sha))


def test_actual_settlement_refunds_no_early_failure_or_unearned_credit():
    gamma = 0.997
    k = torch.arange(85).repeat(3)
    prog = r.RobustProgress(k.double(), 0, gamma)
    reward = torch.zeros_like(prog.discount)
    actual = reward.clone()
    for step in range(85):
        active = step <= k
        failed = step == k
        reward[:85] = -0.12
        reward[85:170] = 0.0
        reward[170:] = 0.8 if step == 2 else -0.03
        emitted = prog.settle(reward, active, failed)
        assert (emitted[~active] == 0).all()
        actual.add_(gamma**step * emitted)
    torch.testing.assert_close(actual, torch.full_like(actual, -20), rtol=0, atol=2e-12)


@torch.inference_mode()
def test_detect_drop_and_recontact_then_keep_real_first_flight_unpenalized():
    ref = torch.zeros(1)
    live = torch.ones(1, dtype=torch.bool)
    air = r.RobustProgress(ref, 2, 0.997)
    s0 = tick_packet(1, vz=0, normal=[90, 90])
    air.start(s0, ref, torch.full_like(ref, 14))
    launch = relay_height.LaunchProgress(ref)
    leg = torch.zeros(1, 4)

    def tick(ms, packet):
        return air.tick(packet, ms, 850, live, ref, ref, leg_q=leg, observed=live, launch=launch)

    for ms in range(1, 41):  # one wheel unloaded while crouching
        tick(ms, tick_packet(1, vz=-0.8, normal=[0, 90], clearance=0.003))
    assert air.any_gap_ms.item() == 40
    assert air.drop_ms.tolist() == [[40, 0]]
    # Support returned after the downward velocity had already reversed.
    tick(41, tick_packet(1, vz=0.04, normal=[0, 90], clearance=0.004))
    tick(42, tick_packet(1, vz=0.05, normal=[2000, 85], clearance=0.001))
    assert air.recontact_speed[0, 0] > 0.95 and air.recontact_bw[0, 0] > 14
    assert air.form_quality()[2].item() == pytest.approx((30 / 40) ** 2)
    for ms in range(43, 63):
        tick(ms, tick_packet(1, vz=1.5, normal=[0, 0], clearance=0.02, z=0.42))
    assert air.taken.item() and air.takeoff_ms.item() == 43
    assert air.any_gap_ms.item() == 40
    for ms in range(63, 96):
        tick(ms, tick_packet(1, vz=-1.5, normal=[0, 0], clearance=0.03, z=0.49))
    tick(96, tick_packet(1, vz=-0.2, normal=[3000, 500], z=0.47))
    assert air.landed.item() and air.first_land_ms.item() == 96
    assert air.landing_down.item() == pytest.approx(1.5)
    old_overload = air.landing_overload().clone()
    old_reward = air.terminal_reward(live, air.total_mass).clone()
    air.landing_down.fill_(3.0)
    torch.testing.assert_close(
        air.landing_overload(), old_overload
    )  # independent of actual impact speed
    assert (air.terminal_reward(live, air.total_mass) < old_reward).all()
    assert air.terminal_reward(~live, air.total_mass).item() == 0
    assert air.robust_memory().shape == (1, 36) and air.robust_memory().isfinite().all()
    assert air.total_debit().item() <= r.PROCESS_DEBIT_LIMIT


def test_world_heading_and_rate_and_velocity_use_commanded_axis():
    yaw = math.radians(24)
    c, s = math.cos(yaw / 2) / math.sqrt(2), math.sin(yaw / 2) / math.sqrt(2)
    root = torch.tensor([[0, 0, 0, c, s, s, c, 0, 0, 0, 0, 0, 1.1]], dtype=torch.float64)
    initial, error, rate = r.heading_form_errors(root, 0.1, 0.2)
    assert initial.item() == pytest.approx(yaw)
    assert error.item() == pytest.approx(yaw - 0.1)
    assert rate.item() == pytest.approx(0.9)
    fwd, side = r.project_velocity(torch.tensor([[0.0, 2.0, 0.0]]), initial)
    assert fwd.item() == pytest.approx(2 * math.cos(yaw))
    assert side.item() == pytest.approx(2 * math.sin(yaw))


def test_five_speed_cohort_and_disjoint_fresh_progress():
    speed, band, ages, spr, mass, mu, yaw = r.sample_cohort(np.random.default_rng(19), 2048, 2)
    assert np.ptp(np.bincount(band)) == 1
    assert (np.unique(ages, return_counts=True)[1] == 512).all()
    assert np.allclose(
        [np.mean(speed[band == i] == v) for i, v in enumerate(r.SPEEDS)], 0.6, atol=0.002
    )
    assert 0.75 <= spr.min() < 0.76 < 1.24 < spr.max() <= 1.25
    assert 0.88 <= mass.min() < 0.89 < 1.11 < mass.max() <= 1.12
    assert 0.38 <= mu.min() < 0.39 < 1.04 < mu.max() <= 1.05
    assert np.count_nonzero(yaw) == round(0.15 * 2048)
    course = r.RobustCourse()
    a = [[250, 200, 113, 0, 210] for _ in r.SPEEDS]
    b = [[250, 213, 125, 0, 210] for _ in r.SPEEDS]
    for _ in range(19):
        course.record(a, reused=True)
    assert (course.level, course.fresh_batches) == (0, 0)
    course.record(a)
    course.record(a)
    assert course.level == 0 and course.consecutive == 1 and course.batches == 0
    saved = course.state_dict()
    resumed = r.RobustCourse()
    resumed.restore(saved)
    resumed.record(a)
    assert resumed.level == 0
    resumed.record(a)
    assert resumed.level == 1 and resumed.consecutive == 0
    for _ in range(4):
        resumed.record(a)
    assert resumed.level == 1 and not resumed.last_window["qualified"]
    for _ in range(4):
        resumed.record(b)
    assert resumed.level == 2 and resumed.fresh_batches == 12


def test_relay_v9_json_and_tensorboard_include_missing_support_and_failed_return(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    speed = torch.tensor(r.SPEEDS)
    air = r.RobustProgress(speed, 0, 0.997)
    air.any_gap_ms.copy_(torch.tensor([0, 5, 20, 60, 120.0]))
    air.discounted_prefix[-1] = -20
    yes = torch.ones(5, dtype=torch.bool)
    catches = yes.clone()
    catches[-1] = False
    anchors, receipt = r.summarise(
        air,
        r.RobustCourse(),
        speed,
        torch.tensor([0, 0, 10, 20, 30]),
        yes,
        catches,
        catches,
        ~catches,
        ~yes,
        speed,
    )
    assert anchors[-1] == [1, 0, 0, 0, 1]
    assert receipt["by_age"][-1]["caught"] == 0
    assert receipt["overall"]["impact_peak_p90_BW"] is None
    path = tmp_path / "metrics.jsonl"
    metrics = MetricsWriter(path, every_updates=1)
    metrics.write(dict(update=11, jump_relay={"field_robustness": receipt}))
    metrics.close()
    event = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    assert event.Scalars("jump_relay/field/max/failure_discounted_return")[0].value == -20
    assert event.Scalars("jump_relay/field/max/charge_missing_ms")[0].value == 120
    assert list(read_jsonl(path))[0]["jump_relay"]["field_robustness"] == receipt
