"""Targeted C continuation keeps the existing firmware and paid learner contracts."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_jump_relay_robust import job_for, tick_packet

from native_stand.simulation.jump_relay_backend import RelayAdapter
from native_stand.simulation.jump_relay_isaac import IsaacRelay
from native_stand.tasks.jump import relay, relay_height
from native_stand.tasks.jump import relay_robust as r

FROZEN_TEST_SCOPE = "PORTABLE"


def test_targeted_recipe_keeps_all_deployment_and_critic_fields():
    base = job_for("robust_v9")
    target = job_for("targeted_v9_1")
    before = relay.build_task(base).contract
    after = relay.build_task(target).contract
    assert after == {
        **before,
        "schedule": {**before["schedule"], "training_approach_ms": [2000, 2200]},
    }
    assert relay.critic_fields(target) == relay.critic_fields(base)
    assert target.model == base.model
    assert target.ppo == base.ppo
    assert target.curriculum.stage == 2
    assert target.storage.checkpoint_every_updates == 100


def test_targeted_c_has_exact_ages_per_speed_and_real_combination_anchors():
    v, g, a, s, m, mu, yaw = r.sample_cohort(np.random.default_rng(29), 2048, 2, targeted=True)
    assert np.ptp(np.bincount(g)) == 1
    assert np.unique(a, return_counts=True)[1].tolist() == [512] * 4
    assert (s >= 0.8).all() and (s <= 1.2).all()
    assert (m >= 0.9).all() and (m <= 1.1).all()
    assert (mu >= 0.4).all() and (mu <= 1).all()
    for i, speed in enumerate(r.SPEEDS):
        mask = g == i
        assert 0.59 < np.mean(v[mask] == speed) < 0.61
        assert np.ptp(np.unique(a[mask], return_counts=True)[1]) <= 1
        for spring, mass, friction in r.COMBOS:
            corner = mask & (s == spring) & (m == mass) & (mu == friction)
            assert corner.sum() == round(0.10 * mask.sum())
            assert ((a[corner] == 30) & (yaw[corner] == 0)).all()
    with pytest.raises(ValueError, match="starts in C"):
        r.sample_cohort(np.random.default_rng(0), 8, 1, targeted=True)


def test_branch_runtime_moves_to_fresh_c_without_discarding_rng_or_granting_old_review():
    former = r.RobustCourse()
    former.level = 1
    former.record([[250, 220, 125, 0, 210] for _ in r.SPEEDS])
    state = dict(
        version=relay.EXECUTION,
        physical_restore=False,
        course=former.state_dict(),
        nominal_rng=np.random.default_rng(321).bit_generator.state,
    )
    env = object.__new__(IsaacRelay)
    env.hardening_enabled = True
    env.course = r.RobustCourse(targeted=True)
    env.rng = np.random.default_rng(3)
    env._frame_bank = None
    env._start_frame = object()
    env.initialize_from_training_state(state)
    assert state["course"]["level"] == 1 and state["course"]["batches"] == 1
    assert env.course.state_dict() == r.RobustCourse(targeted=True).state_dict()
    assert env.rng.bit_generator.state == state["nominal_rng"]
    assert env._start_frame is None
    # Actual same-run resume must retain new course evidence, not discard it.
    env.course.record([[250, 220, 125, 0, 210] for _ in r.SPEEDS])
    resumed = env.runtime_state()
    env.course = r.RobustCourse(targeted=True)
    env.load_runtime_state(resumed)
    assert env.course.state_dict() == resumed["course"]
    with pytest.raises(ValueError, match="course continuation"):
        env.load_runtime_state(state)


def test_targeted_penalizes_real_lateral_and_late_roll_but_keeps_process_and_failure_caps():
    ref = torch.zeros(2, dtype=torch.float64)
    live = torch.ones(2, dtype=torch.bool)
    air = r.HardeningProgress(ref, 2, 0.997)
    air.start(tick_packet(2, vz=0, normal=[90, 90]), ref, ref + 21.0)
    launch = relay_height.LaunchProgress(ref)
    leg = ref.new_zeros(2, 4)
    out = ref.clone()
    for ms in range(1, 851):
        grounded = ms <= 250 or ms >= 790
        vz = 0.0 if grounded else 1.8 if ms < 620 else -1.5
        clearance = 0 if grounded else 0.10
        packet = tick_packet(2, vz=vz, normal=[90, 90] if grounded else [0, 0], clearance=clearance)
        packet["COMv"][1, 0] = 0.5
        # First column is pitch, second is roll; near touchdown these are
        # identical magnitudes but only row 1 should pay targeted roll.
        packet["tilt"][0, 0] = math.radians(4)
        packet["tilt"][1, 1] = math.radians(4)
        v = air.tick(packet, ms, 850, live, ref + 10, ref, leg_q=leg, observed=live, launch=launch)
        if ms % 10 == 0:
            failed = (ms == 850) & live
            out.add_((0.997 ** (ms // 10 - 1)) * air.settle(v, live, failed))
    assert air.touch_lateral.tolist() == pytest.approx([0, 0.5])
    assert torch.rad2deg(air.touch_roll).tolist() == pytest.approx([0, 4], abs=1e-6)
    assert air.side_debit[0] == 0 and air.side_debit[1] > 0.9
    assert air.roll_debit[0] == 0 and 0.5 < air.roll_debit[1] <= 1
    assert (air.total_debit() <= r.PROCESS_DEBIT_LIMIT + 1e-6).all()
    assert air.robust_memory().shape == (2, 36)
    torch.testing.assert_close(out, ref - 20, rtol=0, atol=5e-12)


def test_targeted_height_keeps_nominal_credit_and_prefers_settled_timely_landing():
    ref = torch.zeros(4, dtype=torch.float64)
    air = r.HardeningProgress(ref, 2, 0.997)
    success = torch.tensor([True, True, True, False])
    mass = ref + 21.0
    air.total_mass.copy_(mass)
    air.rise[:] = 0.27
    air.whole[:] = 0.46
    air.landing_drop[:] = 0.27
    air.landing_down[:] = 1.6
    air.first_land_ms.copy_(torch.tensor([806, 866, 806, 806]))
    air.land_peak.copy_(39 * 9.81 * mass)
    air.land_peak[2] = 69.7 * 9.81 * mass[2]
    air.bounce[2] = 0.3
    handoff = tick_packet(len(ref), vz=0, normal=[90, 90])
    handoff["COMv"][2, 0] = 0.45
    handoff["tilt"][2, 1] = math.radians(4)
    previous = r.RobustProgress.terminal_reward(air, success, mass)
    reward = air.terminal_reward(success, mass, handoff=handoff, jump_ms=850)
    assert reward[0] == previous[0]  # nominal dual height and soft landing are untouched
    assert reward[0] - reward[1] == pytest.approx(0.45 * air.height_credit()[0].item())
    assert reward[2] < previous[2] - 16
    assert reward[3] == 0
    air.rise[0] += 0.01
    air.whole[0] += 0.01
    assert air.terminal_reward(success, mass, handoff=handoff, jump_ms=850)[0] > reward[0]


def test_touch_after_return_is_measured_without_reassigning_the_policy_clock():
    ref = torch.zeros(1)
    air = r.HardeningProgress(ref, 2, 0.997)
    air.taken[:] = True
    air.takeoff_ms[:] = 325
    packet = tick_packet(1, vz=-1.8, normal=[0, 0], clearance=0.10)
    air.return_flight(packet, 851, ref == 0, ref, ref.new_zeros(1, 4), lateral=ref + 0.13)
    assert not air.landed.item()
    packet = tick_packet(1, vz=-0.2, normal=[1000, 0])
    packet["tilt"][:, 1] = math.radians(-3)
    air.return_flight(packet, 866, ref == 0, ref, ref.new_zeros(1, 4), lateral=ref - 0.3)
    assert air.first_land_ms.item() == 866
    assert air.touch_lateral.item() == pytest.approx(0.3)
    assert torch.rad2deg(air.touch_roll).item() == pytest.approx(3)
    assert air.landing_down.item() == pytest.approx(1.8)


def test_v9_adapter_honors_inherited_warmup_in_the_new_run():
    course = r.RobustCourse(targeted=True)
    env = SimpleNamespace(course=course, record_optimized_rollout=lambda: None)
    verified = []
    context = SimpleNamespace(updates_used=1, verify_first_update=lambda: verified.append(True))
    adapter = RelayAdapter(None)
    adapter.job = job_for("targeted_v9_1")  # declares the original eight warmup updates
    adapter.env = env
    adapter._warmup = 0  # GenericPPOAdapter got all eight from the authenticated full state
    adapter.verified = False
    metrics = dict(actor_optimizer_steps=64, critic_optimizer_steps=64)
    adapter.after_update(context, 1, metrics)
    assert verified == [True]
    assert metrics["jump_relay_course"]["level"] == 2


def test_targeted_entry_telemetry_preserves_failed_rows_and_real_age_partitions():
    speed = torch.tensor([2.0, 2.0, 2.0, 1.0])
    air = r.HardeningProgress(speed, 2, 0.997)
    air.return_lateral[:] = torch.tensor([0.15, 0.25, 0.08, 0.06])
    air.first_land_ms[:] = torch.tensor([800, 858, 0, 810])
    air.landed[:] = torch.tensor([True, True, False, True])
    age = torch.tensor([30, 30, 0, 20])
    rows = r.targeted_entry_counts(
        speed,
        age,
        torch.tensor([1.1, 0.9, 1.0, 1.0]),
        torch.tensor([0.5, 0.8, 0.5, 0.5]),
        torch.tensor([0.85, 1.15, 1.0, 1.0]),
        torch.tensor([1.81, 1.79, 1.75, 1.0]),
        torch.tensor([True, True, False, True]),
        torch.tensor([True, False, False, True]),
        air,
    )
    assert rows["all"] == dict(
        attempted=3,
        entered=2,
        entry_ready=1,
        caught=1,
        return_lateral_le_0p15=1,
        touch_after_850ms=1,
    )
    assert rows["heavy_soft_30ms"]["entry_ready"] == 1
    assert rows["light_hard_30ms"]["touch_after_850ms"] == 1
    assert rows["age_0ms"]["entered"] == 0
