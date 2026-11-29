"""Actual v7 course, contact outcome, segmented tracking and brake regressions."""

import copy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from test_motion_unified_v3 import _v3_course_cfg
from test_motion_window_accounting import environment

from native_stand.artifacts.io import read_json
from native_stand.tasks.motion import downhill as d
from native_stand.tasks.motion import dynamic_response
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.maneuver_statistics import RESPONSE_VERSION, episode_class
from native_stand.tasks.motion.split_course import SplitCourse
from native_stand.tasks.motion.unified_progress import Progress as UnifiedProgress

FROZEN_TEST_SCOPE = "PORTABLE"


def test_v7_recipe_has_measured_coverage_for_every_focus_child():
    cfg = _v3_course_cfg()
    root = Path(__file__).resolve().parents[1] / "configs/jobs"
    for name in (
        "motion050_downhill_v4",
        "motion050_downhill_matrix_v5",
        "motion050_progressive_downhill_v6",
        "motion050_runout_downhill_v7",
    ):
        raw = read_json(root / f"{name}_overrides.json")
        for key, value in raw["assets"]["branch_course"].items():
            if isinstance(value, dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    assert raw["reward"]["fields"]["downhill"] == d.reward_configuration(outcome=True)
    assert raw["reward"]["fields"]["outcome_scoring"] == u.outcome_scoring_configuration()
    cfg["review_every_updates"] = 100
    course = SplitCourse(u.OUTCOME_COURSE)
    for level, (count, speed) in enumerate(d.OUTCOME_STAGES):
        current = copy.deepcopy(cfg)
        current["initial_levels"][d.AXIS] = level
        state = course.initial_state(current)
        stage = course.stage_config(0, 2048, state=state)
        for slots, axis, purpose, command, risers, start in zip(
            stage["slot_counts"],
            stage["maneuver_tasks"],
            stage["cohort_purposes"],
            stage["commands"],
            stage["downhill_risers"],
            stage["downhill_start_treads"],
            strict=True,
        ):
            if not purpose.startswith("focus_"):
                continue
            horizon = 3000
            if axis in u.AXES[:3]:
                horizon = u.SHORT_STEPS
            if axis in ("straight_micro_yaw", "multi_height", "dynamic_speed"):
                horizon = 1500
            if axis == d.AXIS:
                assert (risers, command[0]) == (count, speed)
                horizon = d.episode_steps(risers, start, speed)
            # Start all slots with fresh episodes; even that worst-case
            # integer rounding leaves margin above the 16-episode threshold.
            observed = slots * (100 * 64 // horizon)
            assert observed >= 20 > cfg["minimum_ended"], (purpose, observed)


def test_v7_skip_counts_only_as_diagnostic_and_real_runout_support_is_required():
    p = d.Progress(
        torch.full((4,), 3),
        speed=torch.full((4,), 2.0),
        start_tread=torch.zeros(4, dtype=torch.long),
        outcome=True,
    )
    ids = torch.arange(4)
    zeros = torch.zeros(4)
    no_fault = zeros.bool()
    weight = zeros + 100
    p.reset(ids, 0, zeros - 0.5)

    def sample(tick, tread, y, *, vz=0.0, at_runout=False):
        loads = torch.zeros(4, 2, 11)
        if tread is not None:
            loads[:, :, tread] = 60
        runout = torch.zeros(4, 2)
        if at_runout:
            runout[[0, 2, 3], :] = 60
            runout[1, 0] = 60  # second wheel still on final tread, outside runout
        body = zeros.clone()
        if tick == 280:
            body[2] = 3
        p.native(
            tick,
            loads=loads,
            runout_load=runout,
            body=body,
            guide=zeros,
            invalid=no_fault,
            base_y=zeros + y,
            wheel_y=torch.full((4, 2), float(y)),
            vz=zeros + vz,
            weight=weight,
            base_z=zeros + 0.34 - (tread or 0) * d.RISE_M,
        )
        if tick % 10 == 0:
            speed = torch.tensor([2.0, 2.0, 2.0, 2.55])
            p.observe(
                tick,
                position=zeros + y,
                speed=speed,
                lateral=zeros,
                height=zeros + 0.34,
                posture=torch.zeros(4, 10),
                valid=~no_fault,
                weight=weight,
            )

    sample(1, 0, -0.01)
    for tick in range(2, 322):
        sample(tick, None, min(0.95, (tick - 2) * 0.00205), vz=-1.2)
    assert p.air.tolist() == [True, True, False, True]
    for tick in range(322, 680):
        sample(tick, 3, 0.95)
    assert p.confirmed.tolist() == [1, 1, 0, 1]
    assert p.skipped.tolist() == [True, True, False, True]
    assert not (p.final_tick >= 0).any()  # root beyond runout marker is insufficient
    # Provide sufficient final support for some rows; overspeed and body
    # contact still disqualify them. A deliberately late row is tested below.
    for tick in range(680, 1190):
        sample(tick, 3, 1.06, at_runout=True)
    passed, packed = p.summary(ids, terminated=no_fault)
    assert passed.tolist() == [True, False, False, False]
    row = d.report(1, packed[0].tolist(), 3, speed=2.0, start_tread=0, outcome=True)
    assert row["supported_episodes_per_tread"] == [0, 0, 1] and row["reached_runout_episodes"] == 1
    assert row["runout_double_support_episodes"] == 1 and row["mean_max_fall_risers"] == 3
    assert row["speed_tolerance_mps"] == 0.4
    p.final_touch_tick[0] -= 300
    assert not p.summary(ids, terminated=no_fault)[0].any()


def test_v7_air_grace_follows_actual_lip_once_and_speed_shaping_is_two_sided():
    p = d.Progress(
        torch.full((3,), 3),
        speed=torch.full((3,), 2.0),
        start_tread=torch.zeros(3, dtype=torch.long),
        outcome=True,
    )
    ones = torch.ones(3)
    z = ones * 0
    contacts = torch.zeros(3, 2, 11)

    def sample(tick, y, vy, load):
        p.native(
            tick,
            loads=load,
            runout_load=torch.zeros(3, 2),
            body=z,
            guide=z,
            invalid=z.bool(),
            base_y=y,
            wheel_y=y[:, None].expand(-1, 2),
            vz=vy,
            weight=ones * 100,
            base_z=z + 0.34,
        )

    p.reset(torch.arange(3), 0, z - 0.1)
    contacts[:, :, 0] = 50
    sample(1, z - 0.01, z, contacts)
    contacts.zero_()
    # One row starts with upward motion; it cannot request extra air time.
    sample(2, z + 0.02, torch.tensor([-1.0, -1.0, 0.1]), contacts)
    for tick in range(3, 312):
        sample(tick, z + 0.05, torch.tensor([-1.0, -1.0, 0.10 if tick < 27 else -1.0]), contacts)
    assert p.air.tolist() == [True, True, False]
    args = dict(vz=z, angular=torch.zeros(3, 2), leg_length=z + 0.25, weight=z + 100)
    p.lip_leaving[:] = True
    r, _ = p.reward_terms(**args, vx=torch.tensor([2.0, 1.4, 2.6]))
    assert float(r[0]) > float(r[1]) and float(r[1]) == pytest.approx(float(r[2]))
    for tick in range(312, 503):
        sample(tick, z + 0.05, z - 1, contacts)
    assert not p.air.any() and p.long_air.all()


def test_v7_dynamic_uses_segment_plateaus_and_still_grades_ramp_and_slow_braking():
    n = 5
    data = dynamic_response.DynamicResponse(n, device="cpu")
    kind = torch.tensor([0, 2, 1, 0, 0])
    target = torch.full((n,), 2.0)
    targets = torch.stack((target, torch.zeros(n)), -1)
    ids = torch.arange(n)
    valid = torch.ones(n, dtype=torch.bool)
    for tick in range(1500):
        t = torch.full((n,), tick)
        command = u.dynamic_speed(t.float() / 100, targets, kind)
        elapsed = torch.tensor([45, 45, 0, 130, 45])
        physical_age = (t - elapsed).clamp_min(0).float() / 100
        actual = u.dynamic_speed(physical_age, targets, kind)
        actual[:2] += 0.25  # amplitude tolerance .30 even on zero plateau
        actual[2] += 0.38 if abs(float(command[2])) < 1 else 0.28
        if tick >= 1060:
            actual[4] += 0.45  # persistent reverse braking overshoot
        data.observe(ticks=t, kind=kind, target=target, command=command, actual=actual, valid=valid)
    coverage, passes, stats = data.summary(ids, kind=kind, target=target)
    assert coverage.all() and passes.tolist() == [True, True, False, False, False]
    phases = dynamic_response.report(1, stats[1].tolist(), "burst", 2.0)["phases"]
    assert all(r["mean_response_s"] is not None for r in phases)
    assert phases[0]["speed_MAE_mps"] == pytest.approx(0.25)
    data.reset(torch.tensor([1]))
    assert not data.count[1].any() and data.count[0].all()


def test_v7_relay_brake_ignores_one_jitter_but_not_drift_or_long_brake():
    p = UnifiedProgress(5, device="cpu", progressive=True, outcome=True)
    ids = torch.arange(5)
    zeros = torch.zeros(5)
    p.brake_tick[:] = torch.tensor([79, 79, 79, 79, 81])
    p.travel[:] = torch.tensor([0.14, 0.14, 0.14, 0.151, 0.14])
    axis = torch.full((5,), u.BRAKE)
    for tick in range(251, 301):
        vx = torch.tensor(
            [0.12 if tick == 270 else 0.01, 0.051, 0.04 if tick < 291 else 0.10, 0.01, 0.01]
        )
        p.observe(
            tick=10 * tick,
            step=torch.full((5,), tick),
            axis=axis,
            command=torch.tensor([[0.0, 0.0, 0.25]] * 5),
            target=torch.zeros(5, 2),
            goals=zeros + 0.25,
            valid=~zeros.bool(),
            ended_bad=zeros.bool(),
            score_window=~zeros.bool(),
            posture=torch.zeros(5, 10),
            height=zeros + 0.25,
            clearance=zeros + 0.1,
            linear=torch.stack((vx, zeros), -1),
            yaw_rate=zeros,
            position=zeros,
            weight=zeros + 100,
            load=torch.full((5, 2), 60.0),
        )
    passes, _, _ = p.summary(
        ids, axis, zeros + 50, torch.zeros(5, 2), zeros.bool(), is_dr=zeros.bool()
    )
    assert p.tail_good.tolist() == [49, 50, 40, 50, 50]
    assert passes.tolist() == [True, False, False, False, False]


def test_v7_rough_consumer_does_not_copy_flat_support_and_height_requirements():
    env = environment()
    env.stage_spec.update(
        command_program_version=u.OUTCOME_PROGRAM,
        commands=[[0.8, 0], [0.8, 0]],
        cohort_purposes=["focus_rough_h1_0_cobbles_-1", "flat_compare"],
        maneuver_tasks=["rough_h1", "standing"],
        unified_levels=[0, 0],
    )
    env.student_actor_valid[:] = True
    env.standing_snapshot = torch.zeros(2, 10)
    env.motion_action_command[:, 0] = 0.8
    env.recovery_snapshot[:, 6:8] = torch.tensor([0.37, 0.8])
    env.target_xy = env.motion_action_command[:, :2]
    env.motion_timing = NS(dr=NS(profiles=torch.tensor([-1, 0])))
    z = torch.zeros(2, dtype=torch.bool)
    progress = UnifiedProgress(2, device="cpu", progressive=True, outcome=True)
    env.motion_unified = NS(
        axis=torch.tensor([u.ROUGH, 0]),
        dynamic_kind=torch.zeros(2, dtype=torch.long),
        progress=progress,
        downhill=NS(
            outcomes=lambda ids, *_: (
                z,
                z,
                torch.zeros(len(ids), len(d.METRICS + d.PROGRESSIVE_METRICS + d.OUTCOME_METRICS)),
            )
        ),
        modes=lambda c: u.modes(
            c,
            torch.tensor([u.ROUGH, 0]),
            asymmetric=z,
            is_flat=torch.tensor([False, True]),
            progressive=True,
        ),
    )
    stats = episode_class(object, version=RESPONSE_VERSION)(env)
    stats.n[:] = 2999
    stats.hold[:] = 2000
    stats.sums[:, 0] = 0.65 * stats.hold
    stats.sums[:, 3] = 0.03 * stats.hold
    stats.longest_loss[:] = 40
    stats.observe_final((z, ~z))
    report = stats.export(100)
    assert [r["completed_episodes"] for r in report["rows"]] == [1, 1]
    assert [r["pass_fraction"] for r in report["rows"]] == [1.0, 0.0]
