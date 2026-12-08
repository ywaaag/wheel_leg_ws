"""Versioned zero-speed gates through the actual independent and PPO scorers."""

import json
from pathlib import Path

import pytest
import torch
from test_motion_capability_acceptance import flat_trace

from native_stand.tasks.motion import capability_matrix, complete_matrix
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.dynamic_response import DynamicResponse
from native_stand.tasks.motion.replication_metrics import summarize
from native_stand.tasks.motion.split_course import SplitCourse
from native_stand.tasks.motion.unified_progress import Progress

FROZEN_TEST_SCOPE = "PORTABLE"


def test_v9_independent_stand_checks_scored_peak_and_preserves_old_acceptance():
    trace, case, gates = flat_trace()
    c = case["capability"]
    c.update(mode="stand", ability="M01")
    c["limits"].update(vx_mae_mps=0.08, vx_fraction=0)
    trace["command"][:, 0] = 0
    trace["vx"][:] = 0.10
    assert not summarize(trace, case, None, gates)["capability"]["passed"]
    c.update(version=capability_matrix.ZERO_SPEED_VERSION)
    c["limits"].update(vx_mae_mps=0.30, speed_peak_mps=0.30)
    capability_matrix.validate(c)
    assert not summarize(trace, case, None, gates)["capability"]["checks"][
        "world_velocity_evidence"
    ]
    trace["vx_world"] = trace["vx"].copy()
    trace["vy_world"] = trace["vy"].copy()
    assert summarize(trace, case, None, gates)["capability"]["passed"]
    trace["vx"][4500] = -0.31
    trace["vx_world"][4500] = -0.31
    s = summarize(trace, case, None, gates)["capability"]
    assert s["checks"]["vx_mae_mps"] and not s["checks"]["speed_peak_mps"]


def test_v9_brake_and_drop_keep_distance_pose_and_contact():
    z = torch.zeros(5)
    p = Progress(5, device="cpu", progressive=True, outcome=True, zero_speed=True)
    p.reset(torch.arange(5), 0, z)
    axis = torch.tensor([u.BRAKE, u.BRAKE, u.BRAKE, u.LAUNCH, u.DROP])
    goals = torch.tensor([0.25] * 4 + [0.34])
    flags = z.bool()
    p.touch_ms[-1] = 0
    for step in range(1, 301):
        vx = z + 0.20
        if step == 270:
            vx[1] = 0.31
        p.observe(
            tick=step * 10,
            step=torch.full((5,), step),
            axis=axis,
            command=torch.stack((z, z, goals), -1),
            target=torch.zeros((5, 2)),
            goals=goals,
            valid=~flags,
            ended_bad=flags,
            score_window=~flags,
            posture=torch.zeros((5, 10)),
            height=goals,
            clearance=z + 0.01,
            linear=torch.stack((vx, z), -1),
            yaw_rate=z,
            position=torch.tensor([0.05, 0.05, 0.151, 0, 0]) * (step / 300),
            weight=z + 100,
            load=torch.full((5, 2), 60.0),
        )
    good, _, _ = p.summary(torch.arange(5), axis, z + 50, torch.zeros((5, 2)), flags, is_dr=flags)
    assert good.tolist() == [True, False, False, False, True]
    assert p.rise_tick[3] == -1  # Launch interlock retains its stricter physical criterion.


def test_v9_dynamic_stop_rejects_a_peak_after_grace():
    a = DynamicResponse(2, device="cpu", zero_speed=True)
    old = DynamicResponse(2, device="cpu")
    kind = torch.zeros(2, dtype=torch.long)
    speed = torch.full((2,), 2.0)
    valid = torch.ones(2, dtype=torch.bool)
    targets = torch.stack((speed, torch.zeros_like(speed)), -1)
    for tick in range(1300):
        time = torch.full((2,), tick)
        command = u.dynamic_speed(time / 100, targets, kind)
        vx = torch.where(command != 0, command, 0.25)
        if tick == 660:
            vx[1] = 0.31
        for scorer in (a, old):
            scorer.observe(
                ticks=time,
                kind=kind,
                target=speed,
                command=command,
                actual=vx,
                posture=torch.zeros((2, 10)),
                valid=valid,
            )
    assert a.summary(torch.arange(2), kind=kind, target=speed)[2].tolist() == [True, False]
    assert not old.summary(torch.arange(2), kind=kind, target=speed)[2].any()


def test_prepared_no_curb_course_reaches_declared_endpoints_with_feasible_slot_coverage():
    path = (
        Path(__file__).resolve().parents[1]
        / "configs/jobs/motion050_full_matrix_v9_actor_prepared.json"
    )
    raw = json.loads(path.read_text())
    spec = raw["assets"]["branch_course"]
    assert spec == raw["curriculum"]["stages"][0]
    assert raw["limits"]["smoke_updates"] == raw["limits"]["formal_updates"] == 0
    assert raw["initialization"]["mode"] == "actor_only"
    assert complete_matrix.CURB not in spec["targets"]
    course = SplitCourse(complete_matrix.ZERO_COURSE)
    state = course.initial_state(spec)
    envs = raw["runtime"]["envs"]
    assert state["stage"] == 0
    for update in range(100, 1100, 100):
        layout = course.stage_config(state["stage"], envs, state=state)
        rows = [
            dict(
                key=k,
                purpose=k[-1],
                profile=k[4],
                axis=layout["maneuver_tasks"][i],
                slot_count=layout["slot_counts"][i],
                ended_episodes=34,
                completed_episodes=34,
                pass_fraction=1.0,
            )
            for i, k in enumerate(layout["cohort_keys"])
        ]
        ticks_per_window = spec["review_every_updates"] * raw["runtime"]["steps_per_env"]
        for row in rows:
            if row["slot_count"]:
                axis = u.axis_id(row["axis"])
                duration = u.SHORT_STEPS if axis in (u.BRAKE, u.LAUNCH, u.DROP) else 3000
                assert (
                    row["slot_count"] * (ticks_per_window // duration) >= spec["minimum_ended"]
                ), row
        state, decision = course.advance(
            state,
            dict(
                version="motion48_response_checked_physical_statistics_v2",
                stage_revision=state["stage"],
                rows=rows,
            ),
            update,
            envs=envs,
        )
        assert decision["retention_gate"]["status"] == "PASSED"
    for axis, expected in (
        ("downhill020", 3),
        ("slope_ramp", 3),
        ("level_turn", 4),
        ("high_spin_positive", 5),
        ("high_spin_negative", 5),
    ):
        assert state["levels"][axis] == pytest.approx(expected)


def test_v9_low_stand_window_keeps_failed_subgates_per_physical_slot():
    from types import SimpleNamespace

    from test_motion_window_accounting import environment

    from native_stand.tasks.motion import downhill
    from native_stand.tasks.motion.maneuver_statistics import RESPONSE_VERSION, episode_class

    e = environment()
    e.stage_spec.update(
        command_program_version=complete_matrix.ZERO_PROGRAM,
        cohort_keys=[[0, 0, 0.34, 0.25, -1, "anchor_low_stand025_-1"]],
        commands=[[0, 0]],
        goal_heights_m=[0.25],
        cohort_purposes=["anchor_low_stand025_-1"],
        identified_profiles=[-1],
        maneuver_tasks=["low_stand025"],
        slot_counts=[2],
        sampling_slots=[0, 0],
    )
    e.command_index.zero_()
    e.student_actor_valid[:] = True
    e.standing_snapshot = torch.zeros(2, 10)
    e.motion_action_command[:, 2] = e.maneuver_goal_height[:] = e.recovery_snapshot[:, 6] = 0.25
    e.target_xy = e.motion_action_command[:, :2]
    e.motion_timing = SimpleNamespace(dr=SimpleNamespace(profiles=torch.full((2,), -1)))
    z = torch.zeros(2, dtype=torch.bool)
    axis = torch.zeros(2, dtype=torch.long)
    p = Progress(2, device="cpu", progressive=True, outcome=True, zero_speed=True)
    e.motion_unified = SimpleNamespace(
        axis=axis,
        dynamic_kind=torch.zeros(1, dtype=torch.long),
        progress=p,
        matrix=SimpleNamespace(
            push_ids=torch.zeros(0, dtype=torch.long),
            push_time=torch.zeros(2),
            curb_pass=z,
            native_hit=z,
        ),
        downhill=SimpleNamespace(
            outcomes=lambda *_: (
                z,
                z,
                torch.zeros(
                    2,
                    len(downhill.METRICS + downhill.PROGRESSIVE_METRICS + downhill.OUTCOME_METRICS),
                ),
            )
        ),
        modes=lambda c: u.modes(c, axis, asymmetric=z, is_flat=~z, progressive=True),
    )
    s = episode_class(object, version=RESPONSE_VERSION)(e)
    s.n[:] = 2999
    s.hold[:] = 1999
    s.sums[:, 0] = torch.tensor([1999, 1850])
    s.sums[1, 8] = 1999 * 0.31**2
    s.observe_final((z, ~z))
    saved = s.completed_state()
    s2 = episode_class(object, version=RESPONSE_VERSION)(e)
    s2.restore_completed(saved)
    out = s2.export(100)
    a, b = out["low_stand_nominal_slots"]
    assert a["slot"] == 0 and a["ended"] == 1 and a["failed_final_score"] == 0
    assert b["slot"] == 1 and b["ended"] == 1 and b["failed_final_score"] == 1
    assert b["failed_support"] == b["failed_hf_rms"] == 1
    assert b["failed_full"] == b["failed_height_mae"] == 0
    assert not s2.low_stand_window.any()
