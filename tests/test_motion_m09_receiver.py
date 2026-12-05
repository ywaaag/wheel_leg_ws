"""M09 progression, receiver clocks and finished-episode consumer."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
from test_motion_window_accounting import environment

from native_stand.artifacts.io import read_json
from native_stand.simulation.isaac.motion_unified_runtime import UnifiedRuntime
from native_stand.tasks.motion import complete_matrix as matrix
from native_stand.tasks.motion import drop_receive as rx
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.maneuver_statistics import RESPONSE_VERSION, episode_class
from native_stand.tasks.motion.split_course import SplitCourse
from native_stand.tasks.motion.unified_progress import Progress

FROZEN_TEST_SCOPE = "PORTABLE"


def configuration():
    root = Path(__file__).resolve().parents[1]
    old = read_json(root / "configs/jobs/motion050_core_maneuver_v10_actor_prepared.json")
    v10 = old["assets"]["branch_course"]
    v11 = deepcopy(v10)
    v11["version"] = rx.COURSE
    v11["initial_levels"]["drop_catch"] = 0
    v11["targets"]["drop_catch"] = rx.TARGETS
    return v10, v11


def test_receiver_stages_keep_low_speed_and_base_rehearsal():
    old, new = configuration()
    previous = SplitCourse(old["version"]).initial_state(old)
    legacy = SplitCourse(old["version"]).stage_config(0, 4096, state=previous)
    assert "receiver_drop_cases" not in legacy
    course = SplitCourse(new["version"])
    state = course.initial_state(new)
    baseline = [x for x in legacy["cohort_keys"] if not x[-1].startswith("focus_")]
    for level, future in enumerate((set(), {3.0}, {3.0}, {3.0, 3.6}, {3.0, 3.6})):
        state["levels"]["drop_catch"] = level
        stage = course.stage_config(0, 4096, state=state)
        assert baseline == [x for x in stage["cohort_keys"] if not x[-1].startswith("focus_")]
        assert len(stage["sampling_slots"]) == 4096
        selected = [
            (v[0], case[0], case[1], profile, count)
            for v, case, profile, count in zip(
                stage["commands"],
                stage["receiver_drop_cases"],
                stage["identified_profiles"],
                stage["slot_counts"],
                strict=True,
            )
            if case is not None
        ]
        assert {v for v, *_ in selected} == {2.0, 2.5} | future
        assert {(v, cm, profile) for v, cm, _a, profile, _s in selected if v <= 2.5} == {
            (v, cm, p) for v in (2.0, 2.5) for cm in (20, 25, 30) for p in (-1, 0)
        }
        if level in (1, 3):
            speed = {1: 3.0, 3: 3.6}[level]
            assert {(cm, a) for v, cm, a, *_ in selected if v == speed} == {
                (20, a) for a in range(5)
            }
        assert min(n * (6400 // u.SHORT_STEPS) for *_, n in selected) >= new["minimum_ended"]


def test_receiver_millisecond_window_rejects_guide_hit_late_drift_and_truncation():
    n = 5
    w = rx.Window(n, "cpu")
    ids = torch.arange(n)
    w.reset(ids, 0)
    contact = torch.full((n,), 100)
    loaded = torch.full((n, 2), 40.0)
    tilt = torch.zeros(n, 2)
    omega = torch.zeros(n, 3)
    v = torch.tensor([[0.0, 2.0, 0.0]] * n)
    height = torch.full((n,), 0.34)
    command = v[:, 1]
    guide = torch.zeros(n, dtype=torch.bool)
    flags = guide.clone()
    for tick in range(1, 1801):
        guide[1] = tick == 35
        if tick > 1300:
            v[2, 0] = 0.38
        # Missing ticks cannot pass even when every observed sample is good.
        active = ids[:-1] if tick > 1797 else ids
        args = [
            x[active]
            for x in (contact, loaded, tilt, omega, v, height, command, guide, flags, flags)
        ]
        w.record(active, tick, *args)
        if tick == 1500:
            w.record(active, tick, *args)
    passed, evidence = w.outcomes(ids, early_pass=torch.tensor([True, True, True, False, True]))
    assert passed.tolist() == [True, False, False, False, False]
    assert evidence[:, rx.METRICS.index("guide_hit")].tolist() == [False, True, False, False, False]
    assert evidence[:, rx.METRICS.index("side_pass")].tolist() == [True, True, False, True, False]
    assert w.samples.tolist() == [800, 800, 800, 800, 797]
    w.reset(torch.tensor([1, 2]), 1800)
    assert w.samples.tolist() == [800, 0, 0, 800, 797]
    assert not w.guide.any()


def test_receiver_pass_is_consumed_by_actual_episode_export():
    e = environment()
    e.stage_spec.update(
        command_program_version=matrix.MANEUVER_PROGRAM,
        outcome_scoring_version=rx.SCORING,
        commands=[[2.0, 0.0]] * 2,
        maneuver_tasks=["drop_catch"] * 2,
        sampling_slots=[0, 1],
        terrain_families=["flat"] * 2,
        unified_levels=[0, 0],
        receiver_drop_cases=[[20, 0], [20, 0]],
    )
    e.student_actor_valid[:] = True
    e.standing_snapshot = torch.zeros(2, 10)
    e.target_xy = torch.tensor([[2.0, 0.0]] * 2)
    e.motion_action_command[:, 0] = 2.0
    e.motion_timing = SimpleNamespace(tick=3000, dr=SimpleNamespace(profiles=torch.tensor([-1, 0])))
    off = torch.zeros(2, dtype=torch.bool)
    rt = UnifiedRuntime.__new__(UnifiedRuntime)
    rt.env = e
    rt.outcome = rt.maneuver = rt.progressive = True
    rt.height_turn = None
    rt.axis = torch.full((2,), u.DROP)
    rt.relaxed_retention = off
    rt.dynamic_kind = torch.zeros(2, dtype=torch.long)
    rt.progress = Progress(
        2, device="cpu", progressive=True, outcome=True, zero_speed=True, maneuver=True
    )
    rt.progress.touch_ms[:] = 100
    rt.progress.settle_ms[:] = 700
    rt.matrix = SimpleNamespace(
        push_ids=torch.empty(0, dtype=torch.long),
        push_end=660,
        push_mask=off,
        push_time=torch.zeros(2),
        native_hit=off,
        road_body_hit=off,
        road_contact_invalid=off,
        curb_pass=off,
    )
    rt.receiver_rows = ~off
    rt.receiver_window = rx.Window(2, "cpu")
    rt.receiver_window.samples[:] = 800
    rt.receiver_window.good[:] = torch.tensor([800, 450])
    rt.receiver_window.side[:] = torch.tensor([800, 450])
    rt.receiver_window.dual[:] = 800
    rt.receiver_window.last_good[:] = torch.tensor([True, False])
    rt.receiver_window.last_side[:] = rt.receiver_window.last_good
    e.motion_unified = rt
    episodes = episode_class(object, version=RESPONSE_VERSION)(e)
    episodes.n[:] = 299
    episodes.observe_final((off, ~off))
    rows = episodes.export(100)["rows"]
    assert [r["pass_fraction"] for r in rows] == [1.0, 0.0]
    assert [r["receiver"]["early_pass"] for r in rows] == [1, 1]
    assert [r["receiver"]["side_pass"] for r in rows] == [1, 0]
