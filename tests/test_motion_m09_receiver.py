"""M09 progression, receiver clocks and finished-episode consumer."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_motion_production_integration import make_job
from test_motion_window_accounting import environment

from native_stand.artifacts.branch_initialization import (
    CONTINUED_COURSE,
    M09_CONTINUATION,
    require_allocated,
)
from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json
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


@pytest.mark.parametrize("change", [None, "checkpoint_gap", "reward", "repeat_source_run"])
def test_same_course_allocation_consumes_only_settled_credit(tmp_path, change):
    def ref(path, value):
        write_json(path, value)
        return dict(path=str(path), sha256=file_sha256(path))

    job, _ = make_job(tmp_path)
    old = tmp_path / "old"
    new = old if change == "repeat_source_run" else tmp_path / "new"
    _, course = configuration()
    cp = ref(old / "checkpoints/model_update_1000.pt", {"fixture": "complete"})
    update, used, historical, allocated = 1000, 1000, 2078, 7922
    if change == "checkpoint_gap":
        used += 1
    spent, left = historical + used, allocated - used
    error = "fixture rollout failure"
    job = replace(
        job,
        name=new.name,
        curriculum=replace(job.curriculum, version=rx.COURSE, stages=(course,)),
        initialization=replace(
            job.initialization, checkpoint=Path(cp["path"]), sha256=cp["sha256"]
        ),
        assets=dict(
            job.assets,
            branch_course=course,
            historical_online_updates=spent,
            original_online_limit=historical + allocated,
            new_independent_authorization=False,
            preparation_only=False,
        ),
        limits=replace(
            job.limits, smoke_updates=0, formal_updates=left, chain_wall_s=None, sample_limit=None
        ),
    )
    cfg = job.as_run_record()
    cfg["name"] = old.name
    cfg["assets"]["historical_online_updates"] = historical
    cfg["limits"]["formal_updates"] = allocated
    run = ref(old / "run.json", dict(run_id=old.name, config=cfg))
    state = ref(
        old / "state.json",
        dict(
            run_id=old.name,
            status="FAILED",
            stage="formal",
            failure=error,
            attempt_id="only",
            updates_used=used,
            latest_model=dict(checkpoint=cp["path"], sha256=cp["sha256"], update=update),
        ),
    )
    budget = ref(
        old / "budget.json",
        dict(
            authorized=True,
            limits=dict(smoke=0, formal=allocated),
            used=dict(smoke=0, formal=used),
            attempts={
                "only": dict(
                    stage="formal", status="FAILED", updates=used, reason=error, finished_unix_s=2
                )
            },
        ),
    )
    settlement = ref(
        tmp_path / "settlement.json",
        dict(
            state=state,
            budget=budget,
            consumed_total=spent,
            retired_remaining_updates=0,
        ),
    )
    row = dict(
        branch="motion",
        run_id=job.name,
        run_path=str(new),
        smoke_updates=0,
        formal_updates=left,
        source_sha256=cp["sha256"],
        output_contract_sha256=job.assets["output_contract_sha256"],
        execution_sha256=course["confirmation_execution_sha256"],
    )
    allocation = ref(
        tmp_path / "allocation.json",
        dict(
            version="selected_branch_shared_allocations_v1",
            settlement_sha256=settlement["sha256"],
            already_consumed_updates=spent,
            remaining_before_allocation=left,
            allocations=[row],
        ),
    )
    contract = job.assets["output_contract"]
    job.assets["branch_initialization"] = ref(
        tmp_path / "branch.json",
        dict(
            version=CONTINUED_COURSE,
            branch="motion",
            branch_updates=0,
            budget_status="MOTION_TRAINING",
            source=dict(cp, model_local_update=update, full_checkpoint=True),
            source_run=run,
            observed_state=state,
            observed_budget=budget,
            output_contract=dict(path=contract, sha256=file_sha256(contract)),
            center_binding=ref(tmp_path / "center.json", {}),
            source_model_online_updates=historical + update,
            authorization_spent_updates=spent,
            shared_remaining_updates=left,
            rolled_back_updates_not_refunded=True,
            preserve_course=True,
            target_course_sha256=json_digest(course),
            settlement=settlement,
            allocation=allocation,
            m09_transition={"version": M09_CONTINUATION},
        ),
    )
    if change == "reward":
        job = replace(job, reward=replace(job.reward, dt=0.02))
    if change:
        error = "no update gap" if change == "checkpoint_gap" else "full execution contract"
        with pytest.raises(ValueError, match=error):
            require_allocated(job)
    else:
        assert require_allocated(job) == row and row["formal_updates"] == 6922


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
