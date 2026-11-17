"""Bounded Jump summaries preserve raw-row decisions and failure denominators."""

import copy
import json
from dataclasses import asdict

from native_stand.simulation.jump_adapter import (
    BOUNDED_STATISTICS,
    accumulate_cohorts,
    consider,
)
from native_stand.tasks.jump.adaptive_course import CourseConfig

FROZEN_TEST_SCOPE = "PORTABLE"


def test_compacted_multi_cohort_windows_have_identical_candidate_ranks_to_raw_rows():
    rows = []
    for generation in range(3):
        for kind in ("ground_active_jump", "landing_only"):
            for i in range(160):
                rows.append(
                    dict(
                        id=len(rows) + 1,
                        request=dict(
                            plant_id="plant",
                            DR_id="nominal",
                            level=0,
                            generation=generation,
                            kind=kind,
                        ),
                        success=i % 11 != 0,
                        course_success=True,
                        fault=generation == 2 or i % 37 == 0,
                        balance_seconds=0.3 if i % 7 == 0 else 1.1,
                        balance_good_seconds=1.05 if i % 2 else 0.0,
                        jump_control_s=1.0,
                    )
                )
    config = asdict(CourseConfig())
    index = dict(candidates_by_objective={"active_jump": {}, "landing_only": {}, "balance": {}})
    reference = dict(update=100, checkpoint="fixture.pt", sha256="a" * 64)
    original = copy.deepcopy(rows)
    expected = consider(index, dict(rows=rows, selection=config), reference)
    accumulator = {}
    for offset in range(0, len(rows), 29):
        accumulator = json.loads(json.dumps(accumulator))
        accumulate_cohorts(accumulator, rows[offset : offset + 29])
    compact = dict(cohorts=accumulator, selection=config, statistics=BOUNDED_STATISTICS)
    actual = consider(index, compact, reference)
    for kind, pool in expected["candidates_by_objective"].items():
        assert pool.keys() == actual["candidates_by_objective"][kind].keys()
        for key, candidate in pool.items():
            assert candidate["rank"] == actual["candidates_by_objective"][kind][key]["rank"]
    assert rows == original
    assert len(json.dumps(compact)) < len(json.dumps(rows)) / 15
    assert all(len(group["examples"]) <= 3 for group in accumulator.values())
    assert sum(g["pools"]["ground_active_jump"]["episodes"] for g in accumulator.values()) == 480


def test_early_failed_episodes_and_generation_boundaries_cannot_be_hidden_by_compaction():
    config = asdict(CourseConfig(window_episodes=32))
    index = dict(candidates_by_objective={"active_jump": {}, "landing_only": {}, "balance": {}})
    rows = [
        dict(
            id=i + 1,
            request=dict(
                plant_id="plant",
                DR_id="nominal",
                level=0,
                generation=i // 16,
                kind="ground_active_jump",
            ),
            success=True,
            fault=False,
            balance_seconds=0.3,
            balance_good_seconds=0.3,
        )
        for i in range(32)
    ]
    acc = {}
    accumulate_cohorts(acc, rows)
    result = consider(
        index, dict(cohorts=acc, selection=config, statistics=BOUNDED_STATISTICS), dict(update=100)
    )
    assert not any(result["candidates_by_objective"].values())
    for row in rows:
        row["request"]["generation"] = 0
        row.update(success=False, fault=True)
    accumulate_cohorts(acc, rows)
    result = consider(
        index, dict(cohorts=acc, selection=config, statistics=BOUNDED_STATISTICS), dict(update=100)
    )
    assert not any(result["candidates_by_objective"].values())
    cohort = next(g for g in acc.values() if g["cohort"][-1] == 0)
    assert cohort["pools"]["ground_active_jump"]["episodes"] == 48
    assert cohort["pools"]["ground_active_jump"]["faults"] == 32
    assert cohort["pools"]["balance"]["episodes"] == 32
