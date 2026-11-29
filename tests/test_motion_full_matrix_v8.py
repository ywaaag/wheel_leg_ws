"""The full Motion recipe through the normal course and authored contact scene."""

import copy
import math
from pathlib import Path

import pytest
import torch
from test_motion_unified_v3 import _v3_course_cfg

from native_stand.artifacts.io import read_json
from native_stand.simulation.isaac.motion_matrix_scene import Surface, mesh
from native_stand.simulation.terrain_surface import TriangleRoads
from native_stand.tasks.motion import complete_matrix as m
from native_stand.tasks.motion import downhill as d
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.split_course import SplitCourse

FROZEN_TEST_SCOPE = "PORTABLE"


def config():
    cfg = _v3_course_cfg()
    for stem in ("downhill_v4", "downhill_matrix_v5", "progressive_downhill_v6", "full_matrix_v8"):
        path = Path(__file__).resolve().parents[1] / f"configs/jobs/motion050_{stem}_overrides.json"
        for key, value in read_json(path)["assets"]["branch_course"].items():
            if isinstance(value, dict):
                cfg.setdefault(key, {}).update(value)
            else:
                cfg[key] = value
    cfg["initial_levels"] = dict.fromkeys(cfg["targets"], 0)
    return cfg


def test_full_matrix_coverage_base_and_every_focus_child_at_each_level():
    cfg = config()
    course = SplitCourse(m.COURSE)
    maxima = {a: len(levels) - 1 for a, levels in cfg["targets"].items()}
    assert len(maxima) == 13  # 12 focus families; the two spin signs progress independently.
    for key in maxima:
        for level in range(maxima[key] + 1):
            base = copy.deepcopy(cfg)
            base["initial_levels"] = {**maxima, key: level}
            state = course.initial_state(base)
            stage = course.stage_config(0, 2048, state=state)
            for i, row in enumerate(course.task_rows(state, 2048)):
                axis = row["axis"]
                horizon = 3000
                if axis in u.AXES[:3]:
                    horizon = u.SHORT_STEPS
                elif axis in (
                    m.SLOPE,
                    *m.SPIN,
                    "straight_micro_yaw",
                    "multi_height",
                    "rough_h1",
                    "dynamic_speed",
                ):
                    horizon = 1500
                elif axis == m.CURB:
                    horizon = m.CURB_STEPS
                elif axis == d.AXIS:
                    horizon = d.episode_steps(
                        stage["downhill_risers"][i],
                        row["descent_start_tread"],
                        row["target"][0],
                        outcome=True,
                    )
                assert row["count"] * (6400 // horizon) >= 20, (key, level, row)
    stage = course.stage_config(0, 2048, state=state)
    assert set(stage["terrain_families"]) >= set(m.FAMILIES)
    assert {
        row[1]
        for row, a in zip(stage["commands"], stage["maneuver_tasks"], strict=True)
        if a in m.SPIN
    } == {-15, 15}


def test_spin_signs_depend_on_both_base_and_actual_micro_cohort_in_normal_course():
    cfg = config()
    course = SplitCourse(m.COURSE)
    state = course.initial_state(cfg)
    stage = course.stage_config(0, 2048, state=state)

    def window(bad_micro, failing_negative, gen):
        rows = []
        for key, axis, purpose, slots in zip(
            stage["cohort_keys"],
            stage["maneuver_tasks"],
            stage["cohort_purposes"],
            stage["slot_counts"],
            strict=True,
        ):
            good = not (bad_micro and axis == "straight_micro_yaw") and not (
                failing_negative and axis == m.SPIN[0]
            )
            rows.append(
                dict(
                    key=key,
                    axis=axis,
                    purpose=purpose,
                    profile=key[3 + 1],
                    slot_count=slots,
                    ended_episodes=20,
                    completed_episodes=20,
                    pass_fraction=float(good),
                )
            )
        return dict(
            rows=rows,
            stage_revision=state["stage"],
            version="motion48_response_checked_physical_statistics_v2",
            through_update=gen,
        )

    for k in (0, 1):
        assert not course.promotion_allowed(
            m.SPIN[k], state, {"status": "FAILED"}, window(False, False, 100)["rows"]
        )
        assert not course.promotion_allowed(
            m.SPIN[k], state, {"status": "PASSED"}, window(True, False, 100)["rows"]
        )
        assert course.promotion_allowed(
            m.SPIN[k], state, {"status": "PASSED"}, window(False, False, 100)["rows"]
        )


@pytest.mark.parametrize("family", m.FAMILIES)
def test_matrix_mesh_is_watertight_and_query_uses_the_top_triangles(family):
    vertices, triangles = mesh(family, 20 if family in m.FAMILIES[:2] else 0)
    vertices = torch.tensor(vertices)
    faces = vertices[torch.tensor(triangles).reshape(-1, 3)]
    normals = torch.linalg.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    assert (normals.norm(dim=-1) > 1e-8).all()
    origins = torch.zeros(1, 3)
    base = TriangleRoads(
        torch.zeros(1, 2, 2),
        origins,
        torch.tensor([[0.0, 0.0, 1.0]]),
        torch.zeros(1, dtype=torch.long),
        cell=1.0,
        length=1.0,
        width=1.0,
        repetitions=1,
        spawn_x=0.0,
    )
    s = Surface(
        base,
        origins,
        torch.tensor([m.FAMILIES.index(family) + 1]),
        torch.tensor([20 if family in m.FAMILIES[:2] else 0]),
    )
    centroids = faces[normals[:, 2] > 0].mean(1)
    x = centroids[None, :, :2]
    height, gradient = s.sample(x)
    torch.testing.assert_close(height[0], centroids[:, 2], atol=2e-6, rtol=0)
    if family == "grade":
        torch.testing.assert_close(
            gradient[0, :, 1], torch.full_like(height[0], math.tan(math.radians(20)))
        )
    elif family == "single_side":
        assert float(gradient.norm(dim=-1).max()) <= math.tan(math.radians(20)) + 1e-6
        # Neither the ramp nor its flat approach uses the earlier long slivers.
        top = faces[normals[:, 2] > 0, :, :2]
        assert (
            float((top - top.roll(1, dims=1)).norm(dim=-1).max())
            <= math.sqrt(2) * m.SINGLE_SIDE_MAX_CELL_M + 1e-5
        )
