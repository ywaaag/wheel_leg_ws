"""The full Motion recipe through the normal course and authored contact scene."""

import copy
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_motion_unified_v3 import _v3_course_cfg

from native_stand.artifacts.branch_initialization import (
    ALLOCATED_COURSE,
    CONTINUED_COURSE,
    FULL_MATRIX_TRANSITION,
    RUNOUT_TRANSITION,
    require_allocated,
)
from native_stand.artifacts.io import file_sha256, read_json, write_json
from native_stand.experiments.config import load_job_config
from native_stand.simulation.isaac.contact_materials import (
    rigid_material_grid,
    write_verified_rigid,
)
from native_stand.simulation.isaac.motion_matrix_runtime import (
    configure_grade_wheel_contact,
    cylinder_plane_gaps,
)
from native_stand.simulation.isaac.motion_matrix_scene import Surface, curb_solid, mesh
from native_stand.simulation.isaac.motion_matrix_witness import (
    classify_witness,
    clearance_bound,
    curb_clearance_bound,
    single_side_top,
)
from native_stand.simulation.isaac.motion_unified_assets import validate_grade_contact_continuation
from native_stand.simulation.terrain_surface import TriangleRoads
from native_stand.tasks.motion import complete_matrix as m
from native_stand.tasks.motion import downhill as d
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.split_course import SplitCourse

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize("family", m.FAMILIES[2:])
def test_curb_wheel_clearance_checks_round_edge_real_face_contact_and_departed_threshold(family):
    # Identical wheel geometry on both sides. The first case overlaps the
    # obstacle's bounding box on every axis but clears its finite round corner.
    center = torch.tensor(
        [
            [0.2, -0.052, 0.085],
            [0.2, -0.038, 0.065],
            [0.2, 0.025, 0.098],
            [0.2, 0.12, 0.060],
            [0.2, -0.50, 0.049],
            [0.2, float("nan"), 0.080],
        ]
    )
    center = torch.stack((center, center * center.new_tensor([-1, 1, 1])), dim=1)
    axis = center.new_tensor([1, 0, 0]).expand_as(center)
    lo, hi = (center.new_tensor(values) for values in curb_solid(family))
    gap = curb_clearance_bound(
        center, axis, torch.full((2,), 0.06), torch.full((2,), 0.0165), lo, hi
    )
    torch.testing.assert_close(gap[0], center.new_tensor(math.hypot(0.052, 0.035) - 0.06))
    assert gap[1] < -0.005  # The raised front face/edge, even with floor clearance.
    assert gap[2] < -0.005  # Real downward penetration into the top.
    assert gap[4] < -0.005  # The approach floor is also in the conservative solid.
    assert gap[5].isneginf()
    assert float(gap[3]) == pytest.approx(0.0 if family == "threshold005" else -0.05, abs=1e-6)

    native = torch.tensor([-0.045, -0.045, -0.045, -0.045, -0.045, -0.045, -torch.inf])
    after = torch.cat((gap, gap[:1]))
    _, verified = classify_witness(
        native, after, after, continuous=torch.ones(7, dtype=torch.bool), limit=0.005, margin=0.0001
    )
    assert verified.tolist() == [True, False, False, family == "threshold005", False, False, False]


def test_single_side_crosscheck_requires_both_ticks_in_episode_and_proven_clearance():
    top = tuple(t.unsqueeze(0).expand(4, *t.shape) for t in single_side_top(8))
    center = torch.tensor(
        [
            [[0.2, -2.41, 0.059], [-0.2, -2.41, 0.062]],
            [[0.2, -2.41, 0.052], [-0.2, -2.41, 0.062]],
            [[3.995, -2.41, 0.062], [3.8, -2.41, 0.062]],
            [[0.2, -2.41, 0.059], [-0.2, -2.41, 0.062]],
        ]
    )
    axis = center.new_tensor([1, 0, 0]).expand_as(center)
    gap = clearance_bound(center, axis, torch.full((2,), 0.06), torch.full((2,), 0.0165), top, 1e-4)
    torch.testing.assert_close(gap, torch.tensor([-0.001, -0.008, -torch.inf, -0.001]))
    raw = torch.full((4,), -0.0454)
    value, verified = classify_witness(
        raw,
        torch.tensor([-0.002, -0.001, 0.0, -0.001]),
        gap,
        continuous=torch.tensor([True, True, True, False]),
        limit=0.005,
        margin=1e-4,
    )
    assert verified.tolist() == [True, False, False, False]
    torch.testing.assert_close(value, torch.tensor([-0.002, -0.0454, -0.0454, -0.0454]))
    _, restored_contact = classify_witness(
        raw[:1],
        torch.tensor([-0.009]),
        gap[:1],
        continuous=torch.tensor([True]),
        limit=0.005,
        margin=1e-4,
    )
    assert not restored_contact.item()


@pytest.mark.parametrize("grade", m.GRADES)
def test_single_side_coarse_planes_cover_every_authored_top_triangle(grade):
    points, indices = mesh("single_side", grade)
    p = torch.tensor(points)[torch.tensor(indices).reshape(-1, 3)]
    n = torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    p, n = p[n[:, 2] > 0], n[n[:, 2] > 0]
    n = n / n.norm(dim=-1, keepdim=True)
    normals, supports, lo, hi = single_side_top(grade)
    dots = torch.einsum("fvc,pc->fpv", p, normals)
    inside = (
        (p[..., None, :2] >= lo[None, None] - 1e-5) & (p[..., None, :2] <= hi[None, None] + 1e-5)
    ).all(dim=(1, 3))
    coplanar = (dots - supports[None, :, None]).abs().amax(-1) <= 1e-5
    aligned = (n[:, None] - normals[None]).norm(dim=-1) <= 1e-5
    assert (inside & coplanar & aligned).any(-1).all()


def test_native_material_reselection_stays_inside_the_rows_original_dr_grid():
    samples = torch.tensor([[0.5, 0.5, 0.0], [0.8, 0.8, 0.0], [1.1, 1.1, 0.4]])
    grid, allowed = rigid_material_grid(samples, torch.tensor([0.0, 0.25, 0.5]))
    assert not allowed[0].any()
    assert len(grid[1, allowed[1]]) == 9
    assert len(grid[2, allowed[2]]) == 23
    torch.testing.assert_close(grid[1, 0], torch.tensor([0.8, 0.8, 0.2]))
    torch.testing.assert_close(grid[2, 0], torch.tensor([1.1, 1.1, 0.2]))


def test_native_rigid_assignment_rejects_alias_and_checks_the_replacement():
    class View:
        def __init__(self):
            self.rows = torch.tensor([[[0.7, 0.7, 0.0]], [[0.5, 0.5, 0.0]], [[0.6, 0.6, 0.0]]])
            self.attempts = []

        def get_material_properties(self):
            return self.rows

        def set_material_properties(self, values, ids):
            self.attempts.append(ids.tolist())
            self.rows[ids] = values[ids]
            # Reproduce the SDK returning another tuple for this exact request.
            if torch.isclose(self.rows[1, 0, 2], torch.tensor(0.4)):
                self.rows[1] = self.rows.new_tensor([0.9, 0.9, 0.0])

    view = View()
    buffer = view.rows.clone()
    buffer[1, 0] = torch.tensor([1.1, 1.1, 0.4])
    actual, changed = write_verified_rigid(
        view, buffer, torch.tensor([0, 1]), torch.tensor([0.0, 0.5]), measurement=None
    )
    assert changed == 1 and view.attempts == [[1], [1]]
    torch.testing.assert_close(actual, torch.tensor([[0.7, 0.7, 0.0], [1.1, 1.1, 0.2]]))
    torch.testing.assert_close(view.rows[2, 0], torch.tensor([0.6, 0.6, 0.0]))


def test_grade_contact_install_updates_only_two_main_wheels_in_grade_rows():
    class View:
        def __init__(self):
            self.contact = torch.full((4, 1), 0.00066)
            self.rest = torch.zeros_like(self.contact)

        def get_contact_offsets(self):
            return self.contact

        def get_rest_offsets(self):
            return self.rest

        def set_contact_offsets(self, values, ids):
            self.contact[ids.long()] = values[ids.long()]

    wheels = [View(), View()]
    env = SimpleNamespace(
        num_envs=4,
        motion_matrix_families=torch.tensor([0, 1, 2, 1]),
        identified_dr=SimpleNamespace(contact=SimpleNamespace(wheels=wheels)),
    )
    cfg = m.configuration(grade_contact_repair=True)["grade_contact"]
    receipt = configure_grade_wheel_contact(env, cfg)
    assert receipt["rows"] == 2
    assert receipt["other_rows_unchanged"]
    assert receipt["rest_offset_m"] == 0.0
    for wheel in wheels:
        torch.testing.assert_close(
            wheel.contact[:, 0], torch.tensor([0.00066, 0.030, 0.00066, 0.030])
        )
        assert not wheel.rest.any()
    wheels[0].rest[1] = 0.001
    with pytest.raises(RuntimeError, match="zero wheel rest"):
        configure_grade_wheel_contact(env, cfg)


def test_grade_exact_projection_distinguishes_true_6_mm_penetration_from_seam_witness():
    rad = math.radians(8)
    normal = torch.tensor([0.0, -math.sin(rad), math.cos(rad)])
    r = 0.06
    half = 0.033 / 2
    # Axle parallel to the plane has radial support only. World translations
    # along the slope do not change the result. The two different actual
    # separations can have the same -6 mm native witness at a triangle seam.
    plane = torch.tensor([10.0, 6.0, 0.0])
    tangent = torch.tensor([0.0, math.cos(rad), math.sin(rad)])
    pose = plane + 0.21 * tangent + normal * torch.tensor([r - 0.006, r + 0.002])[:, None]
    got = cylinder_plane_gaps(
        pose,
        torch.tensor([0.0, 0.0, 1.0]),
        plane,
        normal,
        torch.tensor([1.0, 0.0, 0.0]),
        torch.zeros(3),
        r,
        half,
    )
    torch.testing.assert_close(got, torch.tensor([-0.006, 0.002]), atol=1e-6, rtol=0)
    assert (got < -0.005).tolist() == [True, False]


def test_grade_repair_continuation_preserves_course_and_spends_only_remaining_formal():
    course = {"confirmation_execution_sha256": "a" * 64, "focus_weight": 0.65}
    shared = dict(
        motion_downhill_scene={"risers": [1, 3, 6, 10]},
        motion_downhill_physical_evidence={"path": "prior"},
    )
    job = SimpleNamespace(
        assets={
            **shared,
            m.SCENE: m.configuration(grade_contact_repair=True),
            "branch_course": {**course, "confirmation_execution_sha256": "b" * 64},
            "new_independent_authorization": False,
        },
        curriculum=SimpleNamespace(version=m.COURSE),
        notifications=SimpleNamespace(enabled=True, target="motion"),
        limits=SimpleNamespace(
            formal_updates=9993, smoke_updates=0, chain_wall_s=None, sample_limit=None
        ),
        runtime=SimpleNamespace(envs=2048, steps_per_env=64),
    )
    donor = copy.deepcopy(job)
    donor.assets.update(branch_course=course, **{m.SCENE: m.configuration()})
    record = dict(version=CONTINUED_COURSE, shared_remaining_updates=9993)
    assert validate_grade_contact_continuation(job, donor, record) is donor
    curb = copy.deepcopy(job)
    curb.assets[m.SCENE] = m.configuration(
        grade_contact_repair=True, single_side_repair=True, curb_repair=True
    )
    with pytest.raises(ValueError, match="keep the v8 course"):
        validate_grade_contact_continuation(curb, donor, record)
    for key, value in (("formal_updates", 10000), ("sample_limit", 1)):
        mismatched = copy.deepcopy(job)
        setattr(mismatched.limits, key, value)
        with pytest.raises(ValueError, match="unused formal credit"):
            validate_grade_contact_continuation(mismatched, donor, record)
    job.assets["branch_course"]["focus_weight"] = 0.70
    with pytest.raises(ValueError, match="keep the v8 course"):
        validate_grade_contact_continuation(job, donor, record)


def test_second_terrain_repair_checks_descent_evidence_against_the_frozen_original(tmp_path):
    def artifact(name, value):
        path = write_json(tmp_path / name, value)
        return dict(path=str(path), sha256=file_sha256(path))

    job = load_job_config(
        artifact("job.json", {"name": "grade_lineage", "preset": "motion48_supported_v1"})["path"]
    )
    limits = replace(job.limits, smoke_updates=0, formal_updates=10000, chain_wall_s=None)
    base = replace(
        job,
        name="v8",
        curriculum=replace(job.curriculum, version=m.COURSE),
        notifications=replace(job.notifications, enabled=True, target="motion"),
        limits=replace(limits, sample_limit=None),
        assets={
            m.SCENE: m.configuration(),
            d.SCENE_KEY: d.geometry_configuration(),
            d.EVIDENCE_KEY: artifact("descent.json", {"measured_by": "v8"}),
            "branch_course": {"confirmation_execution_sha256": "a" * 64},
            "historical_online_updates": 500,
            "original_online_limit": 10500,
            "new_independent_authorization": True,
        },
    )
    source = artifact("run.json", {"run_id": "v8", "config": base.as_run_record()})
    model = artifact("checkpoint", {"fixture": "v8 u3"})
    state = artifact(
        "state.json",
        {
            "run_id": "v8",
            "status": "FAILED",
            "updates_used": 7,
            "latest_model": {"checkpoint": model["path"], "sha256": model["sha256"], "update": 3},
        },
    )
    budget = artifact(
        "budget.json",
        {
            "limits": {"formal": 10000},
            "used": {"formal": 7},
            "attempts": {"formal": {"status": "FAILED"}},
        },
    )
    contract = artifact("contract.json", {})
    previous = artifact(
        "branch.json",
        dict(
            version=CONTINUED_COURSE,
            branch="motion",
            branch_updates=0,
            budget_status="MOTION_TRAINING",
            source_run=source,
            observed_state=state,
            observed_budget=budget,
            output_contract=contract,
            center_binding=contract,
            source={**model, "model_local_update": 3, "full_checkpoint": True},
            source_model_online_updates=503,
            authorization_spent_updates=507,
            shared_remaining_updates=9993,
            rolled_back_updates_not_refunded=True,
            settlement=artifact(
                "settlement.json",
                dict(state=state, budget=budget, consumed_total=507, retired_remaining_updates=0),
            ),
        ),
    )
    grade = replace(
        base,
        name="first_repair",
        limits=replace(base.limits, formal_updates=9993),
        assets={
            **base.assets,
            m.SCENE: m.configuration(grade_contact_repair=True),
            "new_independent_authorization": False,
            "branch_initialization": previous,
            "branch_course": {"confirmation_execution_sha256": "b" * 64},
        },
    )
    side = replace(
        grade,
        name="second_repair",
        limits=replace(grade.limits, formal_updates=9990),
        assets={
            **grade.assets,
            m.SCENE: m.configuration(grade_contact_repair=True, single_side_repair=True),
            "branch_course": {"confirmation_execution_sha256": "c" * 64},
        },
    )
    record = dict(version=CONTINUED_COURSE, shared_remaining_updates=9990)
    assert (
        validate_grade_contact_continuation(side, grade, record).as_run_record()
        == base.as_run_record()
    )

    # Equal evidence references on the two repairs cannot replace the original.
    for repaired in (side, grade):
        repaired.assets[d.EVIDENCE_KEY] = artifact("substitute.json", {"measured_by": "other"})
    with pytest.raises(ValueError, match="keep the v8 course"):
        validate_grade_contact_continuation(side, grade, record)
    for repaired in (side, grade):
        repaired.assets[d.EVIDENCE_KEY] = base.assets[d.EVIDENCE_KEY]
    artifact("run.json", {"run_id": "v8", "config": grade.as_run_record()})
    with pytest.raises(ValueError, match="source_run"):
        validate_grade_contact_continuation(side, grade, record)


def test_full_matrix_grant_charges_v7_without_reusing_retired_balance(tmp_path):
    def artifact(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)
        return dict(path=str(path), sha256=file_sha256(path))

    v6, v7, v8 = (tmp_path / name for name in ("v6", "v7", "v8"))
    for directory in (v6, v7, v8):
        directory.mkdir()
    model = artifact(v6 / "checkpoint.json", {"fixture": True})
    base = 5150
    charged = 42
    remaining = 10000 - base
    checkpoint = {**model, "model_local_update": 1150, "full_checkpoint": True}
    v6_state = artifact(
        v6 / "state.json",
        dict(
            run_id="v6",
            status="STOPPED_BOUNDED",
            failure=None,
            updates_used=1150,
            latest_model=dict(checkpoint=model["path"], sha256=model["sha256"], update=1150),
        ),
    )
    v6_budget = artifact(
        v6 / "budget.json",
        dict(
            limits=dict(smoke=0, formal=6000),
            used=dict(smoke=0, formal=1150),
            attempts={"formal": dict(status="STOPPED_BOUNDED", updates=1150)},
        ),
    )
    v6_run = artifact(
        v6 / "run.json",
        dict(
            run_id="v6",
            config=dict(
                assets=dict(historical_online_updates=4000, original_online_limit=10000),
                storage=dict(checkpoint_every_updates=100),
            ),
        ),
    )
    contract = artifact(v6 / "contract.json", {})
    source = dict(
        branch="motion",
        branch_updates=0,
        budget_status="MOTION_TRAINING",
        source=checkpoint,
        source_run=v6_run,
        observed_state=v6_state,
        observed_budget=v6_budget,
        output_contract=contract,
        center_binding=contract,
        source_model_online_updates=base,
        authorization_spent_updates=base,
        shared_remaining_updates=remaining,
        rolled_back_updates_not_refunded=True,
    )
    v7_seal = artifact(
        v7 / "settlement.json",
        dict(state=v6_state, budget=v6_budget, consumed_total=base, retired_remaining_updates=0),
    )
    v7_branch = artifact(
        v7 / "branch.json",
        dict(
            **source,
            version=CONTINUED_COURSE,
            settlement=v7_seal,
            downhill_transition=dict(version=RUNOUT_TRANSITION),
        ),
    )
    v7_run = artifact(
        v7 / "run.json",
        dict(
            run_id="v7",
            config=dict(
                curriculum=dict(version=u.OUTCOME_COURSE),
                assets=dict(
                    branch_initialization=v7_branch,
                    historical_online_updates=base,
                    new_independent_authorization=False,
                ),
            ),
        ),
    )
    v7_state = artifact(
        v7 / "state.json", dict(run_id="v7", status="STOPPED_BOUNDED", updates_used=charged)
    )
    v7_budget = artifact(
        v7 / "budget.json",
        dict(
            limits=dict(formal=remaining, smoke=0),
            used=dict(formal=charged, smoke=0),
            attempts={"formal": dict(status="STOPPED_BOUNDED", updates=charged)},
        ),
    )
    retired = remaining - charged
    seal = artifact(
        v8 / "settlement.json",
        dict(
            state=v6_state, budget=v6_budget, consumed_total=base, retired_remaining_updates=retired
        ),
    )
    grant = artifact(
        v8 / "grant.json",
        dict(
            status="APPROVED",
            run_id="v8",
            branch="motion",
            updates=10000,
            preserved_consumption=base + charged,
            retired_remaining_updates=retired,
        ),
    )
    entry = dict(
        run_id="v8",
        run_path=str(v8),
        branch="motion",
        formal_updates=10000,
        smoke_updates=0,
        source_sha256=model["sha256"],
        output_contract_sha256=contract["sha256"],
        execution_sha256="e" * 64,
    )
    alloc = dict(
        version="selected_branch_shared_allocations_v1",
        settlement_sha256=seal["sha256"],
        already_consumed_updates=base + charged,
        remaining_before_allocation=10000,
        allocations=[entry],
        prior_consumed_runs=[dict(state=v7_state, budget=v7_budget, run=v7_run)],
    )
    branch = dict(
        **source,
        version=ALLOCATED_COURSE,
        new_authorization=grant,
        retired_remaining_updates=retired,
        prior_formal_updates=charged,
        downhill_transition=dict(version=FULL_MATRIX_TRANSITION),
        settlement=seal,
    )
    job = SimpleNamespace(
        name="v8",
        limits=SimpleNamespace(
            formal_updates=10000, smoke_updates=0, chain_wall_s=None, sample_limit=None
        ),
        initialization=SimpleNamespace(sha256=model["sha256"]),
        notifications=SimpleNamespace(enabled=True),
        assets=dict(
            new_independent_authorization=True,
            preparation_only=False,
            original_online_limit=base + charged + 10000,
            output_contract_sha256=contract["sha256"],
            branch_course=dict(confirmation_execution_sha256="e" * 64),
        ),
    )

    def bind(plan, manifest):
        alloc_ref = artifact(v8 / "allocation.json", plan)
        job.assets["branch_initialization"] = artifact(
            v8 / "branch.json", dict(**manifest, allocation=alloc_ref)
        )

    bind(alloc, branch)
    assert require_allocated(job) == entry
    for bad in (
        {**branch, "prior_formal_updates": 0},
        {**branch, "retired_remaining_updates": remaining},
    ):
        bind(alloc, bad)
        with pytest.raises(ValueError):
            require_allocated(job)
    bind({**alloc, "allocations": [{**entry, "formal_updates": 10000 + retired}]}, branch)
    with pytest.raises(ValueError):
        require_allocated(job)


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
        # Eight corners bound one convex wedge; the cooked hull has the very
        # same top plane as the two exported source triangles.
        assert len(vertices) == 8
        assert torch.unique(vertices[:, :2], dim=0).shape == (4, 2)
        for xy in torch.unique(vertices[:, :2], dim=0):
            z = vertices[(vertices[:, :2] == xy).all(-1), 2].sort().values
            assert len(z) == 2 and z[0] < z[1]
            assert float(z[1]) == pytest.approx(float(xy[1]) * math.tan(math.radians(20)))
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


def test_no_curb_tgs64_recipe_coverage_above_twenty_per_100_updates():
    cfg = config()
    over = read_json(
        Path(__file__).resolve().parents[1]
        / "configs/jobs/motion050_full_matrix_v8_no_curb_tgs64_overrides.json"
    )["assets"]["branch_course"]
    for key, value in over.items():
        cfg[key] = value
    course = SplitCourse(m.COURSE)
    maxima = {a: len(levels) - 1 for a, levels in cfg["targets"].items()}
    assert m.CURB not in maxima and len(maxima) == 12
    for key in maxima:
        for level in range(maxima[key] + 1):
            base = copy.deepcopy(cfg)
            base["initial_levels"] = {**maxima, key: level}
            state = course.initial_state(base)
            stage = course.stage_config(0, 2048, state=state)
            for i, row in enumerate(course.task_rows(state, 2048)):
                axis = row["axis"]
                assert axis != m.CURB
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
                elif axis == d.AXIS:
                    horizon = d.episode_steps(
                        stage["downhill_risers"][i],
                        row["descent_start_tread"],
                        row["target"][0],
                        outcome=True,
                    )
                assert row["count"] * (6400 // horizon) >= 20, (key, level, row)


@pytest.mark.parametrize("level,expected_rise", [(0, 0.02), (1, 0.035), (2, 0.05)])
def test_progressive_curb_heights_and_anti_crawl_shaping(level, expected_rise):
    from native_stand.simulation.isaac.motion_matrix_runtime import Runtime

    assert m.curb_rise_for_level(level) == pytest.approx(expected_rise)
    for family in m.FAMILIES[2:]:
        vertices, triangles = mesh(family, rise=expected_rise)
        assert max(v[2] for v in vertices) == pytest.approx(expected_rise)
        lo, hi = curb_solid(family, rise=expected_rise)
        assert hi[2] == pytest.approx(expected_rise) and lo[2] == 0.0 and len(triangles) > 0

    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        target_xy=torch.tensor([[1.5, 0.0], [1.5, 0.0]]),
        scene=SimpleNamespace(env_origins=torch.zeros(2, 3)),
        robot=SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=SimpleNamespace(
                    torch=torch.tensor([[0.0, -0.5, 0.34], [0.0, -0.5, 0.34]])
                ),
                root_lin_vel_w=SimpleNamespace(
                    torch=torch.tensor([[0.0, 1.4, 0.0], [0.0, 0.1, 0.0]])
                ),
            )
        ),
    )
    rt = SimpleNamespace(
        env=env,
        native_hit=torch.zeros(2, dtype=torch.bool),
        curb_max_progress=torch.full((2,), m.CURB_ENTRY),
    )
    prog, crawl, is_crawling = Runtime.curb_shaping(
        rt, torch.tensor([u.CURB, u.CURB]), torch.ones(2, dtype=torch.bool)
    )
    assert not is_crawling[0].item() and is_crawling[1].item()
    assert prog[0].item() > 0.0 and crawl[0].item() == 0.0
    assert crawl[1].item() < -0.5


def test_supported_ppo_entropy_average_ignores_kl_skipped_minibatches():
    from rsl_rl.storage import RolloutStorage
    from tensordict import TensorDict

    from native_stand.learning.ppo.controlled import KEY
    from native_stand.learning.ppo.supported import ppo_class
    from native_stand.students.model import Student

    torch.manual_seed(0)
    obs = TensorDict(
        {
            "student_actor": torch.randn(8, 31) * 0.05,
            "student_critic": torch.randn(8, 49) * 0.05,
            KEY: torch.ones(8, 1, dtype=torch.bool),
        },
        batch_size=[8],
    )
    a = Student(True, version="multiskill_mcu_v2")
    a.log_std.requires_grad_(False)
    c = Student(
        False, version="multiskill_mcu_v2", critic_privileged_version="motion_privileged49_v1"
    )
    st = RolloutStorage("rl", 8, 4, obs, [6], device="cpu")
    ppo = ppo_class()(
        a,
        c,
        st,
        scale_config=SimpleNamespace(
            learning_rate=3e-5,
            critic_learning_rate=3e-5,
            dq_gain_coefficient=0.0,
            boundary_coefficient=0.0,
            kl_limit=1e-9,
            max_actor_backtracks=1,
            leg_scale=0.15,
            wheel_scale=0.0,
        ),
        learning_rate=3e-5,
        schedule="fixed",
        num_learning_epochs=4,
        num_mini_batches=2,
        entropy_coef=0.001,
        value_loss_coef=0.5,
        use_clipped_value_loss=False,
        device="cpu",
    )
    with torch.inference_mode():
        for _ in range(4):
            _ = ppo.act(obs)
            ppo.process_env_step(obs, torch.ones(8), torch.zeros(8, dtype=torch.bool), {})
        ppo.compute_returns(obs)
    expected_entropy = float(ppo.actor.output_entropy.mean())
    out = ppo.update()
    # Even when the KL guard rejects an early minibatch and skips the remaining minibatches,
    # entropy must average only over actually evaluated actor minibatches (not drop to 1/8).
    assert ppo.mask_summary["actor_evaluated_minibatches"] < 8
    assert ppo.mask_summary["actor_skipped_minibatches"] > 0
    assert out["entropy"] == pytest.approx(expected_entropy, abs=1e-4)
