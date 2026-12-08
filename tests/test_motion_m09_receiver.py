"""M09 progression, receiver clocks and finished-episode consumer."""

from copy import deepcopy
from dataclasses import replace
from math import cos, radians, sin, tan
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_motion_production_integration import make_job
from test_motion_window_accounting import environment

from native_stand.artifacts.branch_initialization import (
    ALLOCATED_COURSE,
    CONTINUED_COURSE,
    M09_CONTINUATION,
    M09_GRADE_REPAIR,
    M09_SHARED_GRADE,
    require_allocated,
)
from native_stand.artifacts.checkpoint import save_full
from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json
from native_stand.simulation.isaac.motion_backend import _resolve_source
from native_stand.simulation.isaac.motion_matrix_scene import (
    Surface,
    grade_box,
    grid,
    shared_grade_frames,
)
from native_stand.simulation.isaac.motion_unified_runtime import UnifiedRuntime
from native_stand.tasks.motion import complete_matrix as matrix
from native_stand.tasks.motion import drop_receive as rx
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.branch_state import confirmation_execution_identity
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


@pytest.mark.parametrize("angle", matrix.MANEUVER_GRADES)
def test_native_grade_slab_top_matches_the_existing_finite_height_query(angle):
    shape = grade_box(angle)
    x, y, z = shape["half_dimensions_m"]
    cx, cy, cz = shape["local_center_m"]
    co, si = cos(radians(angle)), sin(radians(angle))
    expected_x, expected_y, heights = grid("grade", angle)
    assert [cx - x, cx + x] == pytest.approx(expected_x)
    for i, local_y in enumerate((-y, y)):
        assert cy + co * local_y - si * z == pytest.approx(expected_y[i])
        assert cz + si * local_y + co * z == pytest.approx(heights[i][0])


def test_shared_plane_keeps_local_bounds_and_matches_world_height_at_both_grid_edges():
    keys = [(0, 0), (1, 10), (1, 10), (1, 5), (1, 8)]
    origins = torch.tensor(
        [
            [1.0, 2.0, 0.1],
            [-6.0, -64.0, 0.0],
            [20.0, 80.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, -10.0, 0.0],
        ]
    )
    before = origins.clone()
    paths = shared_grade_frames(origins, keys)
    assert set(paths) == {1, 2, 3, 4} and paths[1] == paths[2] and len(set(paths.values())) == 3
    torch.testing.assert_close(origins[:, :2], before[:, :2])
    torch.testing.assert_close(origins[0], before[0])
    grades = torch.tensor([g for _, g in keys])
    family = torch.tensor([f for f, _ in keys])
    slope_y = torch.tensor([tan(radians(g)) for _, g in keys])
    torch.testing.assert_close(origins[1:, 2], origins[1:, 1] * slope_y[1:])
    base = SimpleNamespace(
        family_ids=torch.zeros(len(keys), dtype=torch.long),
        contains=lambda xy, **_: torch.ones(xy.shape[:-1], dtype=torch.bool),
        sample=lambda xy, **_: (torch.zeros_like(xy[..., 0]), torch.zeros_like(xy)),
    )
    surface = Surface(base, origins, family, grades, available_grades=matrix.MANEUVER_GRADES)
    xy = origins[:, None, :2] + torch.tensor([[0.0, 0.0], [0.2, -0.5], [-0.5, 1.0]])
    height, slope = surface.sample(xy)
    torch.testing.assert_close(height, xy[..., 1] * slope_y[:, None], atol=2e-6, rtol=0)
    torch.testing.assert_close(slope[..., 1], slope_y[:, None].expand_as(height))
    torch.testing.assert_close(surface.sample(xy[:, 0])[0][1:], origins[1:, 2])
    xy[2, 1, 1] += matrix.ROAD_HALF + 1.0
    assert not surface.contains(xy)[2, 1]
    with pytest.raises(ValueError, match="outside actual terrain"):
        surface.sample(xy)
    with pytest.raises(ValueError, match="only support regular slopes"):
        shared_grade_frames(origins, [*keys[:-1], (2, 8)])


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


@pytest.mark.parametrize(
    "variant",
    ["slab", "plane", "changed_grant", "charged_startup", "wrong_run_sha", "no_slope_witness"],
)
def test_grade_repair_preserves_full_source_and_levels_under_one_new_grant(tmp_path, variant):
    def ref(path, payload=None):
        if payload is not None:
            write_json(path, payload)
        return dict(path=str(path), sha256=file_sha256(path))

    shared = variant != "slab"
    job, output = make_job(tmp_path)
    donor, target = tmp_path / "old", tmp_path / "repaired"
    _, course = configuration()
    cp = donor / "checkpoints" / "model_update_3.pt"
    center = ref(tmp_path / "center.json", {})
    assets = dict(
        job.assets,
        motor_limits={},
        delayed_execution={},
        branch_course=course,
        support_center_policy_binding=center,
        historical_online_updates=3078,
        new_independent_authorization=False,
        preparation_only=False,
    )
    sharing = {"mode": "identified_shared", "excluded_sessions": ["stair-session", "reserved"]}
    assets["motion_relay_gpu_sharing"] = sharing
    assets[matrix.SCENE] = matrix.maneuver_scene(compact_grid=True)
    job = replace(
        job,
        name=donor.name,
        assets=assets,
        curriculum=replace(job.curriculum, version=rx.COURSE, stages=(course,)),
        runtime=replace(job.runtime, envs=4096),
        limits=replace(
            job.limits, smoke_updates=0, formal_updates=6922, sample_limit=None, chain_wall_s=None
        ),
        storage=replace(job.storage, checkpoint_every_updates=100),
        notifications=replace(
            job.notifications, enabled=True, transport="hapi", target="fixture", when="terminal"
        ),
    )
    course["confirmation_execution_sha256"] = confirmation_execution_identity(job)
    state = SplitCourse(rx.COURSE).initial_state(course)
    state["stage"] = 3
    state["levels"].update(drop_catch=1, slope_ramp=2)
    state["streaks"]["slope_ramp"] = 1
    state["regressions"]["drop_catch"] = 1
    model = torch.tensor([3.0])
    save_full(
        cp,
        dict(
            logical_run_id="v11",
            run_identity=str(donor),
            counters={"new_run_updates": 3},
            actor={"w": model},
            critic={"w": 2 * model},
            source_anchor_actor={"w": -model},
            optimizer={"version": "fixture", "actor": {}, "critic": {}},
            std=model,
            rng=torch.get_rng_state(),
            training_rng={"fixture": 1},
            output_contract=output,
            warmup_updates_done=job.ppo.critic_warmup_updates,
            update=3,
            motion_course_state=state,
            reward_refinement_state=[],
            symmetry_mix_state=[],
            online_updates_including_smoke=3081,
            model_online_updates=1816,
            recipe_updates=1816,
            course_updates=1003,
            training_window_start_update=4,
            completed_episode_statistics={"old": True},
        ),
    )
    old = ref(
        donor / "run.json",
        dict(run_id=donor.name, logical_run_id="v11", config=job.as_run_record()),
    )
    last = ref(cp)
    reason = "RuntimeError('step safety: runtime fault')"
    stop = ref(
        donor / "state.json",
        dict(
            run_id=donor.name,
            status="FAILED",
            stage="formal",
            failure=reason,
            attempt_id="q",
            updates_used=92,
            latest_model=dict(checkpoint=last["path"], sha256=last["sha256"], update=3),
        ),
    )
    ledger = ref(
        donor / "budget.json",
        dict(
            authorized=True,
            limits=dict(smoke=0, formal=6922),
            used=dict(smoke=0, formal=92),
            attempts={
                "q": dict(
                    status="FAILED", stage="formal", reason=reason, updates=92, finished_unix_s=2
                )
            },
        ),
    )
    engine = ref(
        donor / "engine_failure.json",
        dict(
            error=reason,
            updates_used=92,
            physical_tick=58960,
            reported_before_application_shutdown=True,
        ),
    )
    fault = ref(
        donor / "runtime_fault_detail.json",
        dict(
            updates_used=92,
            physical_tick=58960,
            severe_penetration_m=0.005,
            matrix_contact=dict(
                family=[1],
                grade_deg=[10],
                invalid_contact_stream=[False],
                matrix_fault=[True],
                minimum_native_gap_m=[-0.0052],
                minimum_protection_gap_m=[-0.0051],
            ),
        ),
    )
    new_course = deepcopy(course)
    repaired = matrix.maneuver_scene(
        compact_grid=True, grade_impact_repair=not shared, shared_grade_plane=shared
    )
    stair_run = tmp_path / "stair"
    stair = ref(
        stair_run / "run.json",
        dict(
            config=dict(
                task="stair",
                backend="isaac",
                algorithm="ppo",
                assets={},
                notifications={"target": "stair-session"},
            )
        ),
    )
    approved_stair = dict(path=str(stair_run), run_sha256=stair["sha256"], session="stair-session")
    job = replace(
        job,
        name=target.name,
        limits=replace(job.limits, formal_updates=10000),
        curriculum=replace(job.curriculum, stages=(new_course,)),
        initialization=replace(job.initialization, checkpoint=cp, sha256=last["sha256"]),
        assets={
            **job.assets,
            matrix.SCENE: repaired,
            "branch_course": new_course,
            "historical_online_updates": 3170,
            "original_online_limit": 13170,
            "new_independent_authorization": True,
            "source_online_updates": 3081,
            "motion_relay_gpu_sharing": {**sharing, "approved_stair_runs": [approved_stair]},
        },
    )
    new_course["confirmation_execution_sha256"] = confirmation_execution_identity(job)
    startup = (
        dict(
            startup_envs=4096,
            startup_policy_steps=64,
            startup_fault=None,
            startup_invalid_count=0,
            startup_loaded_slope_rows=0 if variant == "no_slope_witness" else 146,
            startup_slope_rows=0 if variant == "no_slope_witness" else 146,
            startup_min_geometry_gap_m=-0.001,
        )
        if shared
        else {}
    )
    probe = ref(
        tmp_path / "probe.json",
        dict(
            version="motion_m09_native_grade_recontact_v1",
            source_sha256=last["sha256"],
            source_fault_sha256=fault["sha256"],
            scene_sha256=json_digest(repaired),
            ppo_updates=0,
            impact_native_ticks=480,
            parking_native_ticks=2020,
            solver_iterations=[128, 8],
            regular_grade_collider=repaired["regular_grade_collider"],
            impact_rows=24,
            parking_complete_rows=24,
            reference_fault_rows=4,
            repaired_fault_rows=0,
            parking_fault_rows=0,
            minimum_geometry_gap_m=-0.003,
            **startup,
        ),
    )
    transition = dict(
        version=M09_SHARED_GRADE if shared else M09_GRADE_REPAIR,
        engine_failure=engine,
        fault=fault,
        probe=probe,
        charged_without_checkpoint=89,
    )
    grant_values = dict(
        status="APPROVED",
        run_id=target.name,
        branch="motion",
        updates=10000,
        preserved_consumption=3170,
        retired_remaining_updates=6830,
    )
    row = dict(
        branch="motion",
        run_id=target.name,
        run_path=str(target),
        smoke_updates=0,
        formal_updates=10000,
        source_sha256=last["sha256"],
        output_contract_sha256=job.assets["output_contract_sha256"],
        execution_sha256=new_course["confirmation_execution_sha256"],
    )
    branch = dict(
        version=ALLOCATED_COURSE,
        branch="motion",
        branch_updates=0,
        budget_status="MOTION_TRAINING",
        source=dict(last, model_local_update=3, full_checkpoint=True),
        source_run=old,
        observed_state=stop,
        observed_budget=ledger,
        output_contract=ref(job.assets["output_contract"]),
        center_binding=center,
        source_model_online_updates=3081,
        source_model_progress_updates=1816,
        authorization_spent_updates=3170,
        shared_remaining_updates=6830,
        retired_remaining_updates=6830,
        rolled_back_updates_not_refunded=True,
        preserve_course=True,
    )

    def binding(folder, configuration, transition, grant, row, plan_fields):
        settlement = ref(
            folder / "settlement.json",
            dict(
                state=stop,
                budget=ledger,
                consumed_total=3170,
                retired_remaining_updates=6830,
                m09_transition=transition,
            ),
        )
        allocation = ref(
            folder / "allocation.json",
            dict(
                version="selected_branch_shared_allocations_v1",
                settlement_sha256=settlement["sha256"],
                already_consumed_updates=3170,
                remaining_before_allocation=10000,
                allocations=[row],
                **plan_fields,
            ),
        )
        return ref(
            folder / "branch.json",
            dict(
                **branch,
                target_course_sha256=json_digest(configuration),
                settlement=settlement,
                allocation=allocation,
                new_authorization=grant,
                m09_transition=transition,
            ),
        )

    plan_fields = {}
    if shared:
        slab = tmp_path / "slab"
        slab_scene = matrix.maneuver_scene(compact_grid=True, grade_impact_repair=True)
        slab_config = job.as_run_record()
        slab_course = {**new_course, "confirmation_execution_sha256": "c" * 64}
        slab_config.update(
            name=slab.name, curriculum={**slab_config["curriculum"], "stages": [slab_course]}
        )
        slab_config["assets"].update({matrix.SCENE: slab_scene, "branch_course": slab_course})
        prior_grant = ref(slab / "grant.json", {**grant_values, "run_id": slab.name})
        prior_row = {
            **row,
            "run_id": slab.name,
            "run_path": str(slab),
            "execution_sha256": "c" * 64,
        }
        slab_config["assets"]["branch_initialization"] = binding(
            slab,
            slab_course,
            {**transition, "version": M09_GRADE_REPAIR},
            prior_grant,
            prior_row,
            {},
        )
        slab_run = ref(slab / "run.json", dict(run_id=slab.name, config=slab_config))
        slab_state = ref(
            slab / "state.json",
            dict(
                run_id=slab.name,
                status="FAILED",
                updates_used=0,
                samples_used=0,
                latest_model=None,
                actor_parameters_changed=False,
            ),
        )
        charged = int(variant == "charged_startup")
        slab_budget = ref(
            slab / "budget.json",
            dict(
                authorized=True,
                used=dict(formal=charged, smoke=0),
                limits=dict(formal=10000, smoke=0),
                attempts={"only": dict(status="FAILED", updates=charged, finished_unix_s=2)},
            ),
        )
        if variant == "wrong_run_sha":
            slab_run["sha256"] = "0" * 64
        transition["zero_update_startup"] = dict(run=slab_run, state=slab_state, budget=slab_budget)
        grant_values["replaces_grant"] = prior_grant
        if variant == "changed_grant":
            grant_values["scope"] = "new"
        plan_fields["retired_unstarted_runs"] = [dict(state=slab_state, budget=slab_budget)]

    grant = ref(tmp_path / "grant.json", grant_values)
    job.assets["branch_initialization"] = binding(
        tmp_path, new_course, transition, grant, row, plan_fields
    )
    expected_failures = dict(
        changed_grant="same settled zero-update grant",
        charged_startup="零已完成更新",
        wrong_run_sha="SHA differs",
        no_slope_witness="scoped native collider",
    )
    if variant in expected_failures:
        with pytest.raises(ValueError, match=expected_failures[variant]):
            require_allocated(job)
        return
    assert require_allocated(job) == row
    restored = _resolve_source(job, None).payload
    assert restored["course_updates"] == 1003
    after = restored["motion_course_state"]
    assert state["levels"] == after["levels"] and after["stage"] == 3
    assert not any(after["streaks"].values()) and not any(after["regressions"].values())
    assert after["configuration"] == new_course and "completed_episode_statistics" not in restored
    assert torch.equal(restored["actor"]["w"], model) and restored["model_online_updates"] == 1816
    with pytest.raises(ValueError, match="scoped native collider"):
        require_allocated(replace(job, assets={**job.assets, matrix.SCENE: assets[matrix.SCENE]}))
    with pytest.raises(ValueError, match="scoped native collider"):
        require_allocated(replace(job, storage=replace(job.storage, checkpoint_every_updates=10)))
    with pytest.raises(ValueError, match="有界分配不一致|full execution contract"):
        require_allocated(replace(job, limits=replace(job.limits, formal_updates=16830)))
    with pytest.raises(ValueError, match="same GPU sharing policy"):
        require_allocated(
            replace(
                job,
                assets={**job.assets, "motion_relay_gpu_sharing": {**sharing, "mode": "shared"}},
            )
        )
    with pytest.raises(ValueError, match="not explicitly identified"):
        bad_stair = {**approved_stair, "run_sha256": "0" * 64}
        require_allocated(
            replace(
                job,
                assets={
                    **job.assets,
                    "motion_relay_gpu_sharing": {
                        **sharing,
                        "approved_stair_runs": [bad_stair],
                    },
                },
            )
        )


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
