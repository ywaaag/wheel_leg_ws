"""The v10 SplitCourse, command/response clock and actual standing score."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_motion_window_accounting import environment

from native_stand.simulation.isaac.motion_unified_runtime import UnifiedRuntime
from native_stand.tasks.motion import complete_matrix as m
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.dynamic_response import DynamicResponse
from native_stand.tasks.motion.maneuver_statistics import RESPONSE_VERSION, episode_class
from native_stand.tasks.motion.split_course import SplitCourse
from native_stand.tasks.motion.unified_progress import Progress

FROZEN_TEST_SCOPE = "PORTABLE"


def test_v10_review_can_advance_all_axes_with_feasible_sample_counts():
    path = (
        Path(__file__).resolve().parents[1]
        / "configs/jobs/motion050_core_maneuver_v10_actor_prepared.json"
    )
    job = json.loads(path.read_text())
    config = job["curriculum"]["stages"][0]
    assert config == job["assets"]["branch_course"]
    assert config["DR_amplitudes"] == [0.25, 0.50]
    assert job["assets"][m.SCENE]["grades_deg"] == [5, 8, 10]
    assert job["limits"]["smoke_updates"] == job["limits"]["formal_updates"] == 0
    assert job["initialization"]["mode"] == "actor_only"
    assert job["ppo"]["critic_warmup_updates"] == 50
    assert "motion_downhill_scene" not in job["assets"]
    course = SplitCourse(config["version"])
    state = course.initial_state(config)
    for update in range(100, 1100, 100):
        stage = course.stage_config(state["stage"], 4096, state=state)
        assert len(stage["sampling_slots"]) == 4096
        assert not ({"downhill020", m.CURB} & set(stage["maneuver_tasks"]))
        assert not ({"single_side", "threshold005", "step005"} & set(stage["terrain_families"]))
        rows = []
        dynamic_heights, turn_heights, push_heights = set(), set(), set()
        for row, key in zip(course.task_rows(state, 4096), stage["cohort_keys"], strict=True):
            axis = u.axis_id(row["axis"])
            height = row["goal_height"]
            duration = 3020
            if axis in (u.BRAKE, u.LAUNCH, u.DROP):
                duration = u.SHORT_STEPS
            elif axis == u.DYNAMIC:
                duration = u.DYNAMIC_STEPS + (
                    round(200 + abs(height - 0.34) / 0.02 * 100) if height != 0.34 else 0
                )
                dynamic_heights.add(height)
            elif u.short_focus(axis):
                duration = u.SHORT_FOCUS_STEPS
            if axis == u.TURN:
                turn_heights.add(height)
            if m.is_push_purpose(row["purpose"]):
                push_heights.add(height)
            ended = row["count"] * (6400 // duration)
            assert ended >= 16, row
            rows.append(
                dict(
                    key=key,
                    axis=row["axis"],
                    profile=row["profile"],
                    purpose=row["purpose"],
                    slot_count=row["count"],
                    ended_episodes=ended,
                    completed_episodes=ended,
                    pass_fraction=1.0,
                )
            )
        assert dynamic_heights == set(m.HEIGHTS)
        assert turn_heights == push_heights == {0.25, 0.34, 0.40}
        assert sum(r["slot_count"] for r in rows if m.is_push_purpose(r["purpose"])) > 144
        assert sum(r["slot_count"] for r in rows if "_modal" in r["purpose"]) >= 48
        state, decision = course.advance(
            state,
            dict(version=RESPONSE_VERSION, stage_revision=stage["id"], rows=rows),
            update,
            envs=4096,
        )
        assert decision["retention_gate"]["status"] == "PASSED"
    assert state["levels"] == {key: len(values) - 1 for key, values in config["targets"].items()}


def test_v10_height_delays_both_native_command_and_response_clock():
    rt = UnifiedRuntime.__new__(UnifiedRuntime)
    rt.maneuver = rt.outcome = True
    rt.axis = torch.tensor([u.DYNAMIC, u.DYNAMIC, u.SLOPE])
    rt.progress = Progress(3, device="cpu", outcome=True, zero_speed=True, maneuver=True)
    rt.wave = torch.zeros(3, 4)
    rt.dynamic_kind = torch.tensor([0, 0, 1])
    target = torch.tensor([[1.5, 0], [-1.5, 0], [-1.5, 0]])
    goal = torch.tensor([0.25, 0.40, 0.34])
    rt.env = SimpleNamespace(
        command_index=torch.arange(3), target_xy=target, maneuver_goal_height=goal
    )
    rt.matrix = SimpleNamespace(push_ids=torch.zeros(0, dtype=torch.long), push_end=660)
    start, end = rt.scoring_bounds()
    torch.testing.assert_close(start, torch.tensor([7.5, 6.0, 1.0]))
    torch.testing.assert_close(end, start + 12.0)
    a, _ = rt.command(torch.full((3,), 6.49), target, goal)
    b, _ = rt.command(torch.tensor([8.0, 6.5, 3.5]), target, goal)
    torch.testing.assert_close(a[:2, 0], torch.zeros(2))
    torch.testing.assert_close(b[:, 0], target[:, 0])
    torch.testing.assert_close(b[:, 2], goal)
    response = DynamicResponse(2, device="cpu", zero_speed=True)
    # A positive and a negative initial command with identical braking coast.
    for relative_tick in range(450, 460):
        absolute = torch.tensor([650, 500]) + relative_tick
        response.observe(
            ticks=rt.dynamic_clock(absolute, goal[:2]),
            kind=torch.zeros(2, dtype=torch.long),
            target=target[:2, 0],
            command=torch.zeros(2),
            actual=torch.tensor([0.5, -0.5]),
            posture=torch.zeros(2, 10),
            valid=torch.ones(2, dtype=torch.bool),
        )
    assert response.brake_travel[0, 1] == pytest.approx(0.05)
    torch.testing.assert_close(response.brake_travel[0], response.brake_travel[1])
    assert not response.overshoot.any()


@pytest.mark.parametrize("training", [True, False])
def test_v10_drift_duration_scores_only_dr050_training_retention(training):
    e = environment()
    e.stage_spec.update(
        command_program_version=m.MANEUVER_PROGRAM,
        cohort_keys=[[0, 0, 0.34, 0.25, 0, "anchor_low_stand025_0"]],
        commands=[[0, 0]],
        goal_heights_m=[0.25],
        cohort_purposes=["anchor_low_stand025_0"],
        identified_profiles=[0],
        maneuver_tasks=["low_stand025"],
        slot_counts=[2],
        sampling_slots=[0, 0],
    )
    e.curriculum_training = training
    e.command_index.zero_()
    e.student_actor_valid[:] = True
    e.standing_snapshot = torch.zeros(2, 10)
    e.motion_action_command[:, 2] = e.maneuver_goal_height[:] = e.recovery_snapshot[:, 6] = 0.25
    e.target_xy = e.motion_action_command[:, :2]
    e.motion_timing = SimpleNamespace(dr=SimpleNamespace(profiles=torch.zeros(2, dtype=torch.long)))
    no = torch.zeros(2, dtype=torch.bool)
    axis = torch.zeros(2, dtype=torch.long)
    p = Progress(2, device="cpu", progressive=True, outcome=True, zero_speed=True, maneuver=True)
    for step in range(10):
        speed = torch.tensor([0.46, 0.46 if step != 5 else 0.45])
        p.observe(
            tick=step * 10,
            step=torch.full((2,), step + 1),
            axis=axis,
            command=e.motion_action_command,
            target=e.target_xy,
            goals=e.maneuver_goal_height,
            valid=~no,
            ended_bad=no,
            score_window=~no,
            posture=e.standing_snapshot,
            height=e.maneuver_goal_height,
            clearance=torch.ones(2),
            linear=torch.stack((speed, torch.zeros(2)), -1),
            yaw_rate=torch.zeros(2),
            position=torch.zeros(2),
            weight=torch.ones(2),
            load=torch.full((2, 2), 5.0),
        )
    e.motion_unified = SimpleNamespace(
        axis=axis,
        dynamic_rows=lambda: no,
        scoring_bounds=lambda: (torch.full((2,), 9.5), torch.full((2,), 31.0)),
        dynamic_clock=lambda t, _: t,
        dynamic_kind=torch.zeros(1, dtype=torch.long),
        relaxed_retention=torch.ones(1, dtype=torch.bool),
        progress=p,
        matrix=SimpleNamespace(
            push_ids=torch.zeros(0, dtype=torch.long),
            push_end=660,
            push_time=torch.zeros(2),
            push_mask=no,
            curb_pass=no,
            native_hit=no,
        ),
        modes=lambda c: u.modes(c, axis, asymmetric=no, is_flat=~no, progressive=True),
    )
    s = episode_class(object, version=RESPONSE_VERSION)(e)
    s.n[:] = 2999
    s.hold[:] = s.sums[:, 0] = 1999
    s.observe_final((no, ~no))
    row = s.export(100)["rows"][0]
    assert row["pass_fraction"] == (0.5 if training else 0.0)
    drift = row["standing_drift"]
    assert drift["peak_failed_episodes"] == (1 if training else 2)
    assert drift["mean_scored_peak_mps"] == pytest.approx(0.46)
    assert drift["mean_time_above_045_s"] == pytest.approx(0.095)
    assert drift["mean_longest_above_045_s"] == pytest.approx(0.075)
    p.reset(torch.tensor([0]), 100, torch.zeros(1))
    assert not p.drift_longest[0].any()
    assert p.scored_drift_peak[0] == 0


def test_holdout_must_match_the_actor_and_pass_before_zero_update_binding(tmp_path):
    from native_stand.artifacts.io import file_sha256, write_json
    from native_stand.artifacts.motion_actor_admission import _check_frozen_holdout
    from native_stand.artifacts.runtime_paths import RuntimePaths

    def reference(name, value):
        path = write_json(tmp_path / name, value)
        return dict(path=str(path), sha256=file_sha256(path))

    original = dict(path="original.pt", sha256="1" * 64)
    actor = dict(path=str(tmp_path / "actor.pt"), sha256="2" * 64)
    contract = dict(path=str(tmp_path / "contract.json"), sha256="3" * 64)
    freeze = reference("freeze.json", {"actor": original})
    final = dict(
        freeze=freeze,
        version="motion050_wide_external_independent_final_v1",
        accepted=True,
        full_declared_matrix_passed=True,
        successful_pairing=True,
        feedback_used_for_training_or_selection=False,
        ppo_updates=0,
    )
    handoff = dict(
        version="motion050_wide_actor_only_handoff_v1",
        stage="VERIFIED_ACTOR_SEED_ONLY",
        architecture=[31, 2048, 1024, 512, 6],
        actor=actor,
        output_contract=contract,
        candidate_freeze=freeze,
        original_student=original,
        independent_final=reference("final.json", final),
    )
    record = dict(
        source=actor,
        output_contract=contract,
        independent_holdout=reference("handoff.json", handoff),
    )
    paths = RuntimePaths.from_assets({})
    _check_frozen_holdout(record, paths)
    with pytest.raises(ValueError, match="matching accepted independent holdout"):
        _check_frozen_holdout({**record, "source": {**actor, "sha256": "4" * 64}}, paths)
    final["accepted"] = False
    handoff["independent_final"] = reference("not_accepted.json", final)
    record["independent_holdout"] = reference("not_accepted_handoff.json", handoff)
    with pytest.raises(ValueError, match="matching accepted independent holdout"):
        _check_frozen_holdout(record, paths)


def test_explicit_not_accepted_warm_start_verifies_all_five_files(tmp_path):
    from native_stand.artifacts.io import file_sha256, write_json
    from native_stand.artifacts.motion_actor_admission import WARM_START_AUTH, _check_frozen_holdout
    from native_stand.artifacts.runtime_paths import RuntimePaths

    def ref(path):
        return dict(path=str(path), sha256=file_sha256(path))

    original, actor, contract = [tmp_path / k for k in ("student.pt", "actor.pt", "contract.json")]
    for path in (original, actor, contract):
        path.write_text(path.name)
    freeze = ref(
        write_json(
            tmp_path / "freeze.json",
            dict(
                actor=ref(original),
                authorization={"PPO_updates": 0, "BC_rounds": 0},
                final_feedback_for_training=False,
                final_feedback_for_selection=False,
            ),
        )
    )
    final_path = tmp_path / "final.json"
    final = dict(
        version="motion050_wide_external_independent_final_v1",
        freeze=freeze,
        accepted=False,
        full_declared_matrix_passed=False,
        ppo_updates=0,
        bc_rounds=0,
        successful_pairing=True,
        feedback_used_for_training_or_selection=False,
        fixed_checkpoint_closed_loop=True,
        parent_unchanged=True,
    )
    write_json(final_path, final)
    handoff_path = tmp_path / "handoff.json"
    handoff = dict(
        version="motion050_wide_actor_only_handoff_v1",
        stage="VERIFIED_ACTOR_SEED_ONLY",
        architecture=[31, 2048, 1024, 512, 6],
        actor=ref(actor),
        output_contract=ref(contract),
        candidate_freeze=freeze,
        original_student=ref(original),
        independent_final=ref(final_path),
        ppo_updates=0,
        bc_rounds=0,
        ppo_authorization=0,
        full_declared_matrix_passed=False,
        accepted_for_deployment=False,
    )
    write_json(handoff_path, handoff)
    record = dict(
        source=ref(actor),
        output_contract=ref(contract),
        independent_holdout=ref(handoff_path),
        remaining_formal_updates=8749,
    )
    paths = RuntimePaths.from_assets({})
    with pytest.raises(ValueError, match="matching accepted independent holdout"):
        _check_frozen_holdout(record, paths)
    auth_path = tmp_path / "user_authorization.json"

    def authorize():
        record["independent_holdout"] = ref(handoff_path)
        write_json(
            auth_path,
            dict(
                version=WARM_START_AUTH,
                decision="USER_EXPLICITLY_AUTHORIZED",
                course=m.MANEUVER_COURSE,
                status="NOT_ACCEPTED",
                actor=record["source"],
                original_student=ref(original),
                output_contract=record["output_contract"],
                handoff=record["independent_holdout"],
                independent_final=ref(final_path),
                conditional_remaining_formal_updates=8749,
            ),
        )
        record["warm_start"] = dict(status="NOT_ACCEPTED", authorization=ref(auth_path))

    authorize()
    assert _check_frozen_holdout(record, paths)["accepted_for_deployment"] is False
    for path in (actor, original, contract, handoff_path, final_path):
        original_bytes = path.read_bytes()
        path.write_bytes(original_bytes + b"\n")
        with pytest.raises(ValueError, match="dependency SHA differs"):
            _check_frozen_holdout(record, paths)
        path.write_bytes(original_bytes)
    final["feedback_used_for_training_or_selection"] = True
    write_json(final_path, final)
    handoff["independent_final"] = ref(final_path)
    write_json(handoff_path, handoff)
    authorize()
    with pytest.raises(ValueError, match="matching accepted independent holdout"):
        _check_frozen_holdout(record, paths)


@pytest.mark.parametrize("descent_fields_present", [False, True])
def test_slope_contact_pairs_reduce_raw_loads_without_downhill_geometry(
    monkeypatch, descent_fields_present
):
    import sys

    wp = pytest.importorskip("warp")

    from native_stand.simulation.isaac.motion_downhill_contacts import ContactPairs

    wp.init()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: None)
    monkeypatch.setattr(wp, "stream_from_torch", lambda _stream: None)
    names = ["wheel_a", "wheel_b", "chassis"]
    prims = [f"/World/envs/env_1/Robot/{name}" for name in names]
    view = SimpleNamespace(
        sensor_paths=prims,
        filter_paths=[["/World/envs/env_1/grade"]] * len(prims),
        sensor_count=len(prims),
        filter_count=1,
        max_contact_data_count=48,
    )

    def contact_data(*, dt):
        assert dt == 0.001

        def array(x, dtype):
            return wp.array(x, dtype=dtype, device="cpu")

        return (
            array([[25.0], [30.0], [4.0]], wp.float32),
            array([[0.0, 0.0, 0.0]] * 3, wp.float32),
            array([[0.0, 0.0, 1.0]] * 3, wp.float32),
            array([[-0.001], [-0.002], [0.0]], wp.float32),
            array([[1], [1], [1]], wp.uint32),
            array([[0], [1], [2]], wp.uint32),
        )

    view.get_contact_data = contact_data
    factory = SimpleNamespace(create_rigid_contact_view=lambda *_a, **_kw: view)
    monkeypatch.setitem(
        sys.modules,
        "isaaclab_physx.physics",
        SimpleNamespace(PhysxManager=SimpleNamespace(get_physics_sim_view=lambda: factory)),
    )
    env = SimpleNamespace(
        sensor=SimpleNamespace(body_names=names, body_physx_view=SimpleNamespace(prim_paths=prims)),
        wheel_sensor_ids=[0, 1],
        scene=SimpleNamespace(env_origins=torch.zeros(2, 3)),
        device="cpu",
        physics_dt=0.001,
        motion_matrix_readback={},
    )
    if descent_fields_present:
        env.motion_downhill_risers = torch.tensor([1, 3])
    pairs = ContactPairs(
        env, torch.tensor([1]), custom_collider=lambda slot: f"/World/envs/env_{slot}/grade"
    )
    tread_loads, body, guide, invalid = pairs.read()
    assert not tread_loads.any() and not invalid.any() and not guide.any()
    torch.testing.assert_close(pairs.main_raw, torch.tensor([[25.0, 30.0]]))
    torch.testing.assert_close(pairs.min_gap, torch.tensor([-0.002]))
    torch.testing.assert_close(body, torch.tensor([4.0]))
    assert pairs._risers.tolist() == [0]
    assert env.motion_matrix_readback["contact_pairs"]["includes_only_own_lane"]


def test_slope_full_uses_dynamic_coverage_at_1500_steps():
    e = environment()
    names = ["focus_slope_ramp_0_grade_1_ramp_-1", "focus_slope_ramp_0_grade_1_ramp_0"]
    e.stage_spec.update(
        command_program_version=m.MANEUVER_PROGRAM,
        commands=[[1.0, 0.0]] * 2,
        cohort_keys=[[name] for name in names],
        cohort_purposes=names,
        maneuver_tasks=["slope_ramp"] * 2,
        terrain_families=["grade"] * 2,
        sampling_slots=[0, 1],
    )
    e.student_actor_valid[:] = True
    e.standing_snapshot = torch.zeros(2, 10)
    e.motion_flat_terrain = torch.zeros(2, dtype=torch.bool)
    e.target_xy = torch.tensor([[1.0, 0.0]] * 2)
    e.motion_timing = SimpleNamespace(tick=0, dr=SimpleNamespace(profiles=torch.tensor([-1, 0])))
    not_done = torch.zeros(2, dtype=torch.bool)
    rt = UnifiedRuntime.__new__(UnifiedRuntime)
    rt.env = e
    rt.maneuver = rt.outcome = True
    rt.progressive = False
    rt.height_turn = None
    rt.relaxed_retention = not_done
    rt.axis = torch.full((2,), u.SLOPE)
    rt.wave = torch.zeros(2, 4)
    rt.dynamic_kind = torch.ones(2, dtype=torch.long)
    rt.progress = Progress(2, device="cpu", outcome=True, zero_speed=True, maneuver=True)
    rt.matrix = SimpleNamespace(
        push_ids=torch.zeros(0, dtype=torch.long),
        push_end=660,
        push_time=torch.zeros(2),
        push_mask=not_done,
        native_hit=not_done,
        curb_pass=not_done,
    )
    e.motion_unified = rt
    s = episode_class(object, version=RESPONSE_VERSION)(e)
    start, end = rt.scoring_bounds()
    assert start.tolist() == [1.0, 1.0] and end.tolist() == [13.0, 13.0]
    steps = e.rise_hold.episode.steps
    for step in range(1, 1501):
        steps[:] = step
        age = (steps - 1) * 0.01
        e.motion_action_command, _ = rt.command(age, e.target_xy, e.maneuver_goal_height)
        e.recovery_snapshot[:, 7] = e.motion_action_command[:, 0]
        # A second otherwise identical row drops enough in-window samples to be incomplete.
        e.student_actor_valid[1] = not 200 <= step < 300
        s.observe_final((not_done, ~not_done if step == 1500 else not_done))
    assert s.hold[0] == 1201
    assert s.dynamic_response.count[0, 0] == 1200
    assert s.complete.tolist() == [1, 0]
    assert s.passed.tolist() == [1, 0]


def test_explicit_spin_launch_waiver_never_accepts_an_incomplete_or_standing_row():
    from native_stand.artifacts.motion_actor_admission import _baseline_cohort_passes

    row = dict(profile=0, ended=16, full=16, passed=5, status="FAILED")
    key = "anchor_yaw_positive_0"
    assert not _baseline_cohort_passes(key, row, ())
    assert _baseline_cohort_passes(key, row, (key,))
    assert not _baseline_cohort_passes(key, {**row, "full": 15}, (key,))
    assert not _baseline_cohort_passes(key, {**row, "profile": -1}, (key,))
    assert not _baseline_cohort_passes("anchor_low_stand025_0", row, (key,))


def test_material_restart_binds_latest_full_point_without_refunding_updates(tmp_path):
    from native_stand.artifacts.branch_initialization import CONTINUED_COURSE, read_branch
    from native_stand.artifacts.io import file_sha256, write_json

    def reference(name, value):
        path = tmp_path / name
        write_json(path, value)
        return dict(path=str(path), sha256=file_sha256(path))

    error = "RuntimeError('Final wheel material does not match its verified native assignment')"
    checkpoint = reference("checkpoints/model_update_300.pt", {"identity": "complete"})
    update = 300
    used = 314
    historical = 1251
    run = reference(
        "run.json",
        dict(
            run_id=tmp_path.name,
            logical_run_id="settled-donor",
            config=dict(
                task="motion",
                algorithm="ppo",
                backend="isaac",
                assets=dict(historical_online_updates=historical, original_online_limit=10000),
                curriculum=dict(version=m.MANEUVER_COURSE),
                limits=dict(smoke_updates=0, formal_updates=8749),
                storage=dict(checkpoint_every_updates=100),
            ),
        ),
    )
    state = reference(
        "state.json",
        dict(
            run_id=tmp_path.name,
            status="FAILED",
            failure=error,
            attempt_id="previous",
            updates_used=used,
            latest_model=dict(
                checkpoint=checkpoint["path"], sha256=checkpoint["sha256"], update=update
            ),
        ),
    )
    budget = reference(
        "budget.json",
        dict(
            authorized=True,
            limits=dict(smoke=0, formal=8749),
            used=dict(smoke=0, formal=used),
            attempts=dict(
                previous=dict(status="FAILED", stage="formal", updates=used, reason=error)
            ),
        ),
    )
    failure = dict(
        reference(
            "engine_failure.json",
            dict(error=error, updates_used=used, reported_before_application_shutdown=True),
        ),
        charged_without_checkpoint=14,
    )
    settlement = reference(
        "settlement.json",
        dict(
            state=state,
            budget=budget,
            consumed_total=historical + used,
            retired_remaining_updates=0,
            material_failure=failure,
        ),
    )
    contract = reference("output_contract.json", {"version": "050/80"})
    binding = reference("center_binding.json", {"version": "original-center"})
    record = dict(
        version=CONTINUED_COURSE,
        branch="motion",
        branch_updates=0,
        budget_status="MOTION_TRAINING",
        source=dict(checkpoint, model_local_update=update, full_checkpoint=True),
        source_run=run,
        observed_state=state,
        observed_budget=budget,
        output_contract=contract,
        center_binding=binding,
        material_failure=failure,
        settlement=settlement,
        preserve_course=True,
        source_model_online_updates=historical + update,
        rolled_back_updates_not_refunded=True,
        authorization_spent_updates=historical + used,
        shared_remaining_updates=8435,
    )
    bound = read_branch({"branch_initialization": reference("branch.json", record)})
    assert bound["selected"]["model_local_update"] == 300
    assert bound["authorization_spent_updates"] == 1565
    assert bound["shared_remaining_updates"] == 8435
    record["material_failure"] = dict(failure, charged_without_checkpoint=0)
    with pytest.raises(ValueError, match="settled latest v10 checkpoint"):
        read_branch({"branch_initialization": reference("refunded.json", record)})
