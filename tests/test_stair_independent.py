"""CPU consumers for standalone V4 Stair handoff, PPO and complete resume."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from native_stand.artifacts.checkpoint import load_actor_source, load_source, save_full
from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json
from native_stand.artifacts.model_refs import ModelIndex
from native_stand.experiments.config import InitializationConfig, job_from_record, load_job_config
from native_stand.experiments.worker import _execute_stage
from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
from native_stand.recovery.domain import Mode
from native_stand.simulation import dispatch
from native_stand.simulation.isaac.stair_backend import validate_job
from native_stand.simulation.isaac.stair_skill import StairSkill, StairStepFault, heading_from_quat
from native_stand.simulation.isaac.stair_training import StairAdapter, TrainingEnvironment
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.spec import WIDE_OUTPUT_VERSION
from native_stand.tasks.registry import build_task_from_registry
from native_stand.tasks.stair import handoff_hold, landing_settle, motion_receive
from native_stand.tasks.stair.course import MINIMUM_IMPACTS, REVIEW_EVERY, Course
from native_stand.tasks.stair.observations import (
    PRIVILEGED_FIELDS,
    actor_input,
    center_height,
    critic_input,
)
from native_stand.tasks.stair.progress import Progress
from native_stand.tasks.stair.spec import (
    ACTOR_DIM,
    APPROACH_SECONDS,
    ATOMIC_ACTION,
    ATOMIC_COURSE,
    ATOMIC_FAST_COURSE,
    ATOMIC_FAST_REWARD,
    ATOMIC_REWARD,
    ATOMIC_ROLLING_COURSE,
    ATOMIC_ROLLING_REWARD,
    ATOMIC_STAND_HEIGHT,
    CRITIC_DIM,
    EDGE_CATCH_CONTINUATION,
    EDGE_CATCH_COURSE,
    EDGE_CATCH_REWARD,
    FAULT_CONTINUATION,
    GRANT_CONTINUATION,
    MOTION_RECEIVE_COURSE,
    MOTION_RECEIVE_DENSE_COURSE,
    MOTION_RECEIVE_DENSE_REWARD,
    MOTION_RECEIVE_DENSE_TRANSFER,
    MOTION_RECEIVE_EARLY_COURSE,
    MOTION_RECEIVE_EARLY_REWARD,
    MOTION_RECEIVE_EARLY_TRANSFER,
    MOTION_RECEIVE_HOLD_COURSE,
    MOTION_RECEIVE_HOLD_GRANT,
    MOTION_RECEIVE_HOLD_REWARD,
    MOTION_RECEIVE_QUICK_TUCK_COURSE,
    MOTION_RECEIVE_QUICK_TUCK_REWARD,
    MOTION_RECEIVE_QUICK_TUCK_TRANSFER,
    MOTION_RECEIVE_REWARD,
    MOTION_RECEIVE_REWARDS,
    MOTION_RECEIVE_SETTLE_COURSE,
    MOTION_RECEIVE_SETTLE_GRANT,
    MOTION_RECEIVE_SETTLE_REWARD,
    MOTION_RECEIVE_SYM_COURSE,
    MOTION_RECEIVE_SYM_REWARD,
    MOTION_RECEIVE_SYM_TRANSFER,
    MOTION_RECEIVE_TRANSFER,
    NEW_COURSE,
    NEW_REWARD,
    PHYSICS_DT,
    POST_CLEAR_CONTINUATION,
    POST_CLEAR_REWARD,
    RECENTER_COURSE,
    RECENTER_REWARD,
    SERIAL_CONTINUATION,
    SHORT_TREAD_GRANT_KEY,
    SHORT_TREAD_GRANT_VERSION,
    SHORT_TREAD_STOP_COURSE,
    SHORT_TREAD_STOP_REWARD,
    STAND_HEIGHT,
    STAND_TICKS,
    TREAD_COURSE,
    TREAD_REWARD,
    TREAD_TICKS,
    TUCK_ACTION,
)

FROZEN_TEST_SCOPE = "PORTABLE"
RECIPE = Path(__file__).resolve().parents[1] / "configs/jobs/stair020_handoff_prepared.json"
TREAD_RECIPE = RECIPE.with_name("stair020_tread_support_prepared.json")
RECENTER_RECIPE = RECIPE.with_name("stair020_recenter_prepared.json")
NEW_RECIPE = RECIPE.with_name("new_stair_ppo_prepared.json")
ATOMIC_RECIPE = RECIPE.with_name("stair_atomic025_prepared.json")
POST_CLEAR_RECIPE = RECIPE.with_name("stair_atomic025_recenter_prepared.json")
EDGE_CATCH_RECIPE = RECIPE.with_name("stair_atomic025_edge_catch_prepared.json")
SHORT_TREAD_STOP_RECIPE = RECIPE.with_name("stair_atomic025_short_tread_stop_prepared.json")
MOTION_RECEIVE_RECIPE = RECIPE.with_name("stair_atomic025_motion_receive_prepared.json")
DENSE_RECEIVE_RECIPE = RECIPE.with_name("stair_atomic025_motion_receive_dense_prepared.json")
SYM_RECEIVE_RECIPE = RECIPE.with_name("stair_atomic025_motion_receive_sym_prepared.json")
EARLY_RECEIVE_RECIPE = RECIPE.with_name("stair_atomic025_early_handoff_prepared.json")
QUICK_TUCK_RECIPE = RECIPE.with_name("stair_atomic025_quick_tuck_stick_prepared.json")
SETTLE_RECIPE = RECIPE.with_name("stair_atomic025_settle_early_support_prepared.json")
HOLD_RECIPE = RECIPE.with_name("stair_atomic025_handoff_hold_prepared.json")


def physical(n=2):
    empty = torch.zeros(n)
    return dict(
        wheel_riser_N=torch.zeros(n, 2),
        wheel_top_N=torch.zeros(n, 2),
        wheel_up_N=torch.full((n, 2), 20.0),
        invalid_pairs=torch.zeros(n, dtype=torch.bool),
        speed_forward_mps=empty + 0.65,
        planar_speed_mps=empty + 0.65,
        angular_speed_rad_s=empty.clone(),
        tilt_speed_rad_s=empty.clone(),
        leg_length_m=torch.full((n, 2), 0.36),
        leg_rear_m=torch.zeros(n, 2),
        leg_up_m=torch.full((n, 2), -0.36),
        wheel_bottom_rel_tread_m=torch.full((n, 2), -0.20),
        wheel_front_rel_edge_m=torch.full((n, 2), 0.0),
        wheel_rear_rel_edge_m=torch.full((n, 2), -0.12),
        whole_rear_rel_edge_m=empty - 0.12,
        body_height_rel_tread_m=empty + 0.2,
        angles_rad=torch.zeros(n, 2),
        heading_rad=empty.clone(),
        wheel_motor_fraction=torch.zeros(n, 2),
        wheel_fore_offset_m=torch.full((n, 2), -0.31),
        other_up_N=empty + 120,
        guide_top_N=empty.clone(),
        chassis_top_N=empty.clone(),
        chassis_up_N=empty.clone(),
        vertical_speed_mps=empty.clone(),
        other_tread_top_N=empty.clone(),
        receive_wheel_to_root_m=torch.full((n, 2), 0.25),
        receive_swing_rad=torch.zeros((n, 2)),
    )


@pytest.mark.parametrize(
    "recipe",
    [
        RECIPE,
        TREAD_RECIPE,
        RECENTER_RECIPE,
        NEW_RECIPE,
        ATOMIC_RECIPE,
        POST_CLEAR_RECIPE,
        EDGE_CATCH_RECIPE,
        SHORT_TREAD_STOP_RECIPE,
        MOTION_RECEIVE_RECIPE,
        DENSE_RECEIVE_RECIPE,
        SYM_RECEIVE_RECIPE,
        EARLY_RECEIVE_RECIPE,
        QUICK_TUCK_RECIPE,
        SETTLE_RECIPE,
        HOLD_RECIPE,
    ],
)
def test_registry_plan_rejects_wrong_contract_or_backend_and_disallows_eval(recipe):
    job = load_job_config(recipe)
    validate_job(job)
    expected = {
        NEW_RECIPE: 49,
        ATOMIC_RECIPE: 31,
        POST_CLEAR_RECIPE: 31,
        EDGE_CATCH_RECIPE: 31,
        SHORT_TREAD_STOP_RECIPE: 31,
        MOTION_RECEIVE_RECIPE: 31,
        DENSE_RECEIVE_RECIPE: 31,
        SYM_RECEIVE_RECIPE: 31,
        EARLY_RECEIVE_RECIPE: 31,
        QUICK_TUCK_RECIPE: 31,
        SETTLE_RECIPE: 31,
        HOLD_RECIPE: 31,
    }.get(recipe, ACTOR_DIM)
    assert build_task_from_registry(job).actor_dim == expected
    # A real worker reads the serialized run record, not the CLI config object.
    worker_job = job_from_record(json.loads(json.dumps(job.as_run_record())))
    assert build_task_from_registry(worker_job).actor_dim == expected
    assert dispatch.execution_service(job)["module"].endswith("stair_backend")
    wrong = replace(job, action=replace(job.action, version=WIDE_OUTPUT_VERSION))
    assert dispatch.execution_service(wrong)["service"] == "unsupported"
    wrong_backend = replace(
        job, backend="mujoco", storage=replace(job.storage, background_checkpoints=False)
    )
    assert dispatch.execution_service(wrong_backend)["service"] == "unsupported"
    with pytest.raises(dispatch.DispatchError, match="仅接入训练"):
        dispatch.require_supported(job, "evaluate")
    with pytest.raises(ValueError, match="25D"):
        validate_job(replace(job, model=replace(job.model, interface="multiskill_mcu_v2")))


def test_stair_window_and_ownership_reach_shared_metrics(tmp_path):
    from native_stand.artifacts.metrics import MetricsWriter

    path = tmp_path / "metrics.jsonl"
    writer = MetricsWriter(path, every_updates=5, tensorboard=False)
    row = {
        "update": 50,
        "stair_owned_samples": 20,
        "non_stair_samples": 12,
        "frozen_motion_catchup_steps": 4,
        "stair_ended_episodes": [{"impact": 3}],
        "stair_training_window": {"decision": "UNKNOWN"},
        "stair_startup_gate": {"gate": "actor_landing", "passed": True},
        "stair_settled_telemetry": {"trained_fore_asym_m": {"count": 3, "median": 0.13}},
    }
    assert writer.write(row)
    assert json.loads(path.read_text()) == row


def test_actor_blind_to_true_stair_columns_and_keeps_motion_proprio_and_previous():
    motion = torch.linspace(-0.3, 0.4, 31).expand(2, -1)
    different_commands = motion.clone()
    different_commands[:, 22:] += 8
    age, height = torch.tensor([0.0, 2.0]), torch.tensor([0.4, 0.34])
    actor = actor_input(motion, age, height)
    assert actor.shape == (2, ACTOR_DIM)
    assert torch.equal(actor[:, :22], motion[:, :22])
    assert torch.equal(actor, actor_input(different_commands, age, height))
    priv = {name: torch.zeros(2, n) for name, n, _ in PRIVILEGED_FIELDS}
    v4 = torch.zeros(2, 511)
    first = critic_input(v4, actor, priv)
    priv["wheel_riser_N"][0, 1] = 45.0
    second = critic_input(v4, actor, priv)
    assert first.shape == (2, CRITIC_DIM)
    assert (first != second).sum() == 1
    assert second.max().item() == pytest.approx(max(actor.max().item(), 0.45))


def test_low_speed_wall_triggers_once_and_only_next_control_can_earn_tuck():
    p = Progress(2, "cpu")
    x = physical()
    x["wheel_top_N"][1] = 60  # Even a TOP hit doesn't switch a policy.
    motion = torch.tensor([True, True])
    no_stair = torch.tensor([False, False])
    p.observe(x, approach=motion, stair=no_stair)
    assert not p.impact.any()
    x["wheel_riser_N"][0, 0] = 6
    p.observe(x, approach=motion, stair=no_stair)
    assert p.impact.tolist() == [True, False]
    assert p.impact_speed[0].item() == pytest.approx(0.65)
    assert not p.reward.any()
    anchor = p.anchor_length.clone()
    x["leg_length_m"] -= 0.05
    x["leg_rear_m"] += 0.03
    x["wheel_bottom_rel_tread_m"] += 0.06
    p.observe(x, approach=~p.impact, stair=p.impact)
    assert p.reward[0] > 0
    assert p.reward[1] == 0
    assert torch.equal(p.anchor_length, anchor)
    assert p.tuck_lift[0].all()
    old = p.stair_ticks[0].clone()
    p.reset(torch.tensor([1]), level=2)
    assert p.stair_ticks[0] == old and p.impact[0] and not p.impact[1]
    assert p.course_level.tolist() == [0, 2]


def test_standing_after_true_top_support_and_continuous_quality():
    p = Progress(2, "cpu")
    x = physical()
    x["wheel_riser_N"].fill_(8)
    motion = torch.ones(2, dtype=torch.bool)
    p.observe(x, approach=motion, stair=~motion)
    x["wheel_riser_N"].zero_()
    x["wheel_top_N"][0] = 14
    x["wheel_rear_rel_edge_m"].fill_(0.12)
    x["wheel_bottom_rel_tread_m"].zero_()
    x["whole_rear_rel_edge_m"].fill_(0.04)
    x["body_height_rel_tread_m"].fill_(STAND_HEIGHT)
    x["planar_speed_mps"].zero_()
    p.hold[0] = STAND_TICKS - 2
    p.observe(x, approach=~motion, stair=motion)
    assert p.hold.tolist() == [STAND_TICKS - 1, 0]
    x["angles_rad"][0, 1] = 0.12
    p.observe(x, approach=~motion, stair=motion)
    assert p.hold.tolist() == [0, 0]
    x["angles_rad"].zero_()
    p.hold[0] = STAND_TICKS - 1
    p.observe(x, approach=~motion, stair=motion)
    done, success = p.finish(~motion, controlled=motion)
    assert done.tolist() == success.tolist() == [True, False]
    row = p.drain_counts()[0]
    assert row[:5] == [1, 1, 0, 1, 1]
    assert p.reward[0] >= 5


def test_tread_reward_requires_unbroken_bilateral_load_and_keeps_critic_history():
    p = Progress(2, "cpu", reward_version=TREAD_REWARD)
    old = Progress(2, "cpu")
    x = physical()
    motion = torch.ones(2, dtype=torch.bool)
    x["wheel_riser_N"].fill_(6)
    for progress in (p, old):
        progress.observe(x, approach=motion, stair=~motion)
        assert not progress.reward.any()
    x["wheel_riser_N"].zero_()
    x["leg_length_m"] -= 0.06
    x["leg_rear_m"] += 0.05
    x["leg_up_m"] += 0.06
    x["wheel_bottom_rel_tread_m"] += 0.10
    for progress in (p, old):
        progress.observe(x, approach=~motion, stair=motion)
    assert p.reward[0] > 0 and p.tread.hints.all()
    assert torch.equal(p.best, old.best)  # The checkpoint Critic's input columns stay stable.

    x["wheel_rear_rel_edge_m"].fill_(0.04)
    x["wheel_bottom_rel_tread_m"].zero_()
    p.observe(x, approach=~motion, stair=motion)
    assert p.crossed.all() and not p.tread.peak.any()
    for wheel in (0, 1, 0, 1):
        x["wheel_top_N"].zero_()
        x["wheel_top_N"][:, wheel] = 40.0
        p.observe(x, approach=~motion, stair=motion)
    assert not p.tread.dwell.any()

    x["wheel_top_N"].fill_(14.0)
    for _ in range(TREAD_TICKS - 1):
        p.observe(x, approach=~motion, stair=motion)
    assert not p.tread.held.any()
    x["wheel_top_N"][1, 1] = 0  # One missing 1 ms sample breaks the second row only.
    p.begin_policy_step()
    p.observe(x, approach=~motion, stair=motion)
    assert p.tread.dwell.tolist() == [TREAD_TICKS, 0]
    assert p.tread.held.tolist() == [True, False]
    assert p.reward[0] >= 3.0 and p.reward[1] == 0
    p.begin_policy_step()
    p.observe(x, approach=~motion, stair=motion)
    assert not p.reward.any()

    done, stood = p.finish(motion, controlled=motion)
    assert done.all() and not stood.any()  # Load transfer is a separate training milestone.
    row = dict(zip(p.fields, p.drain_counts()[0], strict=True))
    assert row["crossed"] == row["dual_tread_touch"] == 2
    assert row["dual_tread_held"] == 1
    p.reset(torch.tensor([0]), level=1)
    assert p.tread.peak.tolist() == [0, TREAD_TICKS - 1]
    assert not p.tread.held.any()


def test_tread_course_confirms_load_before_standing_and_restores_its_own_window():
    course = Course(TREAD_COURSE)
    geometric_only = [100, 100, 100, 100, 0, 200.0, 0, 0, 0.0, 100, 100, 100]
    support = [100, 100, 100, 100, 0, 200.0, 80, 55, 10.0, 100, 100, 100]
    empty = [0] * len(support)
    course.record([geometric_only, empty, empty])
    assert course.review(50)["next_level"] == 0 and course.streak == 0
    course.record([support, empty, empty])
    assert course.review(100)["next_level"] == 0 and course.streak == 1
    state = json.loads(json.dumps(course.state_dict()))
    resumed = Course(TREAD_COURSE)
    resumed.restore(state)
    resumed.record([support, empty, empty])
    review = resumed.review(150)
    assert review["gate"] == "dual_tread_held" and review["next_level"] == 1
    resumed.record([empty, support, empty])
    review = resumed.review(200)
    assert review["gate"] == "stood" and review["next_level"] == 1


def test_recenter_rewards_repositioning_but_requires_real_main_wheel_support_for_success():
    p = Progress(2, "cpu", reward_version=RECENTER_REWARD)
    x = physical()
    active = torch.ones(2, dtype=torch.bool)
    x["wheel_riser_N"].fill_(6)
    p.observe(x, approach=active, stair=~active)
    assert p.recenter.wall_impulse.tolist() == pytest.approx([0.012, 0.012])
    x["wheel_riser_N"].zero_()
    x["wheel_top_N"].fill_(25)
    x["wheel_rear_rel_edge_m"].fill_(0.05)
    x["wheel_bottom_rel_tread_m"].zero_()
    x["whole_rear_rel_edge_m"].fill_(0.10)
    x["angles_rad"][:, 0] = -0.51
    for _ in range(TREAD_TICKS):
        p.observe(x, approach=~active, stair=active)
    assert p.tread.held.all() and p.recenter.recovery.all()
    assert not p.recenter.underbody_held.any()
    assert not p.hold.any()
    p.begin_policy_step()
    x["wheel_fore_offset_m"].fill_(0.065)
    x["body_height_rel_tread_m"].fill_(STAND_HEIGHT)
    x["angles_rad"].zero_()
    x["planar_speed_mps"].zero_()
    x["other_up_N"][0] = 1
    p.observe(x, approach=~active, stair=active)
    assert p.reward[0] > p.reward[1] > 0.5
    for _ in range(STAND_TICKS - 1):
        p.observe(x, approach=~active, stair=active)
    _, stood = p.finish(~active, controlled=active)
    assert stood.tolist() == [True, False]
    c = Course(RECENTER_COURSE)
    c.record(p.drain_counts())
    assert c.state_dict()["window"][0][c.fields.index("underbody_held")] == 1
    assert c.state_dict()["window"][0][c.fields.index("speed_at_200ms_count")] == 1
    saved = c.state_dict()
    c.restore(saved)
    p.reset(torch.tensor([0]), 0)
    assert not p.recenter.recovery[0] and p.recenter.recovery[1]


def decoder():
    return ActionDecoder.from_contract(
        {
            "action_version": WIDE_OUTPUT_VERSION,
            "leg_halfwidth_rad": 0.5,
            "wheel_halfwidth_rad_s": 80.0,
            "center_formula": {
                "version": "flat_two_link_geometry_v1",
                "hip_above_root_m": 0.0,
                "wheel_radius_m": 0.06,
                "equivalent_upper_m": 0.21,
                "equivalent_lower_m": 0.25,
                "hip_zero_deg": 47.0,
                "active_zero_deg": 47.0,
            },
            "height_command_range_m": [0.2, 0.4],
            "support_offset_table": {"height_m": [0.2, 0.4], "offset_rad": [[0.0, 0.0]] * 2},
        }
    )


def test_new_stair_rewards_a_faster_supported_rise_and_charges_abort():
    p = Progress(2, "cpu", reward_version=NEW_REWARD)
    x = physical()
    active = torch.ones(2, dtype=torch.bool)
    x["wheel_riser_N"].fill_(6)
    p.observe(x, approach=active, stair=~active)
    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.02)
    p.observe(x, approach=~active, stair=active)
    assert (p.continuous.edge == 1).all() and (p.continuous.load == -1).all()
    assert not p.tread.held.any() and not p.hold.any()
    p.begin_policy_step()
    x["wheel_fore_offset_m"][0] = 0.05
    x["wheel_top_N"][0] = 90
    x["body_height_rel_tread_m"][0] = STAND_HEIGHT
    x["whole_rear_rel_edge_m"][0] = 0.1
    x["planar_speed_mps"][0] = 0
    x["angles_rad"][1] = torch.tensor([0.55, 0.12])
    for _ in range(STAND_TICKS):
        p.observe(x, approach=~active, stair=active)
    assert p.reward[0] > 0 > p.reward[1]
    _, stood = p.finish(torch.tensor([False, True]), controlled=active)
    assert stood.tolist() == [True, False]
    assert p.reward[1] < -10
    c = Course(NEW_COURSE)
    c.record(p.drain_counts())
    row = dict(zip(c.fields, c.window[0], strict=True))
    assert row["edge_transfer"] == 2 and row["edge_to_load_count"] == row["quick_stood"] == 1
    assert row["edge_to_stand_sum_s"] == pytest.approx(0.50)
    assert row["impact_pitch_rms_sum_rad"] > 0.50
    c.restore(c.state_dict())
    p.reset(torch.tensor([0]), 0)
    assert p.continuous.load[0] == -1 and p.continuous.edge[1] >= 0


def test_atomic_stair_pays_early_real_body_load_and_finishes_at_025():
    p = Progress(4, "cpu", reward_version=ATOMIC_REWARD)
    x = physical(4)
    owned = torch.ones(4, dtype=torch.bool)
    x["body_weight_N"] = torch.full((4,), 200.0)
    x["tilt_speed_rad_s"] = torch.zeros(4)
    x["wheel_riser_N"].fill_(6)
    p.observe(x, approach=owned, stair=~owned)
    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.02)
    x["whole_rear_rel_edge_m"].fill_(0.10)
    x["angles_rad"][:, 0] = -0.50
    x["wheel_top_N"].fill_(18)
    x["other_up_N"].fill_(164)
    p.observe(x, approach=~owned, stair=owned)
    x["wheel_fore_offset_m"].fill_(0.03)
    x["planar_speed_mps"].zero_()
    x["body_height_rel_tread_m"][:] = torch.tensor([0.25, 0.25, 0.34, 0.25])
    x["angles_rad"].zero_()
    x["other_up_N"][[0, 2]] = 0
    x["wheel_top_N"][[0, 2]] = 100
    # Same pose, same genuine load, but row 3 waits before taking it.
    for _ in range(80):
        p.observe(x, approach=~owned, stair=owned)
    assert p.continuous.body_load.tolist() == [61, -1, 61, -1]
    x["other_up_N"][3] = 0
    x["wheel_top_N"][3] = 100
    for _ in range(STAND_TICKS):
        p.observe(x, approach=~owned, stair=owned)
    assert p.tread.held.all()
    assert p.reward[0] > p.reward[3]
    done, stood = p.finish(torch.zeros_like(owned), controlled=owned)
    assert done.tolist() == stood.tolist() == [True, False, False, True]
    c = Course(ATOMIC_COURSE)
    c.record(p.drain_counts())
    row = dict(zip(c.fields, c.window[0], strict=True))
    assert row["body_load_held"] == row["stood"] == 2
    assert row["edge_to_body_load_sum_s"] == pytest.approx(0.20)
    c.restore(c.state_dict())
    p.reset(torch.tensor([0, 3]), 0)
    assert (p.continuous.body_load[[0, 3]] == -1).all()


def test_impact_to_stand_clock_includes_handoff_and_full_hold():
    p = Progress(3, "cpu", reward_version=ATOMIC_FAST_REWARD)
    x = physical(3)
    owned = torch.ones(3, dtype=torch.bool)
    x["body_weight_N"] = torch.full((3,), 200.0)
    x["tilt_speed_rad_s"] = torch.zeros(3)
    x["wheel_riser_N"].fill_(6)
    p.observe(x, approach=owned, stair=~owned)
    assert p.continuous.impact_ticks.eq(0).all()

    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.02)
    x["whole_rear_rel_edge_m"].fill_(-0.10)
    x["wheel_top_N"].fill_(20)  # Wheels only, rest of the weight on the hull.
    x["other_up_N"].fill_(160)
    for _ in range(5):
        p.observe(x, approach=~owned, stair=~owned)
    p.observe(x, approach=~owned, stair=owned)
    assert p.continuous.impact_ticks.eq(6).all() and p.stair_ticks.eq(1).all()
    assert p.continuous.whole_clear.eq(-1).all()

    # Row 0 finishes exactly at the 1,000th tick; row 1 one tick late;
    # row 2 clears the whole vehicle but ends without bearing body weight.
    x["planar_speed_mps"].zero_()
    x["angular_speed_rad_s"].zero_()
    x["body_height_rel_tread_m"].fill_(0.25)
    x["angles_rad"].zero_()
    x["wheel_fore_offset_m"].fill_(0.05)
    for tick in range(7, 1002):
        if tick == 501:
            x["whole_rear_rel_edge_m"][[0, 2]] = 0.1
            x["wheel_top_N"][0] = 100
            x["other_up_N"][0] = 0
        if tick == 502:
            x["whole_rear_rel_edge_m"][1] = 0.1
            x["wheel_top_N"][1] = 100
            x["other_up_N"][1] = 0
        if tick == 1001:
            owned[0] = False  # Stop advancing the already-ended row.
        p.observe(x, approach=torch.zeros_like(owned), stair=owned)
        if tick == 1000:
            done, stood = p.finish(torch.zeros_like(owned), controlled=owned)
            assert done.tolist() == stood.tolist() == [True, False, False]
            p.reset(torch.tensor([0]), 0)
    assert p.continuous.whole_clear.tolist() == [-1, 502, 501]
    assert p.continuous.supported_clear.tolist() == [-1, 561, -1]
    done, stood = p.finish(torch.tensor([False, False, True]), controlled=owned)
    assert done.tolist() == [False, True, True]
    assert stood.tolist() == [False, True, False]
    c = Course(ATOMIC_FAST_COURSE)
    c.record(p.drain_counts())
    c.restore(c.state_dict())
    row = dict(zip(c.fields, c.window[0], strict=True))
    assert row["whole_clear_count"] == 3
    assert row["supported_clear_count"] == row["impact_to_stand_count"] == 2
    assert row["impact_to_stand_within_1s"] == 1
    assert row["impact_to_stand_sum_s"] == pytest.approx(2.001)
    assert row["impact_to_stance_entry_sum_s"] == pytest.approx(1.003)


def test_stair_rolling_course_rewards_forward_support_without_requiring_a_stop():
    job = load_job_config("configs/jobs/stair_atomic025_fast_prepared.json")
    validate_job(job)
    assert job.reward.version == ATOMIC_ROLLING_REWARD
    p = Progress(5, "cpu", reward_version=job.reward.version)
    x = physical(5)
    owned = torch.ones(5, dtype=torch.bool)
    x["body_weight_N"] = torch.full((5,), 200.0)
    x["tilt_speed_rad_s"] = torch.zeros(5)
    x["wheel_riser_N"].fill_(6)
    p.observe(x, approach=owned, stair=~owned)
    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.02)
    x["whole_rear_rel_edge_m"].fill_(0.1)
    x["wheel_top_N"].fill_(100)
    x["other_up_N"].zero_()
    x["wheel_top_N"][4] = 20
    x["other_up_N"][4] = 160
    x["wheel_fore_offset_m"].fill_(0.03)
    x["body_height_rel_tread_m"].fill_(0.25)
    x["angles_rad"].zero_()
    x["angular_speed_rad_s"].zero_()
    x["speed_forward_mps"][:] = torch.tensor([0.80, 0.0, 0.0, -0.65, 0.80])
    x["planar_speed_mps"][:] = torch.tensor([0.80, 0.0, 0.60, 0.65, 0.80])
    for _ in range(STAND_TICKS):
        p.observe(x, approach=~owned, stair=owned)
    _, stood = p.finish(torch.zeros_like(owned), controlled=owned)
    assert stood.tolist() == [True, True, False, False, False]
    assert p.reward[0] > p.reward[1]
    c = Course(ATOMIC_ROLLING_COURSE)
    c.record(p.drain_counts())
    c.restore(c.state_dict())
    row = dict(zip(c.fields, c.window[0], strict=True))
    assert row["impact_to_stand_within_1s"] == 2
    assert row["stood_moving_forward"] == 1
    assert row["stance_forward_speed_sum_mps"] == pytest.approx(0.80, abs=1e-5)


def test_post_clear_time_credit_requires_real_support_and_rewards_earlier_alignment_once():
    # Faster correction, delayed correction, delayed load, mostly chassis-
    # supported, repeated taps, body still behind the edge, late clearance.
    n = 7
    old = Progress(n, "cpu", reward_version=ATOMIC_ROLLING_REWARD)
    new = Progress(n, "cpu", reward_version=POST_CLEAR_REWARD)
    owned = torch.ones(n, dtype=torch.bool)
    none = ~owned
    sample = physical(n)
    sample["body_weight_N"] = torch.full((n,), 200.0)
    sample["wheel_riser_N"].fill_(6)
    for scorer in (old, new):
        scorer.observe(sample, approach=owned, stair=none)
    sample["wheel_riser_N"].zero_()
    sample["wheel_bottom_rel_tread_m"].zero_()
    sample["wheel_rear_rel_edge_m"].fill_(0.02)
    sample["wheel_fore_offset_m"].fill_(0.05)
    clear_at = torch.tensor([450, 450, 450, 450, 450, 9999, 690])
    load_at = torch.tensor([450, 450, 690, 450, 450, 450, 690])
    align_at = torch.tensor([530, 850, 770, 530, 530, 530, 770])

    def advance():
        for scorer in (old, new):
            scorer.begin_policy_step()
            scorer.observe(sample, approach=none, stair=owned)
        return new.reward - old.reward

    credit = torch.zeros(n)
    for tick in range(1, 851):
        sample["whole_rear_rel_edge_m"].copy_(torch.where(tick >= clear_at, 0.08, -0.10))
        loaded = tick >= load_at
        loaded[4] &= tick % 30 < 15
        sample["wheel_top_N"].copy_(torch.where(loaded[:, None], 100.0, 20.0))
        sample["other_up_N"].copy_(torch.where(loaded, 0.0, 160.0))
        sample["other_up_N"][3] = 250  # actual wheel force, but mostly chassis-supported
        aligned = tick >= align_at
        sample["body_height_rel_tread_m"].copy_(torch.where(aligned, 0.25, 0.12))
        sample["angles_rad"][:, 0].copy_(torch.where(aligned, 0.0, 0.42))
        sample["tilt_speed_rad_s"].copy_(torch.where(aligned, 0.0, 1.0))
        delta = advance()
        if tick < 509:
            assert not delta.any()
        elif tick == 509:  # First 60 ms dwell.
            assert delta[0] > 0 and delta[0] == delta[1]
        credit += delta

    assert 0 < credit[1] < credit[0] <= 2.4
    assert 0 < credit[2] < credit[0]
    assert 0 < credit[6] < credit[0]
    assert not credit[[3, 4, 5]].any()
    # Rocks back past the edge and returns to the same successful pose.
    # The over-edge clock and pose credit do not restart.
    for gap in (-0.10, 0.08):
        sample["whole_rear_rel_edge_m"][0] = gap
        assert advance()[0].item() == 0
    for scorer in (old, new):
        scorer.finish(owned, controlled=owned)
    assert old.drain_counts() == new.drain_counts()


def test_edge_catch_rewards_aligned_main_wheel_catch_and_tracks_who_supported_first():
    # Main first, guide first, simultaneous onsets, still pressing the riser,
    # light/brief chassis touch, recurring wheel taps, no Motion->Stair handoff.
    n = 7
    new = Progress(n, "cpu", reward_version=EDGE_CATCH_REWARD)
    old = Progress(n, "cpu", reward_version=POST_CLEAR_REWARD)
    sample = physical(n)
    everyone = torch.ones(n, dtype=torch.bool)
    owned = everyone.clone()
    owned[-1] = False
    sample["body_weight_N"] = torch.full((n,), 200.0)
    sample["other_up_N"].zero_()  # Deliberately cannot certify the support by a net vector alone.
    sample["wheel_riser_N"][owned] = 6
    for p in (new, old):
        p.observe(sample, approach=everyone, stair=~everyone)
        assert not p.reward.any()

    sample["wheel_riser_N"].zero_()
    sample["wheel_riser_N"][3, 0] = 12
    sample["wheel_bottom_rel_tread_m"].fill_(-0.004)
    sample["wheel_rear_rel_edge_m"].fill_(-0.018)
    sample["wheel_fore_offset_m"].fill_(0.06)
    sample["body_height_rel_tread_m"].fill_(0.19)
    sample["angles_rad"][:, 0] = 0.16
    for p in (new, old):
        p.observe(sample, approach=~owned, stair=owned)
    delta = new.reward - old.reward
    assert delta[0] > 0  # Before a wheel has crossed or supported any weight.
    assert not new.crossed.any()
    assert delta[3] == 0 and not new.reward[-1]

    new.begin_policy_step()
    totals = torch.zeros(n)
    for tick in range(2, 171):
        if tick == 50:
            sample["wheel_rear_rel_edge_m"][[0, 1, 2, 4, 5, 6]] = 0
            sample["wheel_bottom_rel_tread_m"].zero_()
            sample["body_height_rel_tread_m"].fill_(0.25)
            sample["angles_rad"].zero_()
        sample["guide_top_N"][1] = 80 if 20 <= tick < 90 else 0
        sample["guide_top_N"][2] = 40 if tick >= 50 else 0
        sample["chassis_top_N"][4] = 50 if tick <= 20 else 0
        sample["wheel_top_N"][[0, 1, 2, 4, 6]] = 90 if tick >= 50 else 0
        sample["wheel_top_N"][5] = 90 if tick >= 50 and tick % 30 < 20 else 0
        new.observe(sample, approach=~owned, stair=owned)
        totals += new.reward
        new.begin_policy_step()
    assert totals[0] > totals[1] and totals[0] > totals[5]
    assert totals[0] == totals[4] and totals[-1] == 0

    catch = new.continuous.edge_catch
    assert catch.main_onset.tolist() == [50, 90, 50, -1, 50, -1, -1]
    assert catch.aux_onset.tolist() == [-1, 20, 50, -1, -1, -1, -1]
    new.finish(everyone, controlled=owned)
    course = Course(EDGE_CATCH_COURSE)
    course.record(new.drain_counts())
    course.restore(course.state_dict())
    row = dict(zip(course.fields, course.window[0], strict=True))
    assert row["main_tread_load_held"] == 4
    assert row["aux_tread_load_held"] == 2
    assert row["main_tread_load_first"] == 2
    assert row["aux_tread_load_first"] == row["simultaneous_tread_load"] == 1
    assert row["impact_to_main_tread_load_sum_s"] == pytest.approx(0.24)
    assert row["impact_to_aux_tread_load_sum_s"] == pytest.approx(0.07)
    assert row["aux_tread_load_after_grace_sum_s"] == pytest.approx(0.113)
    assert row["chassis_tread_impulse_sum_Ns"] == pytest.approx(0.95)
    assert row["guide_tread_impulse_sum_Ns"] == pytest.approx(10.44, abs=1e-4)
    assert row["left_main_tread_impulse_sum_Ns"] == row["right_main_tread_impulse_sum_Ns"]

    retained_impulse = catch.impulse[1].clone()
    new.reset(torch.tensor([0]), level=2)
    assert catch.main_onset[:2].tolist() == [-1, 90]
    assert catch.wheel_clear[0] == -1 and not catch.impulse[0].any()
    assert torch.equal(retained_impulse, catch.impulse[1])


@pytest.mark.parametrize(
    "mode",
    [
        "timed",
        "reseed",
        "receive",
        "receive_dense",
        "receive_sym",
        "receive_early",
        "receive_quick_tuck",
    ],
)
def test_atomic_budget_adopts_only_the_settled_predecessor_balance(tmp_path, mode):
    from native_stand.simulation.isaac.stair_backend import (
        ATOMIC_BUDGET_KEY,
        atomic_dependencies,
        validate_submission_target,
    )

    def reference(p):
        return {"path": str(p), "sha256": file_sha256(p)}

    if mode == "reseed":
        from native_stand.learning.inference import InferenceSpec
        from native_stand.tasks.stair import atomic

        spec = InferenceSpec(
            atomic.KIND,
            atomic.DIM,
            (256, 256, 128),
            6,
            atomic.input_contract(),
            atomic.output_contract([0.18, 0.14, -0.18, 0.14]),
        )
        original = load_job_config(ATOMIC_RECIPE.with_name("stair_atomic025_fast_prepared.json"))
        actor = tmp_path / "original_actor.pt"
        actor.write_bytes(b"identified actor fixture")
        original = replace(
            original,
            assets={**original.assets, "stair_atomic_policy": spec.record()},
            initialization=InitializationConfig("actor_only", actor, file_sha256(actor)),
        )
        job = replace(original, ppo=replace(original.ppo, learning_rate=7.5e-6))
    elif mode == "receive":
        original = load_job_config(SHORT_TREAD_STOP_RECIPE)
        job = load_job_config(MOTION_RECEIVE_RECIPE)
    elif mode in ("receive_dense", "receive_sym", "receive_early", "receive_quick_tuck"):
        recipes = {
            "receive_dense": (MOTION_RECEIVE_RECIPE, DENSE_RECEIVE_RECIPE),
            "receive_sym": (DENSE_RECEIVE_RECIPE, SYM_RECEIVE_RECIPE),
            "receive_early": (SYM_RECEIVE_RECIPE, EARLY_RECEIVE_RECIPE),
            "receive_quick_tuck": (EARLY_RECEIVE_RECIPE, QUICK_TUCK_RECIPE),
        }
        original_recipe, new_recipe = recipes[mode]
        original = load_job_config(original_recipe)
        actor = tmp_path / "original_actor.pt"
        actor.write_bytes(b"identified original actor fixture")
        original = replace(
            original, initialization=InitializationConfig("actor_only", actor, file_sha256(actor))
        )
        job = load_job_config(new_recipe)
    else:
        original = load_job_config(NEW_RECIPE)
        job = load_job_config(ATOMIC_RECIPE)
    previous = tmp_path / "timed"
    save = previous / "checkpoints/model_update_8.pt"
    save.parent.mkdir(parents=True)
    if mode in ("receive_sym", "receive_early", "receive_quick_tuck"):
        save_full(
            save,
            {
                **dict.fromkeys(("actor", "critic", "optimizer", "std", "rng"), {}),
                "counters": {"updates": 8},
                "run_identity": str(previous),
                "logical_run_id": "source-run",
                "source_identity": {"contract": "test-v8"},
            },
        )
    else:
        save.write_bytes(b"frozen checkpoint fixture")
    saved = {
        "checkpoint": str(save),
        "update": 8,
        "bytes": save.stat().st_size,
        "sha256": file_sha256(save),
        "stage": "formal",
    }
    record = {
        "run": {
            "run_id": previous.name,
            "logical_run_id": "source-run",
            "limits": {"formal_updates": 20},
            "config": original.as_run_record(),
            "source": {"contract": "test-v8"},
        },
        "state": {
            "run_id": previous.name,
            "stage": "formal",
            "status": "STOPPED_BOUNDED",
            "failure": None,
            "updates_used": 8,
            "attempt_id": "one",
            "latest_model": saved,
        },
        "budget": {
            "authorized": True,
            "used": {"formal": 8, "smoke": 0},
            "limits": {"formal": 20, "smoke": 0},
            "attempts": {"one": {"status": "STOPPED_BOUNDED", "updates": 8, "exit_code": 0}},
        },
    }
    table = {k: reference(write_json(previous / f"{k}.json", value)) for k, value in record.items()}
    table["allocation"] = reference(
        write_json(
            tmp_path / "allocation.json",
            {
                "predecessor_run": str(previous),
                "predecessor_charged_updates": 8,
                "new_run": str(tmp_path / job.name),
                **(
                    {
                        "version": MOTION_RECEIVE_SYM_TRANSFER,
                        "status": "APPROVED",
                        "formal_updates": 10000,
                        "wall_clock_s": None,
                        "retired_remaining_updates": 12,
                        "source_checkpoint_sha256": saved["sha256"],
                        "actor_seed_sha256": original.initialization.sha256,
                    }
                    if mode == "receive_sym"
                    else {"remaining_updates": 12}
                ),
                **(
                    {
                        "version": {
                            "receive": MOTION_RECEIVE_TRANSFER,
                            "receive_dense": MOTION_RECEIVE_DENSE_TRANSFER,
                            "receive_early": MOTION_RECEIVE_EARLY_TRANSFER,
                            "receive_quick_tuck": MOTION_RECEIVE_QUICK_TUCK_TRANSFER,
                        }[mode],
                        "source_checkpoint_sha256": saved["sha256"],
                    }
                    if mode in ("receive", "receive_dense", "receive_early", "receive_quick_tuck")
                    else {}
                ),
                **(
                    {"actor_seed_sha256": original.initialization.sha256}
                    if mode == "receive_dense"
                    else {}
                ),
            },
        )
    )
    job = replace(
        job,
        assets={**job.assets, ATOMIC_BUDGET_KEY: table},
        limits=replace(job.limits, formal_updates=10000 if mode == "receive_sym" else 12),
    )
    if mode in ("receive", "receive_early", "receive_quick_tuck"):
        job = replace(job, initialization=InitializationConfig("actor_only", save, saved["sha256"]))
        validate_submission_target(job, tmp_path, job.name)
        with pytest.raises(ValueError, match="exact --run-id"):
            validate_submission_target(job, tmp_path / "another_root", job.name)
        with pytest.raises(ValueError, match="complete save"):
            atomic_dependencies(replace(job, initialization=original.initialization))
    if mode in ("receive_early", "receive_quick_tuck"):
        assert atomic_dependencies(job)["atomic_stair_seed"] == reference(save)
        with pytest.raises(ValueError, match="complete save"):
            atomic_dependencies(
                replace(job, initialization=replace(job.initialization, sha256="0" * 64))
            )
    if mode in ("receive_dense", "receive_sym"):
        job = replace(job, initialization=original.initialization)
        validate_submission_target(job, tmp_path, job.name)
        with pytest.raises(ValueError, match="original Actor seed"):
            atomic_dependencies(
                replace(
                    job, initialization=InitializationConfig("actor_only", save, saved["sha256"])
                )
            )
        assert atomic_dependencies(job)["atomic_stair_seed"] == reference(actor)
    if mode == "receive_sym":
        with pytest.raises(ValueError, match="explicit new grant"):
            atomic_dependencies(replace(job, limits=replace(job.limits, formal_updates=10012)))
    assert atomic_dependencies(job)["atomic_stair_old_save"] == reference(save)
    with pytest.raises(ValueError, match="remaining budget"):
        atomic_dependencies(replace(job, limits=replace(job.limits, formal_updates=20)))
    with pytest.raises(ValueError, match="remaining budget"):
        atomic_dependencies(replace(job, name="another_run"))
    if mode == "reseed":
        with pytest.raises(ValueError, match="original Actor"):
            atomic_dependencies(
                replace(job, initialization=replace(job.initialization, sha256="0" * 64))
            )
        with pytest.raises(ValueError, match="execution contract"):
            atomic_dependencies(replace(job, ppo=replace(job.ppo, learning_rate=9e-5)))


class FrozenActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.b = torch.nn.Parameter(torch.tensor([0.08, -0.02, 0.30, -0.08, -0.02, -0.30]))

    def mean(self, x):
        assert x.shape[-1] == 31
        return self.b.expand(len(x), -1)


class Core:
    """Synchronous Isaac API fixture; steps replace the simulator only, not routing."""

    def __init__(self, skill, n=2):
        self.skill = skill
        self.device = "cpu"
        self.num_envs = n
        self.ids = torch.arange(n)
        self.stage_spec = {}
        self.motion_stair_readback = {}
        self.height_adapter = NS(target=torch.full((n,), 0.34), rate=torch.zeros(n))
        self.recovery_config = {"standing_task": {"hip_anchors_root_m": [[0, 0, 0]] * 2}}
        self.fsm = NS(mode=torch.full((n,), int(Mode.RECOVERY)))
        self.initialization_checked = torch.ones(n, dtype=torch.bool)
        self.identified_dr = NS(episodes=torch.zeros(n, dtype=torch.long))
        self.motion_timing = NS(base=NS(adopted=torch.zeros(n, 6), tick=0))
        self.wheel_sensor_ids = [0, 1]
        self.sensor = NS(body_names=["left_wheel", "right_wheel", "robot"])
        if skill.reward_version in (
            EDGE_CATCH_REWARD,
            SHORT_TREAD_STOP_REWARD,
            *MOTION_RECEIVE_REWARDS,
        ):
            self.wheel_sensor_ids = [3, 1]
            self.sensor.body_names = [
                "guide_wheel_lower_right_01",
                "right_wheel",
                "robot",
                "left_wheel",
                "guide_wheel_lower_left_01",
                "left_lower_leg",
            ]
        if skill.action_version == ATOMIC_ACTION:
            self.cfg = NS(sim=NS(gravity=(0, 0, -9.81)))
            self.robot = NS(
                data=NS(body_mass=NS(torch=torch.full((n, 3), 7.0))),
                body_names=list(reversed(self.sensor.body_names)),
            )
        self.recovery_snapshot = torch.zeros(n, 31)
        self.motion_road_exit = torch.zeros(n, dtype=torch.bool)
        self.last_request = torch.zeros(n, 6)
        self.target_fifo = torch.arange(32.0).clone()
        self.student_obs = {ACTOR_KEY: torch.zeros(n, 31)}
        self.skill.initialize(self, {})
        self.skill.attach(self)
        self.sample = physical(n)
        if skill.progress.atomic:
            self.sample["body_weight_N"] = skill.body_weight_N
            self.sample["tilt_speed_rad_s"] = torch.zeros(n)
        if skill.progress.short_tread_stop:
            self.sample["whole_front_rel_edge_m"] = torch.full((n,), 0.12)
        self.skill._measure = lambda: self.sample
        self.skill.contact_pairs = NS(read=self.pairs)
        self.turn = 0

    def pairs(self):
        top, riser = self.sample["wheel_top_N"], self.sample["wheel_riser_N"]
        if self.skill.progress.edge_catch:
            zero = torch.zeros_like(top[:, 0])
            top = torch.stack(
                (
                    self.sample["guide_top_N"] * 0.4,
                    top[:, 1],
                    self.sample["chassis_top_N"],
                    top[:, 0],
                    self.sample["guide_top_N"] * 0.6,
                    self.sample["other_tread_top_N"],
                ),
                -1,
            )
            riser = torch.stack((zero, riser[:, 1], zero, riser[:, 0], zero, zero), -1)
        return top, riser, torch.zeros_like(top)

    def select_initial_family(self, *_):
        pass

    def reset(self):
        self.turn = 0
        self.identified_dr.episodes.add_(1)
        self.skill.reset(self, self.ids)
        return self.observe(), {}

    def observe(self):
        actor = self.student_obs[ACTOR_KEY]
        if self.skill.progress.receive_hold:
            from native_stand.tasks.motion.encoding import previous_from_adopted

            actor[:, 16:22] = previous_from_adopted(self.motion_timing.base.adopted)
        else:
            actor[:, 16:22] = self.motion_timing.base.adopted / self.skill.bridge_scale
        fields = {name: torch.zeros(self.num_envs, n) for name, n, _ in PRIVILEGED_FIELDS}
        fields["contact_latched"] = self.skill.progress.impact
        stair = self.skill.actor_input(actor)
        return {
            ACTOR_KEY: actor,
            CRITIC_KEY: critic_input(actor.new_zeros(len(actor), 511), stair, fields),
        }

    def actor_valid_pre(self):
        return self.skill.actor_valid(self)

    def step(self, action):
        self.turn += 1
        request, self.student_actor_valid = self.skill.actions(self, action)
        self.last_request = request * self.skill.bridge_scale
        self.motion_timing.base.adopted.copy_(self.last_request)
        # Row 0 sees the riser, row 1 continues to approach on the lower floor.
        self.sample["wheel_riser_N"][0, 0] = 6
        self.sample["leg_length_m"][0] = 0.36 - 0.02 * min(4, self.turn - 1)
        for _ in range(9):
            self.motion_timing.base.tick += 1
            self.skill.sample()
        self.motion_timing.base.tick += 1
        done, truncated = self._get_dones()
        reward = self._get_rewards()
        self.skill.reset(self, self.ids[done])
        return self.observe(), reward, done, truncated, {}

    def _get_dones(self):
        return self.motion_road_exit.clone(), self.motion_road_exit.clone()

    def close(self):
        pass


def make_fixture(**skill_options):
    d = decoder()
    skill = StairSkill(FrozenActor(), d, d, **skill_options)
    core = skill.environment_class(Core)(skill)
    return TrainingEnvironment(core, NS(close=lambda: None), skill, {}, {}, {"output_contract": {}})


@pytest.mark.parametrize("recipe", [ATOMIC_RECIPE, HOLD_RECIPE])
def test_atomic_actor_consumer_discards_clock_and_restores_one_weight(tmp_path, recipe):
    from native_stand.learning.inference import InferenceSpec, build_actor, from_source
    from native_stand.learning.policies.factory import build_policy
    from native_stand.learning.ppo.assembly import capture_full, restore_full
    from native_stand.tasks.stair import atomic

    prepared = load_job_config(recipe)
    d = decoder()
    center = d.center.centers(torch.tensor([ATOMIC_STAND_HEIGHT]))[0].tolist()
    spec = InferenceSpec(
        atomic.KIND, 31, (16,), 6, atomic.input_contract(), atomic.output_contract(center)
    )
    actor = build_actor(spec)
    seed = tmp_path / "actor.pt"
    torch.save({"actor": actor.state_dict(), "inference_spec": spec.record()}, seed)
    job = replace(
        prepared,
        model=replace(prepared.model, actor_hidden_dims=(16,), critic_hidden_dims=(16,)),
        initialization=InitializationConfig("actor_only", seed, file_sha256(seed)),
        assets={**prepared.assets, "stair_atomic_policy": spec.record()},
        ppo=replace(prepared.ppo, epochs=1, minibatches=1, critic_warmup_updates=0),
        runtime=replace(prepared.runtime, device="cpu", envs=2, steps_per_env=2),
        storage=replace(prepared.storage, background_checkpoints=False),
    )
    skill = StairSkill(
        FrozenActor(), d, d, reward_version=job.reward.version, action_version=ATOMIC_ACTION
    )
    core = skill.environment_class(Core)(skill)
    env = TrainingEnvironment(core, NS(close=lambda: None), skill, {}, {}, {}, job=job)
    obs = env.observations()
    hold = recipe == HOLD_RECIPE
    assert (obs[ACTOR_KEY].shape, obs[CRITIC_KEY].shape) == ((2, 31), (2, 562))
    assert obs[ACTOR_KEY][0, 22:].tolist() == [0, 0, 0.5, 0, 1, 0, 1, 0, 0]
    assert obs[CRITIC_KEY][:, 513].eq(0.50).all() and env.history is None
    assert torch.equal(obs[ACTOR_KEY][:, :22], core.student_obs[ACTOR_KEY][:, :22])
    skill.progress.stair_ticks += 1600
    if hold:
        window = skill.progress.continuous.motion_receive.handoff_hold
        window.first[:] = 50
        window.support[:] = 119
    newer = env._pack(core.observe())
    assert torch.equal(obs[ACTOR_KEY], newer[ACTOR_KEY])
    assert not torch.equal(obs[CRITIC_KEY], newer[CRITIC_KEY])
    if hold:
        adopted = core.motion_timing.base.adopted
        adopted[:] = torch.tensor([0.15, -0.45, 17.0, -0.33, 0.46, -23.0])
        core.last_request.fill_(0.70)
        packed = env._pack(core.observe())[ACTOR_KEY]
        expected = torch.tensor([0.1, -0.3, -0.22, 0.46 / 1.5, 0.17, -0.23]).expand(2, -1)
        torch.testing.assert_close(packed[:, 16:22], expected)
        state = env.runtime_state()
        env.load_runtime_state(state)
        assert window.first.tolist() == [-1, -1] and not window.support.any()
        assert env.course.state_dict() == state["course"]
        assert torch.equal(core.identified_dr.episodes, state["reset_counters"] + 1)
        return
    skill.progress.stair_ticks.zero_()
    target = skill.command(torch.tensor([[2.0, 0.0]] * 2), None, False)
    assert target[:, 2].eq(0.34).all()
    skill.progress.approach_ticks.fill_(1000)
    target = skill.command(torch.tensor([[2.0, 0.0]] * 2), None, False)
    torch.testing.assert_close(target, torch.tensor([[2.0, 0.0, 0.40]] * 2))
    assert env.prepare_rollout() == 1
    obs = env.observations()
    ppo = build_policy(job, obs, source=load_actor_source(seed))["ppo"]
    ppo.critic_control_only = True
    with torch.inference_mode():
        for _ in range(2):
            raw = ppo.act(obs)
            original = raw.clone()
            result = env.step(raw)
            assert torch.equal(raw, original)
            obs = env.observations()
            ppo.process_env_step(obs, result["rewards"], result["dones"], {})
    with torch.no_grad():
        ppo.compute_returns(obs)
    ppo.update()
    assert ppo.mask_summary["valid_actor_samples"] == 2
    assert ppo.mask_summary["actor_optimizer_steps"] == 1 and not ppo.actor.log_std.requires_grad
    assert all(k == "log_std" or k.startswith("mlp.") for k in ppo.actor.state_dict())
    full = capture_full(ppo, counters={"updates": 1})
    saved = load_source(
        save_full(
            tmp_path / "u1.pt",
            {
                **full,
                "inference_spec": spec.record(),
                "output_contract": spec.output_contract,
            },
        )
    )
    restored = build_policy(job, obs, source=saved)["ppo"]
    restore_full(restored, saved.payload)
    with torch.no_grad():
        torch.testing.assert_close(restored.actor(obs), ppo.actor(obs), rtol=0, atol=0)
        torch.testing.assert_close(from_source(saved, spec).mean(obs[ACTOR_KEY]), ppo.actor(obs))


def test_policy_handoff_blends_adopted_target_and_keeps_raw_and_transport():
    env = make_fixture()
    core, skill = env.core, env.skill
    initial_fifo = core.target_fifo.clone()
    raw = torch.ones(2, 6)
    first = env.step(raw)
    assert not first["rewards"].any()
    assert not core.student_actor_valid.any()
    assert env.observations()[CONTROL_KEY].flatten().tolist() == [True, False]
    adopted = core.motion_timing.base.adopted[0].clone()
    assert torch.allclose(env.observations()[ACTOR_KEY][0, 16:22], adopted / skill.bridge_scale)
    actor_end = skill.student_decoder.decode(raw[:1], torch.tensor([0.40]))["requested_target"][0]
    env.step(raw)
    assert core.student_actor_valid.tolist() == [True, False]
    assert torch.allclose(skill.entry_target[0], adopted)
    assert torch.allclose(core.last_request[0], adopted.lerp(actor_end, 1 / 3))
    assert torch.equal(core.target_fifo, initial_fifo) and bool((raw == 1).all())
    assert not any(p.requires_grad for p in skill.motion_actor.parameters())


def test_compact_stair_dispatch_matches_dense_through_contact_and_direct_reset():
    dense, compact = make_fixture(), make_fixture(compact_execution=True)
    requests = torch.full((2, 6), 0.25)
    for step in range(5):
        for env in (dense, compact):
            if step == 2:
                env.core.motion_road_exit[0] = True  # A Stair row can directly reset to Motion.
            result = env.step(requests)
            assert bool(result["dones"][0]) == (step == 2)
            env.core.motion_road_exit.zero_()
        assert torch.equal(dense.core.last_request, compact.core.last_request)
        assert torch.equal(dense.skill.motion_owned, compact.skill.motion_owned)
        assert torch.equal(dense.skill.stair_owned, compact.skill.stair_owned)
        assert torch.equal(dense.skill.progress.ended, compact.skill.progress.ended)
        assert torch.equal(dense.observations()[ACTOR_KEY], compact.observations()[ACTOR_KEY])
    assert compact.skill.motion_forward_rows == 7
    assert compact.skill.motion_dense_rows == 10


def test_compact_stair_checks_before_actuation_and_before_final_observation_returns():
    from native_stand.students.step_checks import StepChecks

    env = make_fixture(compact_execution=True)
    core, skill = env.core, env.skill
    valid_input = torch.tensor(True)
    observe = core.observe

    def checked():
        row = observe()
        checks = StepChecks()
        checks.require(valid_input, "previous observation invalid")
        skill.queue_observation_checks(checks)
        return row

    core.observe = checked
    with env.rollout_checks(2):
        valid_input.fill_(False)
        env.step(torch.full((2, 6), 0.25))
        adopted = core.motion_timing.base.adopted.clone()
        tick = core.motion_timing.base.tick
        with pytest.raises(ValueError, match="previous observation invalid"):
            env.step(torch.zeros(2, 6))
        assert torch.equal(core.motion_timing.base.adopted, adopted)
        assert tick == core.motion_timing.base.tick
    skill.observation_checks = None
    with env.rollout_checks(1), pytest.raises(ValueError, match="previous observation invalid"):
        env.step(torch.zeros(2, 6))


@pytest.mark.parametrize(
    "reward_version",
    [ATOMIC_ROLLING_REWARD, POST_CLEAR_REWARD, EDGE_CATCH_REWARD, *MOTION_RECEIVE_REWARDS],
)
def test_rolling_stair_scoring_is_a_single_graph_and_keeps_terminal_statistics(reward_version):
    # A worker binds one reward version for its lifetime. Keep each version's
    # full-graph test independent of the preceding versions' cache entries.
    torch.compiler.reset()
    original = Progress(2, "cpu", reward_version=reward_version)
    candidate = Progress(2, "cpu", reward_version=reward_version)
    graph = torch.compile(candidate.observe, backend="eager", fullgraph=True, dynamic=False)
    sample = physical()
    sample.update(body_weight_N=torch.full((2,), 175.0), tilt_speed_rad_s=torch.zeros(2))
    motion = torch.tensor([True, False])
    empty = torch.zeros(2, dtype=torch.bool)
    sample["wheel_riser_N"][0, 1] = 6
    if reward_version in MOTION_RECEIVE_REWARDS:
        sample["whole_front_rel_edge_m"] = torch.full((2,), 0.49)
    original.observe(sample, approach=motion, stair=empty)
    graph(sample, approach=motion, stair=empty)
    if reward_version in MOTION_RECEIVE_REWARDS:
        original.first_adoption_ms[0] = candidate.first_adoption_ms[0] = 25
        sample["speed_forward_mps"].fill_(0.24)
        sample["planar_speed_mps"].fill_(0.24)
        sample["wheel_rear_rel_edge_m"].fill_(0.025)
    sample["wheel_riser_N"].zero_()
    sample["wheel_top_N"][0].fill_(80.0)
    sample["other_up_N"].zero_()
    sample["body_height_rel_tread_m"].fill_(0.25)
    for name in (
        "wheel_rear_rel_edge_m",
        "wheel_bottom_rel_tread_m",
        "whole_rear_rel_edge_m",
        "wheel_fore_offset_m",
    ):
        sample[name].fill_(0.025)
    if reward_version in (MOTION_RECEIVE_SETTLE_REWARD, MOTION_RECEIVE_HOLD_REWARD):
        sample["wheel_rear_rel_edge_m"].fill_(0.06)
    if reward_version == EDGE_CATCH_REWARD:
        # A real chassis-supported landing is recoverable, but it can never
        # confirm the main-wheel catch while the chassis carries this much.
        sample["chassis_top_N"][0] = 135
        sample["angles_rad"][0, 0] = 0.35
        for _ in range(65):
            original.observe(sample, approach=empty, stair=motion)
            graph(sample, approach=empty, stair=motion)
        assert candidate.continuous.edge_catch.main_onset[0] == -1
        sample["chassis_top_N"].zero_()
        sample["angles_rad"].zero_()
    steps = motion_receive.DWELL_MS if reward_version in MOTION_RECEIVE_REWARDS else STAND_TICKS
    if reward_version == MOTION_RECEIVE_HOLD_REWARD:
        steps = 450  # 50 ms plus the default 400 ms wait.
    for _ in range(steps):
        original.observe(sample, approach=empty, stair=motion)
        graph(sample, approach=empty, stair=motion)
    assert candidate.finish(empty, controlled=motion)[1].tolist() == [True, False]
    assert original.finish(empty, controlled=motion)[1].tolist() == [True, False]
    torch.testing.assert_close(candidate.reward, original.reward, rtol=0, atol=0)
    assert candidate.drain_counts() == original.drain_counts()


@pytest.mark.parametrize(
    ("recipe", "mode"),
    [
        ("stair_atomic025_fast_prepared.json", SERIAL_CONTINUATION),
        (POST_CLEAR_RECIPE.name, POST_CLEAR_CONTINUATION),
        (POST_CLEAR_RECIPE.name, GRANT_CONTINUATION),
        (POST_CLEAR_RECIPE.name, FAULT_CONTINUATION),
        (EDGE_CATCH_RECIPE.name, EDGE_CATCH_CONTINUATION),
    ],
)
def test_registry_admits_rolling_full_only_with_the_execution_continuation(tmp_path, recipe, mode):
    from native_stand.simulation.isaac import stair_backend as backend

    job = load_job_config(ATOMIC_RECIPE.with_name(recipe))
    job = replace(
        job,
        storage=replace(job.storage, background_checkpoints=False),
        assets={
            k: v
            for k, v in job.assets.items()
            if k not in (backend.PROPERTY_RESET_KEY, backend.SERIAL_EXECUTION_KEY)
        },
    )
    reset = {backend.PROPERTY_RESET_KEY: backend.PROPERTY_RESET}
    with pytest.raises(ValueError, match="model property reset"):
        validate_job(replace(job, assets={**job.assets, **reset}))
    validate_job(
        replace(
            job,
            assets={**job.assets, backend.SERIAL_EXECUTION_KEY: backend.SERIAL_EXECUTION, **reset},
        )
    )
    assets = {
        **job.assets,
        "preparation_only": False,
        backend.SERIAL_EXECUTION_KEY: backend.SERIAL_EXECUTION,
        backend.CONTINUATION_KEY: {"mode": mode},
    }
    job = replace(
        job,
        assets=assets,
        limits=replace(job.limits, formal_updates=2),
        initialization=InitializationConfig("full", tmp_path / "terminal.pt", "a" * 64),
    )
    assert build_task_from_registry(job_from_record(job.as_run_record())).actor_dim == 31
    with pytest.raises(ValueError, match="初始化合同"):
        build_task_from_registry(
            replace(job, assets={**assets, backend.CONTINUATION_KEY: {"mode": "unknown"}})
        )


@pytest.mark.parametrize("age, added", [(0.25, 0.10), (0.40, 0.05), (0.55, 0.0)])
def test_revised_plant_request_expands_only_coordinated_tuck(age, added):
    env = make_fixture(reward_version=RECENTER_REWARD, action_version=TUCK_ACTION)
    core, skill = env.core, env.skill
    skill.progress.impact[:] = True
    skill.progress.stair_ticks[:] = round(age / PHYSICS_DT)
    raw = torch.tensor([[1.0, 1.0, 0.25, -1.0, 1.0, -0.25], [1.0, -1.0, 0.25, -1.0, -1.0, -0.25]])
    before = raw.clone()
    center = skill.student_decoder.decode(raw, center_height(skill.stair_age))["requested_target"]
    requested, owned = skill.actions(core, raw)
    actual = requested * skill.bridge_scale
    assert torch.equal(raw, before) and owned.all()
    assert torch.allclose(
        actual[0] - center[0], torch.tensor([added, added, 0.0, -added, added, 0.0])
    )
    assert torch.allclose(actual[1], center[1])


@pytest.mark.parametrize("compact", [False, True])
def test_broken_contact_pairs_raise_instead_of_triggering_or_counting_task_failure(compact):
    env = make_fixture(compact_execution=compact)
    core = env.core
    core.skill.contact_pairs.read = lambda: (
        core.sample["wheel_top_N"],
        core.sample["wheel_riser_N"],
        torch.tensor([[-1, 0], [0, 0]]),
    )
    with pytest.raises(StairStepFault, match="invalid stair contact buffer") as caught:
        env.step(torch.zeros(2, 6))
    assert caught.value.detail["rows"] == [0]
    assert caught.value.detail["contact_buffer_fault"] == [True]
    assert not core.skill.progress.impact.any()
    assert not core.skill.progress.ended.any()


def test_edge_catch_filters_tread_load_by_body_identity_during_handoff_transport():
    d = decoder()
    skill = StairSkill(
        FrozenActor(), d, d, reward_version=EDGE_CATCH_REWARD, action_version=ATOMIC_ACTION
    )
    core = skill.environment_class(Core)(skill)
    skill.reset(core, core.ids)
    skill.motion_owned[:] = True
    groups = core.motion_stair_readback["tread_contact_body_groups"]
    assert groups["main_wheels_model_order"] == ["left_wheel", "right_wheel"]
    assert groups["chassis"] == "robot" and groups["other"] == ["left_lower_leg"]
    core.sample["wheel_riser_N"][0, 1] = 6
    core.sample["wheel_top_N"][:] = torch.tensor([20, 31])
    core.sample["guide_top_N"].fill_(45)
    core.sample["chassis_top_N"].fill_(56)
    core.sample["other_tread_top_N"].fill_(73)
    core.motion_timing.base.tick += 1
    skill.sample()
    catch = skill.progress.continuous.edge_catch
    assert skill.progress.impact.tolist() == [True, False]
    assert not skill.progress.reward.any()
    assert not skill.stair_owned.any()
    torch.testing.assert_close(catch.impulse[0], torch.tensor([20, 31, 45, 56, 73]) * PHYSICS_DT)
    assert not catch.impulse[1].any()
    # The same tick is sampled again before the actor adopts the targets.
    impulse = catch.impulse.clone()
    skill.sample()
    assert torch.equal(impulse, catch.impulse)
    top, riser, validity = core.pairs()
    validity[0, 0] = -1  # A guide pair is invalid while the impact is already latched.
    skill.contact_pairs.read = lambda: (top, riser, validity)
    core.motion_timing.base.tick += 1
    skill.sample()
    assert skill.progress.contact_fault.tolist() == [True, False]
    assert torch.equal(impulse, catch.impulse)


def test_course_training_windows_do_not_advance_without_contact_coverage():
    course = Course()
    bad = [MINIMUM_IMPACTS * 3, MINIMUM_IMPACTS, MINIMUM_IMPACTS, 0, 0, 0.0]
    good = [MINIMUM_IMPACTS, MINIMUM_IMPACTS, MINIMUM_IMPACTS, 0, 0, 0.0]
    for update, row in [(REVIEW_EVERY, bad), (REVIEW_EVERY * 2, good)]:
        course.record([row, [0] * 6, [0] * 6])
        review = course.review(update)
        assert review["next_level"] == 0
    assert course.streak == 1
    resumed = Course()
    resumed.restore(course.state_dict())
    resumed.record([good, [0] * 6, [0] * 6])
    assert resumed.review(REVIEW_EVERY * 3)["next_level"] == 1


def test_contact_timeout_is_finite_and_never_credited_to_unowned_motion():
    p = Progress(2, "cpu")
    base = physical()
    active = torch.ones(2, dtype=torch.bool)
    p.approach_ticks.fill_(round(APPROACH_SECONDS / PHYSICS_DT))
    p.observe(base, approach=active, stair=~active)
    ends, stood = p.finish(~active, controlled=~active)
    assert ends.all() and not stood.any() and not p.reward.any()
    assert p.drain_counts()[0][:5] == [2, 0, 0, 0, 0]


def test_formal_worker_adapter_reuses_ppo_masks_and_saves_full_stair_state(tmp_path, monkeypatch):
    from native_stand.artifacts.metrics import MetricsWriter
    from native_stand.simulation.isaac import stair_backend

    job = load_job_config(RECIPE)
    job = replace(
        job,
        model=replace(job.model, actor_hidden_dims=(16,), critic_hidden_dims=(16,)),
        runtime=replace(job.runtime, device="cpu", envs=2, steps_per_env=4),
        ppo=replace(job.ppo, epochs=1, minibatches=1),
        limits=replace(job.limits, formal_updates=5),
    )
    approach_model = tmp_path / "source.pt"
    approach_model.write_bytes(b"identified CPU fixture source")

    def factory(job, measurement):
        if job.action.version == ATOMIC_ACTION:
            d = decoder()
            skill = StairSkill(
                FrozenActor(),
                d,
                d,
                reward_version=job.reward.version,
                action_version=job.action.version,
                compact_execution=stair_backend.SERIAL_EXECUTION_KEY in job.assets,
            )
            core = skill.environment_class(Core)(skill)
            env = TrainingEnvironment(core, NS(close=lambda: None), skill, {}, {}, {}, job=job)
            env.references["atomic_stair_seed"] = {
                "path": str(atomic_seed),
                "sha256": file_sha256(atomic_seed),
            }
        else:
            env = make_fixture(reward_version=job.reward.version, action_version=job.action.version)
        env.references["motion_controller"] = {
            "path": str(approach_model),
            "sha256": file_sha256(approach_model),
        }
        return env

    monkeypatch.setattr(stair_backend, "available", lambda _: (True, ""))
    monkeypatch.setattr(stair_backend, "validate_job", lambda _: None)
    monkeypatch.setattr(stair_backend, "make_measured_env", factory)

    class Context:
        runtime_restored = False

        def __init__(self, job, directory):
            self.job = job
            self.run_dir = directory
            self.refs = ModelIndex(tmp_path / "models.json")
            self.updates_used = self.samples_used = 0
            self.saved = None
            self.metrics = []
            self.first_update = 0
            self.source_identity = {}
            self.config = job.as_run_record()
            self.logical_run_id = directory.name + "-logical-id"
            write_json(
                directory / "run.json",
                {
                    "run_id": directory.name,
                    "logical_run_id": self.logical_run_id,
                    "limits": {"formal_updates": job.limits.formal_updates},
                    "config": self.config,
                    "source": self.source_identity,
                },
            )

        def stage_remaining(self, _):
            return 1

        def startup_stage(self, _):
            pass

        def wall_budget_left(self):
            return None

        def output_bytes_left(self):
            return None

        def stop_requested(self):
            return False

        def charge(self, updates):
            self.updates_used += updates
            self.samples_used += updates * self.job.runtime.samples_per_update

        def record(self, row):
            self.metrics.append(row)

        def save(self, payload, *, update, actor_changed, stage):
            assert actor_changed
            path = save_full(
                self.run_dir / "checkpoints" / f"u{update}.pt",
                {
                    **payload,
                    "run_identity": str(self.run_dir),
                    "logical_run_id": self.logical_run_id,
                    "update": update,
                    "stage": stage,
                    "config_contract_sha256": json_digest(
                        {
                            k: self.config[k]
                            for k in (
                                "model",
                                "observation",
                                "action",
                                "control",
                                "reward",
                                "curriculum",
                                "ppo",
                            )
                        }
                    ),
                },
            )
            self.saved = {
                "checkpoint": str(path),
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
                "update": update,
                "stage": stage,
            }
            return self.saved

        def latest_reference(self):
            return self.saved

        def curriculum_state(self):
            return {}

        def verify_first_update(self):
            self.first_update = self.updates_used

        def total_updates_before(self, _):
            return 0

        def restore_runtime_state(self, state):
            self.runtime_restored = True

    ctx = Context(job, tmp_path / "old")
    result = _execute_stage(ctx, "formal", None)
    assert ctx.updates_used == result.updates == ctx.first_update == 1
    assert ctx.metrics[0]["frozen_motion_catchup_steps"] == 1
    assert ctx.metrics[0]["stair_owned_samples"] == ctx.metrics[0]["non_stair_samples"] == 4
    assert result.actor_updates == 1 and ctx.metrics[0]["reward_mean"] > 0
    saved = load_source(ctx.saved["checkpoint"])
    assert saved.payload["optimizer"]["state"]
    assert saved.payload["runtime_state"]["physical_resume"] is False
    adapter = StairAdapter(dispatch.backend_for(job))
    adapter.build(ctx, "formal", saved)
    try:
        assert ctx.runtime_restored and adapter.ppo.critic_control_only
        assert adapter.binding == saved.payload["stair_contract_sha256"]
        assert not adapter.env.observations()[CONTROL_KEY].any()
        for name, value in adapter.ppo.actor.state_dict().items():
            assert torch.equal(value, saved.payload["actor"][name])
        assert torch.equal(
            adapter.env.core.identified_dr.episodes,
            saved.payload["runtime_state"]["reset_counters"] + 1,
        )
    finally:
        adapter.close()

    state = write_json(
        ctx.run_dir / "state.json",
        {
            "run_id": ctx.run_dir.name,
            "status": "STOPPED_BOUNDED",
            "stage": "formal",
            "failure": None,
            "latest_model": ctx.saved,
            "updates_used": ctx.updates_used,
            "samples_used": ctx.samples_used,
        },
    )
    budget = write_json(
        ctx.run_dir / "budget.json",
        {
            "authorized": True,
            "limits": {"formal": 5, "smoke": 0},
            "used": {"formal": 1, "smoke": 0},
            "attempts": {"first": {"status": "STOPPED_BOUNDED"}},
        },
    )
    lineage = {
        f"source_{path.stem}": {"path": str(path), "sha256": file_sha256(path)}
        for path in (ctx.run_dir / "run.json", state, budget)
    }
    recipe = load_job_config(TREAD_RECIPE)
    new = replace(
        job,
        name=recipe.name,
        reward=recipe.reward,
        curriculum=recipe.curriculum,
        initialization=InitializationConfig(
            mode="full", checkpoint=saved.path, sha256=saved.sha256
        ),
        limits=replace(job.limits, formal_updates=4),
        assets={**job.assets, stair_backend.CONTINUATION_KEY: lineage},
    )
    with pytest.raises(ValueError, match="unspent budget"):
        stair_backend.tread_continuation(replace(new, limits=job.limits))
    with pytest.raises(ValueError, match="learner or plant"):
        stair_backend.tread_continuation(replace(new, ppo=replace(new.ppo, gamma=0.98)))
    with pytest.raises(ValueError, match="source identity differs: state"):
        wrong_state = {**lineage, "source_state": {**lineage["source_state"], "sha256": "0" * 64}}
        stair_backend.tread_continuation(
            replace(new, assets={**new.assets, stair_backend.CONTINUATION_KEY: wrong_state})
        )

    continued = Context(new, tmp_path / "tread")
    result = _execute_stage(continued, "formal", None)
    assert result.updates == continued.updates_used == continued.first_update == 1
    assert not continued.runtime_restored and continued.metrics[0]["stair_owned_samples"] == 4
    assert "dual_tread_held" in continued.metrics[0]["stair_ended_episodes"][0]
    next_payload = load_source(continued.saved["checkpoint"]).payload
    for parameter, item in saved.payload["optimizer"]["state"].items():
        assert next_payload["optimizer"]["state"][parameter]["step"] == item["step"] + 1
    assert torch.equal(next_payload["std"], saved.payload["std"])
    assert next_payload["stair_contract_sha256"] == saved.payload["stair_contract_sha256"]
    assert next_payload["runtime_state"]["course"]["version"] == TREAD_COURSE
    assert next_payload["warmup_updates_done"] == 0

    terminal = write_json(
        continued.run_dir / "state.json",
        {
            "run_id": continued.run_dir.name,
            "status": "FAILED",
            "stage": "formal",
            "failure": "pre-reset fault fixture",
            "attempt_id": "failed",
            "latest_model": continued.saved,
            "updates_used": 3,
            "samples_used": 3 * new.runtime.samples_per_update,
        },
    )
    settled = write_json(
        continued.run_dir / "budget.json",
        {
            "authorized": True,
            "limits": {"formal": 4, "smoke": 0},
            "used": {"formal": 3, "smoke": 0},
            "attempts": {"failed": {"status": "FAILED"}},
        },
    )
    repair_refs = {
        "mode": stair_backend.AFTER_FAULT,
        **{
            f"source_{path.stem}": {"path": str(path), "sha256": file_sha256(path)}
            for path in (continued.run_dir / "run.json", terminal, settled)
        },
    }
    latest = load_source(continued.saved["checkpoint"])
    repair = replace(
        new,
        initialization=InitializationConfig(
            mode="full", checkpoint=latest.path, sha256=latest.sha256
        ),
        limits=replace(new.limits, formal_updates=1),
        assets={**new.assets, stair_backend.CONTINUATION_KEY: repair_refs},
    )
    retry = stair_backend.tread_continuation(repair)
    stair_backend.validate_tread_source(
        retry, latest.payload, latest.payload["required_dependencies"]
    )
    assert retry[1]["updates_used"] == 3 and latest.payload["update"] == 1
    with pytest.raises(ValueError, match="unspent budget"):
        stair_backend.tread_continuation(
            replace(repair, limits=replace(new.limits, formal_updates=3))
        )

    revision = load_job_config(RECENTER_RECIPE)
    recenter = replace(
        repair,
        model=replace(repair.model, action_version=revision.action.version),
        action=revision.action,
        reward=revision.reward,
        curriculum=revision.curriculum,
        assets={
            **repair.assets,
            "stair_impact_solver": revision.assets["stair_impact_solver"],
            stair_backend.CONTINUATION_KEY: {
                **repair_refs,
                "mode": stair_backend.RECENTER_TRANSITION,
            },
        },
    )
    recentered = Context(recenter, tmp_path / "recenter")
    assert _execute_stage(recentered, "formal", None).updates == 1
    rs = load_source(recentered.saved["checkpoint"]).payload
    assert (
        rs["action_version"] == TUCK_ACTION
        and rs["interface_version"] == latest.payload["interface_version"]
    )
    assert rs["output_contract"]["coordinated_tuck"]["max_leg_halfwidth_rad"] == 0.60
    assert rs["stair_contract_sha256"] != latest.payload["stair_contract_sha256"]
    assert rs["runtime_state"]["course"]["version"] == RECENTER_COURSE
    assert "underbody_held" in recentered.metrics[0]["stair_ended_episodes"][0]
    assert all(k == "log_std" or torch.isfinite(v).all() for k, v in rs["actor"].items())

    # A source repair can also follow a clean, bounded diagnostic. In that
    # case the selected full checkpoint must be at the final charged update.
    normal_state = json.loads(terminal.read_text())
    normal_state.update(status="STOPPED_BOUNDED", failure=None)
    write_json(terminal, normal_state)
    same_course = {
        **repair_refs,
        "mode": stair_backend.REPAIRED_SOURCE,
        "source_state": {"path": str(terminal), "sha256": file_sha256(terminal)},
    }
    clean = replace(repair, assets={**repair.assets, stair_backend.CONTINUATION_KEY: same_course})
    with pytest.raises(ValueError, match="latest full save"):
        stair_backend.tread_continuation(clean)
    normal_state.update(updates_used=1, samples_used=new.runtime.samples_per_update)
    write_json(terminal, normal_state)
    normal_budget = json.loads(settled.read_text())
    normal_budget["used"]["formal"] = 1
    normal_budget["attempts"]["failed"]["status"] = "STOPPED_BOUNDED"
    write_json(settled, normal_budget)
    same_course.update(
        source_state={"path": str(terminal), "sha256": file_sha256(terminal)},
        source_budget={"path": str(settled), "sha256": file_sha256(settled)},
    )
    assert (
        stair_backend.tread_continuation(
            replace(clean, limits=replace(new.limits, formal_updates=3))
        )[1]["status"]
        == "STOPPED_BOUNDED"
    )

    from native_stand.learning.inference import InferenceSpec, build_actor
    from native_stand.tasks.stair import atomic

    fast = load_job_config(ATOMIC_RECIPE.with_name("stair_atomic025_fast_prepared.json"))
    spec = InferenceSpec(
        atomic.KIND, 31, (16,), 6, atomic.input_contract(), atomic.output_contract([0.0] * 4)
    )
    atomic_seed = tmp_path / "atomic_actor.pt"
    torch.save(
        {"actor": build_actor(spec).state_dict(), "inference_spec": spec.record()}, atomic_seed
    )
    atomic_root = tmp_path / "atomic_source"
    allocation = write_json(tmp_path / "initial_allocation.json", {"new_run": str(atomic_root)})
    atomic_job = replace(
        fast,
        name=atomic_root.name,
        model=replace(fast.model, actor_hidden_dims=(16,), critic_hidden_dims=(16,)),
        runtime=job.runtime,
        limits=job.limits,
        ppo=replace(fast.ppo, epochs=1, minibatches=1, critic_warmup_updates=0),
        initialization=InitializationConfig("actor_only", atomic_seed, file_sha256(atomic_seed)),
        assets={
            **fast.assets,
            "stair_atomic_policy": spec.record(),
            stair_backend.ATOMIC_BUDGET_KEY: {
                "allocation": {"path": str(allocation), "sha256": file_sha256(allocation)}
            },
        },
    )
    original = Context(atomic_job, atomic_root)
    assert _execute_stage(original, "formal", None).updates == 1
    initial = load_source(original.saved["checkpoint"])
    normal_state.update(
        run_id=atomic_root.name, latest_model=original.saved, updates_used=1, samples_used=8
    )
    write_json(atomic_root / "state.json", normal_state)
    normal_budget.update(limits={"formal": 5, "smoke": 0})
    normal_budget["attempts"]["failed"]["updates"] = 1
    write_json(atomic_root / "budget.json", normal_budget)
    target = tmp_path / "atomic_serial"
    serial_refs = {
        "mode": stair_backend.SERIAL_CONTINUATION,
        "target_run": str(target),
        **{
            f"source_{name}": {
                "path": str(atomic_root / f"{name}.json"),
                "sha256": file_sha256(atomic_root / f"{name}.json"),
            }
            for name in ("run", "state", "budget")
        },
    }
    serial = replace(
        atomic_job,
        name=target.name,
        initialization=InitializationConfig("full", initial.path, initial.sha256),
        limits=replace(atomic_job.limits, formal_updates=4),
        assets={
            **atomic_job.assets,
            stair_backend.CONTINUATION_KEY: serial_refs,
            stair_backend.SERIAL_EXECUTION_KEY: stair_backend.SERIAL_EXECUTION,
        },
    )
    with pytest.raises(ValueError, match="unspent budget"):
        stair_backend.tread_continuation(replace(serial, limits=atomic_job.limits))
    with pytest.raises(ValueError, match="learner or plant"):
        stair_backend.tread_continuation(replace(serial, runtime=replace(job.runtime, envs=4)))
    optimized = Context(serial, target)
    assert _execute_stage(optimized, "formal", None).updates == 1
    result = load_source(optimized.saved["checkpoint"]).payload
    assert result["warmup_updates_done"] == 0
    assert result["stair_contract_sha256"] == initial.payload["stair_contract_sha256"]
    assert torch.equal(result["std"], initial.payload["std"])
    assert result["runtime_state"]["course"]["window_start"] == 1
    assert torch.equal(
        result["runtime_state"]["reset_counters"],
        initial.payload["runtime_state"]["reset_counters"] + 1,
    )
    assert result["optimizer"]["state"].keys() == initial.payload["optimizer"]["state"].keys()
    for key, item in result["optimizer"]["state"].items():
        assert item["step"] == initial.payload["optimizer"]["state"][key]["step"] + 1
    assert (
        optimized.metrics[0]["motion_controller_rows"]
        < optimized.metrics[0]["motion_controller_dense_baseline_rows"]
    )
    trace = tmp_path / "published_metrics.jsonl"
    assert MetricsWriter(trace, every_updates=1, tensorboard=False).write(optimized.metrics[0])
    published = json.loads(trace.read_text())
    for key in (
        "motion_controller_rows",
        "motion_controller_dense_baseline_rows",
        "joined_observation_checks",
    ):
        assert published[key] == optimized.metrics[0][key]

    # The predecessor is itself a full continuation. Keep its learner and
    # exact balance; the declared reset exchange is the only added asset.
    normal_state.update(run_id=target.name, latest_model=optimized.saved)
    write_json(target / "state.json", normal_state)
    normal_budget["limits"]["formal"] = 4
    write_json(target / "budget.json", normal_budget)
    next_target = tmp_path / "atomic_buffered_reset"
    buffered = replace(
        serial,
        name=next_target.name,
        initialization=InitializationConfig(
            "full", Path(optimized.saved["checkpoint"]), optimized.saved["sha256"]
        ),
        limits=replace(serial.limits, formal_updates=3),
        assets={
            **serial.assets,
            stair_backend.PROPERTY_RESET_KEY: stair_backend.PROPERTY_RESET,
            stair_backend.CONTINUATION_KEY: {
                **serial_refs,
                "target_run": str(next_target),
                **{
                    f"source_{name}": {
                        "path": str(target / f"{name}.json"),
                        "sha256": file_sha256(target / f"{name}.json"),
                    }
                    for name in ("run", "state", "budget")
                },
            },
        },
    )
    with pytest.raises(ValueError, match="learner or plant"):
        stair_backend.tread_continuation(
            replace(buffered, assets={**buffered.assets, stair_backend.PROPERTY_RESET_KEY: "other"})
        )
    following = Context(buffered, next_target)
    assert _execute_stage(following, "formal", None).updates == 1
    continued = load_source(following.saved["checkpoint"]).payload
    assert continued["stair_contract_sha256"] == result["stair_contract_sha256"]
    assert torch.equal(continued["std"], result["std"])
    for key, item in continued["optimizer"]["state"].items():
        assert item["step"] == result["optimizer"]["state"][key]["step"] + 1

    # Reward-only successor of a normally settled buffered run. A different
    # init mode, unbound reward edit or budget would create a different job.
    normal_state.update(run_id=next_target.name, latest_model=following.saved)
    write_json(next_target / "state.json", normal_state)
    normal_budget["limits"]["formal"] = 3
    write_json(next_target / "budget.json", normal_budget)
    reward_target = tmp_path / "atomic_post_clear"
    timed = replace(
        buffered,
        name=reward_target.name,
        reward=replace(buffered.reward, version=POST_CLEAR_REWARD),
        initialization=InitializationConfig(
            "full", Path(following.saved["checkpoint"]), following.saved["sha256"]
        ),
        limits=replace(buffered.limits, formal_updates=2),
        assets={
            **buffered.assets,
            stair_backend.CONTINUATION_KEY: {
                "mode": POST_CLEAR_CONTINUATION,
                "target_run": str(reward_target),
                **{
                    f"source_{name}": {
                        "path": str(next_target / f"{name}.json"),
                        "sha256": file_sha256(next_target / f"{name}.json"),
                    }
                    for name in ("run", "state", "budget")
                },
            },
        },
    )
    with pytest.raises(ValueError, match="only the rolling v3 to v4 reward change"):
        stair_backend.tread_continuation(replace(timed, reward=replace(timed.reward, dt=0.02)))
    with pytest.raises(ValueError, match="learner or plant"):
        stair_backend.tread_continuation(
            replace(
                timed,
                assets={
                    k: v for k, v in timed.assets.items() if k != stair_backend.PROPERTY_RESET_KEY
                },
            )
        )
    revised = Context(timed, reward_target)
    assert _execute_stage(revised, "formal", None).updates == 1
    saved_timed = load_source(revised.saved["checkpoint"]).payload
    assert saved_timed["stair_contract_sha256"] == continued["stair_contract_sha256"]
    assert torch.equal(saved_timed["std"], continued["std"])
    for key, item in saved_timed["optimizer"]["state"].items():
        assert item["step"] == continued["optimizer"]["state"][key]["step"] + 1

    # A new grant preserves learning and settlement, with an independent ceiling.
    normal_state.update(run_id=reward_target.name, latest_model=revised.saved)
    write_json(reward_target / "state.json", normal_state)
    normal_budget["limits"]["formal"] = 2
    write_json(reward_target / "budget.json", normal_budget)
    grant_target = tmp_path / "atomic_new_grant"
    settled_refs = {
        f"source_{path.stem}": {"path": str(path), "sha256": file_sha256(path)}
        for path in (reward_target / name for name in ("run.json", "state.json", "budget.json"))
    }
    grant = write_json(
        tmp_path / "new_grant.json",
        {
            "version": stair_backend.NEW_GRANT,
            "status": "APPROVED",
            "target_run": str(grant_target),
            **settled_refs,
            "source_checkpoint_sha256": revised.saved["sha256"],
            "source_updates_charged": 1,
            "retired_remaining_updates": 1,
            "formal_updates": 10_000,
            "wall_clock_s": None,
        },
    )
    grant_lineage = {
        **settled_refs,
        "mode": GRANT_CONTINUATION,
        "target_run": str(grant_target),
    }
    refresh = replace(
        timed,
        name=grant_target.name,
        initialization=InitializationConfig(
            "full", Path(revised.saved["checkpoint"]), revised.saved["sha256"]
        ),
        limits=replace(timed.limits, formal_updates=10_000),
        assets={**timed.assets, stair_backend.CONTINUATION_KEY: grant_lineage},
    )
    with pytest.raises(ValueError, match="SHA-bound record"):
        stair_backend.tread_continuation(refresh)
    grant_lineage["new_authorization"] = {"path": str(grant), "sha256": file_sha256(grant)}
    with pytest.raises(ValueError, match="differs from the settled source or allocation"):
        stair_backend.tread_continuation(
            replace(refresh, limits=replace(refresh.limits, formal_updates=10_001))
        )
    with pytest.raises(ValueError, match="learner or plant"):
        stair_backend.tread_continuation(
            replace(refresh, reward=replace(refresh.reward, version=ATOMIC_ROLLING_REWARD))
        )
    newborn = Context(refresh, grant_target)
    assert _execute_stage(newborn, "formal", None).updates == 1
    renewed = load_source(newborn.saved["checkpoint"]).payload
    assert renewed["stair_contract_sha256"] == saved_timed["stair_contract_sha256"]
    assert torch.equal(renewed["std"], saved_timed["std"])
    assert renewed["warmup_updates_done"] == saved_timed["warmup_updates_done"]
    for parameter, item in saved_timed["optimizer"]["state"].items():
        assert renewed["optimizer"]["state"][parameter]["step"] == item["step"] + 1
    for ref in settled_refs.values():
        assert file_sha256(ref["path"]) == ref["sha256"]
    receipt = read_json(grant_target / "source/stair_semantics.json")["reward_continuation"]
    assert receipt["source_course_restored"] and receipt["allocated_updates"] == 10_000
    assert receipt["new_authorization"] == grant_lineage["new_authorization"]

    # The repair inherits the old learner, including its saved course, but the
    # completed updates after that save have already spent their authorization.
    repair_target = tmp_path / "atomic_after_fault"
    write_json(
        grant_target / "state.json",
        {
            **normal_state,
            "run_id": grant_target.name,
            "latest_model": newborn.saved,
            "updates_used": 3,
            "samples_used": 3 * refresh.runtime.samples_per_update,
            "status": "FAILED",
            "failure": "step safety fixture",
        },
    )
    write_json(
        grant_target / "budget.json",
        {
            **normal_budget,
            "limits": {"smoke": 0, "formal": 10_000},
            "used": {"smoke": 0, "formal": 3},
            "attempts": {"failed": {"status": "FAILED", "updates": 3}},
        },
    )
    fault_refs = {
        f"source_{path.stem}": {"path": str(path), "sha256": file_sha256(path)}
        for path in (grant_target / name for name in ("run.json", "state.json", "budget.json"))
    }
    repair_lineage = {**fault_refs, "mode": FAULT_CONTINUATION, "target_run": str(repair_target)}
    repair = replace(
        refresh,
        name=repair_target.name,
        initialization=InitializationConfig(
            "full", Path(newborn.saved["checkpoint"]), newborn.saved["sha256"]
        ),
        limits=replace(refresh.limits, formal_updates=9_997),
        assets={**refresh.assets, stair_backend.CONTINUATION_KEY: repair_lineage},
    )
    with pytest.raises(ValueError, match="exact unspent budget"):
        stair_backend.tread_continuation(
            replace(repair, limits=replace(repair.limits, formal_updates=9_999))
        )
    with pytest.raises(ValueError, match="exact unspent budget"):
        stair_backend.tread_continuation(
            replace(
                repair,
                assets={
                    **repair.assets,
                    stair_backend.CONTINUATION_KEY: {**repair_lineage, "mode": SERIAL_CONTINUATION},
                },
            )
        )
    repaired = Context(repair, repair_target)
    assert _execute_stage(repaired, "formal", None).updates == 1
    repaired_payload = load_source(repaired.saved["checkpoint"]).payload
    assert repaired_payload["stair_contract_sha256"] == renewed["stair_contract_sha256"]
    assert (
        repaired_payload["runtime_state"]["course"]["level"]
        == renewed["runtime_state"]["course"]["level"]
    )
    for parameter, item in renewed["optimizer"]["state"].items():
        assert repaired_payload["optimizer"]["state"][parameter]["step"] == item["step"] + 1
    receipt = read_json(repair_target / "source/stair_semantics.json")["reward_continuation"]
    assert receipt["previous_updates_charged"] == 3 and receipt["charged_without_checkpoint"] == 2
    assert receipt["source_course_restored"] and receipt["allocated_updates"] == 9_997
    for ref in fault_refs.values():
        assert file_sha256(ref["path"]) == ref["sha256"]

    # A settled v4 checkpoint has the old row layout and an unfinished
    # confirmation. V5 takes the full learner and level, not those counts.
    old_course = Course(ATOMIC_ROLLING_COURSE)
    old_course.restore(repaired_payload["runtime_state"]["course"])
    old_course.level, old_course.streak = 2, 1
    old_course.window[2][0] = 23
    newer_save = save_full(
        repair_target / "checkpoints" / "u1_with_course.pt",
        {
            **repaired_payload,
            "runtime_state": {
                **repaired_payload["runtime_state"],
                "course": old_course.state_dict(),
            },
        },
    )
    latest = load_source(newer_save)
    normal_state.update(
        run_id=repair_target.name,
        latest_model={
            **repaired.saved,
            "checkpoint": str(latest.path),
            "sha256": latest.sha256,
            "bytes": latest.path.stat().st_size,
        },
    )
    normal_budget["limits"]["formal"] = 9_997
    write_json(repair_target / "state.json", normal_state)
    write_json(repair_target / "budget.json", normal_budget)
    catch_target = tmp_path / "atomic_edge_catch"
    catch_recipe = load_job_config(EDGE_CATCH_RECIPE)
    catch_job = replace(
        repair,
        name=catch_target.name,
        initialization=InitializationConfig("full", latest.path, latest.sha256),
        limits=replace(repair.limits, formal_updates=9_996),
        reward=catch_recipe.reward,
        curriculum=catch_recipe.curriculum,
        assets={
            **repair.assets,
            stair_backend.CONTINUATION_KEY: {
                "mode": EDGE_CATCH_CONTINUATION,
                "target_run": str(catch_target),
                **{
                    f"source_{path.stem}": {"path": str(path), "sha256": file_sha256(path)}
                    for path in (
                        repair_target / name for name in ("run.json", "state.json", "budget.json")
                    )
                },
            },
        },
    )
    with pytest.raises(ValueError, match="v4 to v5 reward and statistics"):
        stair_backend.tread_continuation(replace(catch_job, curriculum=repair.curriculum))
    with pytest.raises(ValueError, match="exact unspent budget"):
        stair_backend.tread_continuation(replace(catch_job, limits=repair.limits))
    caught = Context(catch_job, catch_target)
    assert _execute_stage(caught, "formal", None).updates == 1
    catch_save = load_source(caught.saved["checkpoint"])
    payload = catch_save.payload
    assert payload["stair_contract_sha256"] == repaired_payload["stair_contract_sha256"]
    assert payload["warmup_updates_done"] == repaired_payload["warmup_updates_done"]
    assert torch.equal(payload["std"], repaired_payload["std"])
    for key, item in payload["optimizer"]["state"].items():
        assert item["step"] == repaired_payload["optimizer"]["state"][key]["step"] + 1
    course = payload["runtime_state"]["course"]
    assert course["version"] == EDGE_CATCH_COURSE and course["level"] == 2
    assert course["window_start"] == 1 and course["streak"] == 0 and not course["confirmed"]
    assert course["window"][2][0] != 23
    fields = caught.metrics[0]["stair_ended_episodes"][2]
    assert "main_tread_load_first" in fields and "chassis_tread_impulse_sum_Ns" in fields
    receipt = read_json(catch_target / "source/stair_semantics.json")["reward_continuation"]
    assert receipt["source_course_restored"] and not receipt["source_course_confirmation_carried"]
    assert receipt["allocated_updates"] == 9_996
    adapter = StairAdapter(dispatch.backend_for(catch_job))
    adapter.build(caught, "formal", catch_save)
    try:
        assert caught.runtime_restored
        assert adapter.env.course.state_dict() == course and adapter.env.skill.level == 2
    finally:
        adapter.close()

    # The release switch uses the same v4 reward; only execution and the
    # checkpoint queue are allowed to change. No device execution is needed
    # to test admission of the serialized CUDA job.
    v4_source = read_json(reward_target / "run.json")
    v4_source["config"]["runtime"]["device"] = "cuda:0"
    write_json(reward_target / "run.json", v4_source)
    normal_state.update(run_id=reward_target.name, latest_model=revised.saved)
    write_json(reward_target / "state.json", normal_state)
    normal_budget["limits"]["formal"] = 2
    write_json(reward_target / "budget.json", normal_budget)
    pipeline_target = tmp_path / "atomic_pipeline"
    pipeline = replace(
        timed,
        name=pipeline_target.name,
        initialization=InitializationConfig(
            "full", Path(revised.saved["checkpoint"]), revised.saved["sha256"]
        ),
        runtime=replace(timed.runtime, device="cuda:0"),
        storage=replace(timed.storage, background_checkpoints=True),
        limits=replace(timed.limits, formal_updates=1),
        assets={
            **timed.assets,
            stair_backend.SERIAL_EXECUTION_KEY: stair_backend.PIPELINED_EXECUTION,
            stair_backend.CONTINUATION_KEY: {
                "mode": SERIAL_CONTINUATION,
                "target_run": str(pipeline_target),
                **{
                    f"source_{name}": {
                        "path": str(reward_target / f"{name}.json"),
                        "sha256": file_sha256(reward_target / f"{name}.json"),
                    }
                    for name in ("run", "state", "budget")
                },
            },
        },
    )
    assert stair_backend.tread_continuation(pipeline)[0] == v4_source
    with pytest.raises(ValueError, match="unchanged storage"):
        stair_backend.tread_continuation(
            replace(pipeline, storage=replace(pipeline.storage, checkpoint_every_updates=2))
        )
    with pytest.raises(ValueError, match="learner or plant"):
        stair_backend.tread_continuation(
            replace(pipeline, reward=replace(pipeline.reward, version=ATOMIC_ROLLING_REWARD))
        )


def test_short_tread_stop_delay_braking_drift_pitch_guard_and_buckets():
    # Row 0: 1.40 m/s, 20 ms delay, stops cleanly inside 0.50 m -> stood & in_050m.
    # Row 1: 1.75 m/s, 35 ms delay, stops cleanly but overshoots to 0.72 m -> stood, not in_050m, lower reward.
    # Row 2: 2.05 m/s, 25 ms delay, keeps rolling at 0.80 m/s -> fails low-speed stop window.
    # Row 3: 1.50 m/s, 15 ms delay, hits pitch guard 0.90 rad -> attitude_guard_triggered + penalty.
    n = 4
    p = Progress(n, "cpu", reward_version=SHORT_TREAD_STOP_REWARD)
    p.handoff_delay_ticks[:] = torch.tensor([20, 35, 25, 15])
    x = physical(n)
    x["body_weight_N"] = torch.full((n,), 200.0)
    x["whole_front_rel_edge_m"] = torch.full((n,), 0.12)
    x["speed_forward_mps"] = torch.tensor([1.40, 1.75, 2.05, 1.50])
    x["planar_speed_mps"] = x["speed_forward_mps"].clone()

    # Pre-impact tick sets last_speed; impact tick latches impact_speed.
    everyone = torch.ones(n, dtype=torch.bool)
    p.observe(x, approach=everyone, stair=~everyone)
    x["wheel_riser_N"].fill_(8.0)
    p.observe(x, approach=everyone, stair=~everyone)
    assert p.impact.all() and not p.stair_ready.any()
    assert p.impact_speed.tolist() == pytest.approx([1.40, 1.75, 2.05, 1.50])

    # Advance 1 ms ticks: stair_ready must stay False until each row's delay elapses.
    x["wheel_riser_N"].zero_()
    for tick in range(1, 41):
        stair_now = p.stair_ready.clone()
        p.observe(x, approach=~p.impact, stair=stair_now)
        if tick == 14:
            assert not p.stair_ready.any()
        elif tick == 15:
            assert p.stair_ready.tolist() == [False, False, False, True]
        elif tick == 20:
            assert p.stair_ready.tolist() == [True, False, False, True]
        elif tick == 35:
            assert p.stair_ready.all()
    assert p.continuous.short_tread_stop.handoff_ticks.tolist() == [21, 36, 26, 16]

    # Row 3 triggers attitude guard during crossing.
    p.begin_policy_step()
    x["angles_rad"][3, 0] = 0.90
    p.observe(x, approach=torch.zeros_like(everyone), stair=everyone)
    assert p.continuous.short_tread_stop.attitude_guard_hit.tolist() == [False, False, False, True]
    assert p.reward[3] < -2.0
    x["angles_rad"][3, 0] = 0.0

    # All rows cross edge and take full dual-wheel support under the body.
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.06)
    x["whole_rear_rel_edge_m"].fill_(0.04)
    x["whole_front_rel_edge_m"] = torch.tensor([0.38, 0.38, 0.38, 0.38])
    x["wheel_fore_offset_m"].fill_(0.03)
    x["wheel_top_N"].fill_(100.0)
    x["other_up_N"].zero_()
    x["body_height_rel_tread_m"].fill_(0.25)
    x["angular_speed_rad_s"].zero_()
    p.begin_policy_step()
    p.observe(x, approach=torch.zeros_like(everyone), stair=everyone)

    # Row 0 brakes smoothly within 0.44 m; Row 1 slides to 0.72 m before stopping;
    # Row 2 keeps rolling at 0.80 m/s; Row 3 stays moving too fast to confirm.
    x["whole_front_rel_edge_m"] = torch.tensor([0.44, 0.72, 0.60, 0.45])
    x["speed_forward_mps"] = torch.tensor([0.05, 0.05, 0.80, 0.60])
    x["planar_speed_mps"] = x["speed_forward_mps"].clone()
    total_reward = torch.zeros(n)
    for _ in range(STAND_TICKS):
        p.begin_policy_step()
        p.observe(x, approach=torch.zeros_like(everyone), stair=everyone)
        total_reward += p.reward
    p.begin_policy_step()
    done, stood = p.finish(torch.tensor([False, False, True, True]), controlled=everyone)
    total_reward += p.reward
    assert done.all() and stood.tolist() == [True, True, False, False]
    assert total_reward[0] > total_reward[1] > total_reward[2]

    c = Course(SHORT_TREAD_STOP_COURSE)
    c.record(p.drain_counts())
    row = dict(zip(c.fields, c.window[0], strict=True))
    assert row["stood"] == 2 and row["stood_in_050m"] == 1
    assert row["attitude_guard_triggered"] == 1
    assert row["speed_12_16_impact"] == 2 and row["speed_12_16_in_050m"] == 1
    assert row["speed_16_19_impact"] == 1 and row["speed_16_19_stood"] == 1
    assert row["speed_16_19_in_050m"] == 0
    assert row["speed_19_22_impact"] == 1 and row["speed_19_22_stood"] == 0
    c.restore(c.state_dict())
    review = c.review(REVIEW_EVERY)
    assert review is not None and "short_tread_summary" in review
    summary = review["short_tread_summary"]
    assert summary["stood_in_050m_rate"] == pytest.approx(0.25)
    assert summary["attitude_guard_rate"] == pytest.approx(0.25)
    assert summary["stand_whole_front_rel_edge_mean_m"] == pytest.approx(0.58)
    assert summary["handoff_delay_mean_s"] == pytest.approx((21 + 36 + 26 + 16) / 4000.0)


def test_motion_receive_consumer_separates_clear_and_confirmation_and_resumes_window():
    p = Progress(7, "cpu", reward_version=MOTION_RECEIVE_REWARD)
    c = p.continuous.motion_receive
    active = torch.ones(7, dtype=torch.bool)
    no = ~active
    p.reset(torch.arange(7), 0)
    p.course_level[4] = 1
    x = physical(7)
    x["body_weight_N"] = torch.full((7,), 70.0)
    x["whole_front_rel_edge_m"] = torch.full((7,), 0.45)
    x["speed_forward_mps"][:] = torch.tensor([1.38, 1.68, 1.89, 2.04, 1.72, 2.13, 1.42])
    p.observe(x, approach=active, stair=no)
    x["wheel_riser_N"][:, 0] = 8
    p.observe(x, approach=active, stair=no)
    p.first_adoption_ms.fill_(25)
    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.028)
    x["whole_rear_rel_edge_m"].fill_(-0.01)  # whole-body clearance is not the receive gate
    x["body_height_rel_tread_m"].fill_(0.27)
    x["wheel_fore_offset_m"].fill_(0.115)
    x["angles_rad"].fill_(0.09)
    x["speed_forward_mps"].fill_(-0.07)
    x["planar_speed_mps"].fill_(0.07)
    x["angular_speed_rad_s"].fill_(0.60)
    p.observe(x, approach=no, stair=active)
    assert p.crossed.all() and (c.dwell == 0).all()
    x["wheel_top_N"].fill_(23)
    x["other_up_N"].zero_()
    x["chassis_top_N"][3] = 50
    x["wheel_rear_rel_edge_m"][5] = 0.01
    x["wheel_top_N"][6, 0] = 1.9
    x["speed_forward_mps"].fill_(0.43)
    x["planar_speed_mps"].fill_(0.43)
    x["whole_front_rel_edge_m"].fill_(0.67)
    for step in range(149):
        if step == 120:
            x["wheel_top_N"][1, 0] = 0
        if step == 121:
            x["wheel_top_N"][1, 0] = 23
        p.observe(x, approach=no, stair=active)
    assert not p.terminal_decision(no, controlled=active)[1].any()
    p.observe(x, approach=no, stair=active)
    assert p.terminal_decision(no, controlled=active)[1].tolist() == [
        True,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    # A native safety event on the same decision boundary takes precedence.
    safety = active.clone()
    safety[0] = False
    p.finish(safety, controlled=active)
    rows, hists = p.drain_counts(), c.drain_histograms()
    course = Course(MOTION_RECEIVE_COURSE)
    course.record(rows, histograms=hists)
    saved = course.state_dict()
    restored = Course(MOTION_RECEIVE_COURSE)
    restored.restore(saved)
    review = restored.review(50)
    summary = review["motion_receive_summary"]
    assert summary["ready_count"] == 1 and summary["impact_count"] == 6
    assert summary["first_adoption_range_ms"] == [25, 25]
    assert summary["observations"]["clear_forward_mps"]["median"] == pytest.approx(-0.07)
    assert summary["observations"]["ready_forward_mps"]["median"] == pytest.approx(0.4325)
    assert summary["observations"]["ready_front_m"]["median"] == pytest.approx(0.67)
    assert review["decision"] == "UNKNOWN" and restored.level == 0
    assert sum(sum(row) for row in restored.receive_histograms[0]) == 0
    saved["receive_histograms"][0][0][0] += 1
    with pytest.raises(ValueError, match="histogram counts"):
        restored.restore(saved)


def test_motion_receive_shaping_does_not_saturate_and_keeps_attitude_guard():
    n = 4
    p = Progress(n, "cpu", reward_version=MOTION_RECEIVE_REWARD)
    c = p.continuous.motion_receive
    valid = torch.ones(n, dtype=torch.bool)
    x = physical(n)
    x["whole_front_rel_edge_m"] = torch.full((n,), 0.46)
    x["wheel_rear_rel_edge_m"].fill_(0.03)
    x["speed_forward_mps"].fill_(-0.07)
    x["body_height_rel_tread_m"].fill_(0.25)
    args = {
        "tick": torch.full((n,), 850),
        "level": p.course_level,
        "valid": valid,
        "wheel_over": valid,
        "carries": valid,
        "foreground": torch.zeros(n),
    }
    c.observe(x, **args)
    x["whole_front_rel_edge_m"][:] = torch.tensor([0.50, 1.20, 1.45, 1.85])
    x["speed_forward_mps"][:] = torch.tensor([0.05, 0.85, 1.75, 2.50])
    x["planar_speed_mps"].copy_(x["speed_forward_mps"])
    r = c.observe(x, **args)
    assert (r[:-1] > r[1:]).all()
    assert (c.forward_cost[:-1] < c.forward_cost[1:]).all()
    assert (c.acceleration_cost[:-1] < c.acceleration_cost[1:]).all()
    x["angles_rad"][:, 0] = torch.tensor([0.40, 0.60, 0.75, 0.86])
    x["speed_forward_mps"].zero_()
    x["planar_speed_mps"].zero_()
    x["whole_front_rel_edge_m"].fill_(0.50)
    r = c.observe(x, **args)
    assert r[0] == r[1] and r[1] > r[2] > r[3]
    assert p.terminal_decision(~valid, controlled=valid)[0].tolist() == [False, False, False, True]


def test_dense_stair_pays_for_reachable_landing_without_counting_a_motion_return():
    p = Progress(4, "cpu", reward_version=MOTION_RECEIVE_DENSE_REWARD)
    landed = p.continuous.motion_receive
    active = torch.ones(4, dtype=torch.bool)
    empty = ~active
    x = physical(4)
    x["body_weight_N"] = torch.full((4,), 70.0)
    x["whole_front_rel_edge_m"] = torch.full((4,), 0.51)
    x["speed_forward_mps"].fill_(1.40)
    p.observe(x, approach=active, stair=empty)
    x["wheel_riser_N"][:, 0] = 8
    p.observe(x, approach=active, stair=empty)
    p.first_adoption_ms.fill_(25)
    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.03)
    x["whole_rear_rel_edge_m"].fill_(0.03)
    x["wheel_fore_offset_m"].fill_(0.10)
    x["wheel_top_N"].fill_(31)
    x["other_up_N"].zero_()
    x["chassis_top_N"][2] = 45
    x["speed_forward_mps"].fill_(0.75)
    x["planar_speed_mps"].fill_(0.82)
    x["angular_speed_rad_s"][:] = torch.tensor([2.33, 1.40, 1.40, 2.33])
    x["body_height_rel_tread_m"][:] = torch.tensor([0.215, 0.233, 0.233, 0.215])
    for _ in range(motion_receive.LOAD_MS + motion_receive.TRAIN_FOLLOWUP_MS - 1):
        p.observe(x, approach=empty, stair=active)
    assert not p.terminal_decision(empty, controlled=active)[0].any()
    # Interrupted contact invalidates the final 120 ms support even after first load.
    x["wheel_top_N"][3] = 0
    p.observe(x, approach=empty, stair=active)
    assert landed.training_accepted.tolist() == [True, True, False, False]
    assert not landed.present.any()
    before = p.reward.clone()
    done, strict = p.finish(empty, controlled=active)
    assert done.tolist() == [True, True, False, False] and not strict.any()
    bonus = p.reward - before
    assert bonus[1] > bonus[0] > 0 and (bonus[2:] == 0).all()
    c = Course(MOTION_RECEIVE_DENSE_COURSE)
    c.record(p.drain_counts(), histograms=landed.drain_histograms())
    c.restore(c.state_dict())
    report = c.review(50)["motion_receive_summary"]
    assert report["landing_trained"] == 2 and report["ready_count"] == 0
    assert report["observations"]["ready_forward_mps"]["median"] is None


def test_dense_stair_startup_checks_restore_at_bounded_smoke_and_check_actor_rows():
    c = Course(MOTION_RECEIVE_DENSE_COURSE)
    end = {key: 0 for key in c.fields}
    for _, _, key in motion_receive.SPEED_BUCKETS:
        for name, n in (("impact", 50), ("crossed", 50), ("protected", 0), ("landing_trained", 48)):
            end[f"speed_{key}_{name}"] = n
    critic_only = {
        "value_loss": 2.5,
        "critic_optimizer_steps": 16,
        "actor_optimizer_steps": 0,
    }
    for u in range(1, 4):
        assert c.review_startup(u, critic_only, end) is None
    resumed = Course(MOTION_RECEIVE_DENSE_COURSE)
    resumed.restore(c.state_dict())
    for u in range(4, 40):
        assert resumed.review_startup(u, critic_only, end) is None
    assert not resumed.review_startup(40, critic_only, end)["passed"]
    # Healthy late warmup succeeds; a later Actor fault after warmup still fails.
    for r in resumed.startup_rows[-10:]:
        r[0] = 0.3
    assert motion_receive.startup_review(resumed.startup_rows)["passed"]
    actor = {**critic_only, "value_loss": 0.3, "actor_optimizer_steps": 16}
    for u in range(41, 50):
        assert resumed.review_startup(u, actor, end) is None
    assert resumed.review_startup(50, actor, end)["passed"]
    resumed.startup_rows[-1][5] = 12  # protection count in the low-speed cohort
    assert not motion_receive.startup_review(resumed.startup_rows)["passed"]


def test_symmetric_receive_only_shapes_real_supported_steps_and_resets_ema():
    p = Progress(4, "cpu", reward_version=MOTION_RECEIVE_SYM_REWARD)
    c = p.continuous.motion_receive
    active = torch.ones(4, dtype=torch.bool)
    x = physical(4)
    x["whole_front_rel_edge_m"] = torch.tensor([0.40, 0.48, 0.68, 0.90])
    pos = c.position_score(x["whole_front_rel_edge_m"])
    assert pos[0] == pos[1] == 1 and pos[1] > pos[2] > pos[3]
    assert (motion_receive.symmetry_cost(torch.tensor([2.0, 3.0, 4.0])).diff() > 0).all()
    x["whole_front_rel_edge_m"].fill_(0.46)
    x["wheel_rear_rel_edge_m"].fill_(0.03)
    x["body_height_rel_tread_m"].fill_(0.25)
    x["speed_forward_mps"].fill_(0.36)
    x["planar_speed_mps"].fill_(0.36)
    x["angular_speed_rad_s"].fill_(0.90)
    x["wheel_fore_offset_m"][:, 0] = torch.tensor([0.01, 0.02, 0.06, 0.11])
    x["wheel_fore_offset_m"][:, 1] = -x["wheel_fore_offset_m"][:, 0]
    x["leg_length_m"][:, 0] += torch.tensor([0.00, 0.01, 0.02, 0.06])
    args = {
        "tick": torch.full((4,), 155),
        "level": p.course_level,
        "valid": active,
        "wheel_over": ~active,
        "carries": ~active,
        "foreground": x["wheel_fore_offset_m"].abs().amax(-1),
    }
    reward = c.observe(x, **args)
    assert (reward == reward[0]).all()
    args.update(wheel_over=active, carries=active)
    for _ in range(motion_receive.LOAD_MS - 1):
        reward = c.observe(x, **args)
    assert (reward == reward[0]).all() and not c.settled.any()
    x["angular_speed_rad_s"].fill_(0.40)
    reward = c.observe(x, **args)
    assert (reward.diff() < 0).all()
    assert c.present.tolist() == [True, True, False, False]
    assert c.settled[:, 1].tolist() == pytest.approx([0.36] * 4)
    assert c.settled[:, 4].tolist() == pytest.approx([0.02, 0.04, 0.12, 0.22])
    x["speed_forward_mps"].zero_()
    x["planar_speed_mps"].zero_()
    c.observe(x, **args)
    assert c.settled[:, 1].tolist() == pytest.approx(
        [0.36 * (1 - motion_receive.SYM_EMA_ALPHA)] * 4
    )
    c.reset(torch.tensor([0, 2]))
    assert not c.settled[[0, 2]].any()
    assert c.quality_ticks.tolist() == [0, 2, 0, 2]


def test_symmetric_receive_followup_distinguishes_early_strict_and_training_only():
    n = 6
    p = Progress(n, "cpu", reward_version=MOTION_RECEIVE_SYM_REWARD)
    c = p.continuous.motion_receive
    active = torch.ones(n, dtype=torch.bool)
    no = ~active
    x = physical(n)
    x["body_weight_N"] = torch.full((n,), 70.0)
    x["whole_front_rel_edge_m"] = torch.full((n,), 0.47)
    x["speed_forward_mps"].fill_(1.4)
    p.observe(x, approach=active, stair=no)
    x["wheel_riser_N"][:, 0] = 6
    p.observe(x, approach=active, stair=no)
    p.first_adoption_ms[:] = 23
    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.03)
    x["whole_rear_rel_edge_m"].fill_(0.03)
    x["wheel_fore_offset_m"].zero_()
    x["wheel_fore_offset_m"][2, 0] = 0.062
    x["leg_length_m"][3, 0] += 0.051
    x["wheel_top_N"].fill_(30)
    x["other_up_N"].zero_()
    x["body_height_rel_tread_m"].fill_(0.25)
    x["angular_speed_rad_s"][1:] = 0.82
    x["speed_forward_mps"][:] = torch.tensor([0.84, 0.84, 0.13, 0.13, 0.47, 0.14])
    x["planar_speed_mps"].copy_(x["speed_forward_mps"])
    for step in range(559):
        if step == 390:
            x["speed_forward_mps"][:2] = 0.18
            x["planar_speed_mps"][:2] = 0.18
        p.observe(x, approach=no, stair=active)
        if step == 399:
            # Delay strict entry until after v8's completion boundary.
            x["angular_speed_rad_s"][0] = 0.82
        if step == 411:
            x["angular_speed_rad_s"][0] = 0.14
        if step == 410:
            assert not p.terminal_decision(no, controlled=active)[0].any()
    p.observe(x, approach=no, stair=active)
    done, stood = p.terminal_decision(no, controlled=active)
    assert done.tolist() == [False, True, True, True, True, True] and not stood.any()
    c0 = p.reward.clone()
    p.finish(no, controlled=active, decision=(done, stood))
    assert (p.reward[1:] > c0[1:]).all()
    paid = p.ended[0, p.fields.index("landing_training_bonus_sum")].item()
    for _ in range(2):
        p.observe(x, approach=no, stair=active)
    only_first = torch.arange(n) == 0
    done, stood = p.finish(no, controlled=only_first)
    assert done.tolist() == stood.tolist() == [True, False, False, False, False, False]
    assert p.ended[0, p.fields.index("landing_training_bonus_sum")].item() == paid
    # A strict success may populate trained telemetry but must not get its fallback bonus.
    rows, histograms = p.drain_counts(), c.drain_histograms()
    course = Course(MOTION_RECEIVE_SYM_COURSE)
    course.record(rows, histograms=histograms)
    state = course.state_dict()
    resumed = Course(MOTION_RECEIVE_SYM_COURSE)
    resumed.restore(state)
    window = resumed.review(50)
    r = window["rows"][0]
    assert r["landing_trained"] == 6 and r["stood"] == 1
    assert r["landing_quality_pass"] == 3
    assert r["landing_training_bonus_sum"] > 0
    for key, _, _, _ in motion_receive.TRAINED_HISTOGRAMS:
        q = window["motion_receive_summary"]["observations"][key]
        assert q["count"] == 6 and q["median"] is not None
    assert window["motion_receive_summary"]["first_adoption_range_ms"] == [23, 23]
    state["receive_histograms"][0][-1][0] += 1
    with pytest.raises(ValueError, match="histogram counts"):
        resumed.restore(state)


def test_symmetric_stair_promotion_needs_quality_in_every_speed_bucket():
    course = Course(MOTION_RECEIVE_SYM_COURSE)

    def roll(window, quality_counts):
        row = dict.fromkeys(course.fields, 0)
        row.update(
            ended=120,
            impact=120,
            crossed=120,
            landing_trained=120,
            first_adoption_count=120,
            landing_quality_pass=sum(quality_counts),
        )
        for (_, _, key), q in zip(motion_receive.SPEED_BUCKETS, quality_counts, strict=True):
            for field, count in (
                ("impact", 40),
                ("crossed", 40),
                ("landing_trained", 40),
                ("landing_quality_pass", q),
            ):
                row[f"speed_{key}_{field}"] = count
        cols = motion_receive.histogram_layout(True)
        histograms = [motion_receive.empty_histograms(symmetric=True) for _ in course.levels]
        for i, (_, _, _, count_column) in enumerate(cols):
            histograms[0][i][10] = row[count_column]
        course.record(
            [list(row.values()), *[[0] * len(row) for _ in course.levels[1:]]],
            histograms=histograms,
        )
        return course.review(window)

    assert roll(50, [0, 0, 0])["decision"] == "FAILED"
    assert roll(100, [40, 40, 24])["decision"] == "FAILED" and course.level == 0
    assert roll(150, [32, 30, 28])["decision"] == "PASSED" and course.level == 0
    assert roll(200, [32, 30, 28])["next_level"] == 1


def _receive_landing(reward, n):
    p = Progress(n, "cpu", reward_version=reward)
    on = torch.ones(n, dtype=torch.bool)
    off = ~on
    x = physical(n)
    x["body_weight_N"] = torch.full((n,), 70.0)
    x["whole_front_rel_edge_m"] = torch.full((n,), 0.48)
    x["speed_forward_mps"].fill_(1.45)
    p.observe(x, approach=on, stair=off)
    x["wheel_riser_N"][:, 0] = 6
    p.observe(x, approach=on, stair=off)
    p.first_adoption_ms[:] = 23
    x["wheel_riser_N"].zero_()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_rear_rel_edge_m"].fill_(0.03)
    x["whole_rear_rel_edge_m"].fill_(0.03)
    x["wheel_fore_offset_m"].zero_()
    x["wheel_top_N"].fill_(30)
    x["other_up_N"].zero_()
    x["body_height_rel_tread_m"].fill_(0.25)
    x["speed_forward_mps"].zero_()
    x["planar_speed_mps"].zero_()
    return p, x, on, off


@pytest.mark.parametrize(
    "version,dwell",
    [
        (MOTION_RECEIVE_REWARD, 150),
        (MOTION_RECEIVE_DENSE_REWARD, 150),
        (MOTION_RECEIVE_SYM_REWARD, 150),
        (MOTION_RECEIVE_EARLY_REWARD, 50),
    ],
)
def test_receive_version_dwell_reaches_progress_and_saved_course(version, dwell):
    early = version == MOTION_RECEIVE_EARLY_REWARD
    n = 6 if early else 1
    p, x, on, off = _receive_landing(version, n)
    receive = p.continuous.motion_receive
    if early:
        x["body_height_rel_tread_m"][:] = torch.tensor([0.205, 0.204, 0.205, 0.25, 0.25, 0.25])
        x["speed_forward_mps"][:] = torch.tensor([-0.20, -0.20, -0.26, 0.0, 0.0, 0.0])
        x["planar_speed_mps"].copy_(x["speed_forward_mps"].abs())
        x["angular_speed_rad_s"][0] = 2.10
        x["angles_rad"][0] = x["angles_rad"].new_tensor([0.24, 0.20])
        x["wheel_fore_offset_m"][3, 0] = 0.051
        x["leg_length_m"][4, 0] += 0.041
        x["wheel_top_N"][5, 1] = 1.9
        # A long front does not make a short-tread success, but it must not
        # turn a well-supported state into a hard failure in this course.
        x["whole_front_rel_edge_m"][0] = 0.75
    for _ in range(dwell - 1):
        p.observe(x, approach=off, stair=on)
    assert not p.terminal_decision(off, controlled=on)[0].any()
    p.observe(x, approach=off, stair=on)
    done, stood = p.finish(off, controlled=on)
    assert done.tolist() == stood.tolist() == [True] + [False] * (n - 1)
    assert receive.dwell_ms == dwell and receive.dwell[0].item() == dwell
    course = Course(p.course_version)
    course.record(p.drain_counts(), histograms=receive.drain_histograms())
    source = course.state_dict()
    restored = Course(p.course_version)
    restored.restore(source)
    assert restored.state_dict() == source
    review = restored.review(50)
    row = review["rows"][0]
    if early:
        assert row["underbody_load_50ms"] == row["stood"] == row["landing_trained"] == 1
        assert row["underbody_load_60ms"] == row["landing_training_bonus_sum"] == 0
        obs = review["motion_receive_summary"]["observations"]
        assert len(obs) == 15
        assert obs["clear_to_ready_s"]["median"] == pytest.approx(0.05, abs=0.0125)
        assert obs["post_clear_support_breaks"]["median"] == 0
        assert obs["ready_forward_mps"]["median"] == pytest.approx(-0.20, abs=0.003)
        assert obs["ready_omega_rad_s"]["median"] == pytest.approx(2.10, abs=0.006)
        for key, *_ in motion_receive.TRAINED_HISTOGRAMS:
            assert obs[key]["count"] == 1 and obs[key]["median"] is not None
        source["receive_histograms"][0][-1][1] += 1
        with pytest.raises(ValueError, match="histogram counts"):
            restored.restore(source)
    else:
        assert row["underbody_load_60ms"] == row["stood"] == 1


def test_early_handoff_reload_counts_and_resets_at_a_real_support_break():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_EARLY_REWARD, 2)
    receive = p.continuous.motion_receive
    x["wheel_bottom_rel_tread_m"].fill_(-0.02)
    p.observe(x, approach=off, stair=on)
    assert not receive.ever_carries.any() and (receive.clear_tick < 0).all()
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_top_N"][1, 0] = 0
    for _ in range(49):
        p.observe(x, approach=off, stair=on)
    # Dropping one wheel breaks the entire 50 ms window.
    x["wheel_top_N"][0, 0] = 0
    p.observe(x, approach=off, stair=on)
    assert not p.terminal_decision(off, controlled=on)[0].any()
    assert not receive.dwell.any()
    assert receive.support_breaks.tolist() == [1, 0]
    assert receive.support_cost.tolist() == pytest.approx([0.2512, 0])
    p.observe(x, approach=off, stair=on)
    assert receive.support_breaks.tolist() == [1, 0]
    assert receive.support_cost.tolist() == pytest.approx([0.2524, 0])
    x["wheel_top_N"][0, 0] = 30
    for _ in range(50):
        p.observe(x, approach=off, stair=on)
    assert p.terminal_decision(off, controlled=on)[1].tolist() == [True, False]
    p.reset(torch.tensor([0]), 0)
    assert receive.clear_tick[0] == receive.early_load_tick[0] == -1
    assert not receive.ever_carries[0] and not receive.prev_carries[0]
    assert receive.support_breaks[0] == receive.support_cost[0] == 0


def test_early_terminal_rewards_both_faster_clear_to_ready_and_faster_impact_to_ready():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_EARLY_REWARD, 3)
    receive = p.continuous.motion_receive
    args = dict(valid=on, wheel_over=on, foreground=torch.zeros(3), level=p.course_level)
    receive.observe(x, tick=torch.tensor([450, 350, 850]), carries=off, **args)
    for dt in range(1, 56):
        tick = torch.tensor([450, 450, 850]) + dt
        receive.observe(x, tick=tick, carries=on, **args)
    assert receive.confirmation_tick(tick).tolist() == [500, 500, 900]
    p.crossed.fill_(True)
    p.first_adoption_ms.fill_(23)
    bonus, _ = receive.terminal(p, tick=tick, done=on, ready=on, trained=on)
    assert (bonus[0] > bonus[1:]).all()
    scores = receive.position_score(torch.tensor([0.43, 0.44, 0.50, 0.78, 1.18, 1.35]))
    assert scores[0] == scores[1] and (scores[1:].diff() < 0).all()


def test_early_fallback_does_not_truncate_in_progress_confirmation():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_EARLY_REWARD, 2)
    x["speed_forward_mps"].fill_(0.60)
    x["planar_speed_mps"].fill_(0.60)
    for _ in range(274):
        p.observe(x, approach=off, stair=on)
    x["speed_forward_mps"][0] = x["planar_speed_mps"][0] = 0.30
    for _ in range(26):
        p.observe(x, approach=off, stair=on)
    done, stood = p.finish(off, controlled=on)
    assert done.tolist() == [False, True] and not stood.any()
    row = dict(zip(p.fields, p.drain_counts()[0], strict=True))
    assert row["landing_trained"] == 1 and row["landing_training_bonus_sum"] > 0
    for _ in range(24):
        p.observe(x, approach=off, stair=on)
    assert p.terminal_decision(off, controlled=on)[1].tolist() == [True, False]


def test_early_course_unlocks_dr_by_stood_in_all_three_buckets():
    course = Course(MOTION_RECEIVE_EARLY_COURSE)

    def roll(update, successes):
        row = dict.fromkeys(course.fields, 0)
        row.update(
            ended=120,
            impact=120,
            crossed=120,
            stood=sum(successes),
            landing_trained=120,
            first_adoption_count=120,
            underbody_load_50ms=120,
        )
        for (_, _, key), n in zip(motion_receive.SPEED_BUCKETS, successes, strict=True):
            for field, count in (("impact", 40), ("crossed", 40), ("ready", n)):
                row[f"speed_{key}_{field}"] = count
        rows = [[0] * len(row) for _ in course.levels]
        rows[course.level] = list(row.values())
        histograms = [motion_receive.empty_histograms(early=True) for _ in course.levels]
        for i, (_, _, _, count) in enumerate(motion_receive.histogram_layout(True, early=True)):
            histograms[course.level][i][10] = row[count]
        course.record(rows, histograms=histograms)
        return course.review(update)

    assert roll(50, [40, 40, 29])["decision"] == "FAILED"
    for u, step in ((100, 0), (150, 1), (200, 1), (250, 2)):
        window = roll(u, [30, 30, 30])
        assert window["rows"][window["course_level"]]["landing_quality_pass"] == 0
        assert window["next_level"] == step
    assert [row[2] for row in course.levels] == [0.0, 0.10, 0.25]


def test_motion_receive_native_packet_deadline_and_actual_adoption():
    from native_stand.simulation.isaac.stair_skill import stair_packet_tick

    tick, transport, draw = (
        column.flatten()
        for column in torch.meshgrid(
            torch.arange(100, 110),
            torch.arange(21),
            torch.arange(4),
            indexing="ij",
        )
    )
    request = stair_packet_tick(tick, transport, draw / 3)
    actual = request + ((transport + 4) // 5) * 5
    assert (request % 10 == 0).all() and (request >= tick).all()
    assert set((actual - tick).tolist()) == set(range(15, 41))
    # Isaac supplies its global physics clock as a host integer.
    for t in range(100, 110):
        cohort = tick == t
        assert torch.equal(
            stair_packet_tick(t, transport[cohort], draw[cohort] / 3), request[cohort]
        )

    p = Progress(2, "cpu", reward_version=MOTION_RECEIVE_REWARD)
    p.impact[:] = True
    skill = object.__new__(StairSkill)
    skill.progress = p
    skill.impact_origin = torch.tensor([2, 3])
    skill.first_stair_origin = torch.tensor([20, 20])
    b = NS(tick=21, adopted_origin=torch.zeros(2, 6, dtype=torch.long))
    skill.env = NS(motion_timing=NS(base=b))
    skill._track_v4_adoption()
    assert p.first_adoption_ms.tolist() == [-1, -1]
    b.tick = 26
    b.adopted_origin.fill_(20)
    b.adopted_origin[1, 2] = 10
    skill._track_v4_adoption()
    assert p.first_adoption_ms.tolist() == [23, -1]
    b.tick = 31
    b.adopted_origin.fill_(20)
    skill._track_v4_adoption()
    assert p.first_adoption_ms.tolist() == [23, 27]


def test_short_tread_stop_actor_only_from_full_checkpoint_rebuilds_critic_and_warmup(tmp_path):
    from native_stand.learning.inference import InferenceSpec, build_actor
    from native_stand.learning.ppo.stair_atomic import build_actor as build_atomic_actor
    from native_stand.simulation.isaac import stair_backend
    from native_stand.tasks.stair import atomic

    recipe = load_job_config(SHORT_TREAD_STOP_RECIPE)
    spec = InferenceSpec(
        atomic.KIND, 31, (16,), 6, atomic.input_contract(), atomic.output_contract([0.0] * 4)
    )
    full_save = tmp_path / "old_v5" / "checkpoints" / "model_update_5901.pt"
    actor_state = build_actor(spec).state_dict()
    save_full(
        full_save,
        {
            "actor": actor_state,
            "critic": {"dummy": torch.ones(1)},
            "optimizer": {"state": {0: {"step": 99}}, "param_groups": [{}, {}]},
            "std": torch.full((6,), -1.0),
            "rng": torch.get_rng_state(),
            "counters": {"updates": 5901, "samples": 5901 * 8},
            "inference_spec": spec.record(),
            "output_contract": spec.output_contract,
            "warmup_updates_done": 2,
        },
    )
    loaded_full = load_actor_source(full_save)
    job = replace(
        recipe,
        name="stair_stop_new_grant",
        model=replace(recipe.model, actor_hidden_dims=(16,), critic_hidden_dims=(16,)),
        initialization=InitializationConfig("actor_only", full_save, loaded_full.sha256),
        limits=replace(recipe.limits, formal_updates=10_000),
        assets={**recipe.assets, "preparation_only": False, "stair_atomic_policy": spec.record()},
    )
    built = build_atomic_actor(job, loaded_full)
    assert torch.equal(built.mlp[0].weight, actor_state["mlp.0.weight"])
    assert built.log_std[0].exp().item() == pytest.approx(job.ppo.exploration_leg_rad)
    assert built.log_std[2].exp().item() == pytest.approx(job.ppo.exploration_wheel_rad_s)

    # Verify grant validation rejects tampered formal_updates or wrong target_run.
    old_root = full_save.parent.parent
    old_run = write_json(
        old_root / "run.json",
        {
            "run_id": old_root.name,
            "logical_run_id": "v5-logical",
            "limits": {"formal_updates": 9621},
            "config": {
                "action": {"version": ATOMIC_ACTION},
                "assets": {k: None for k in stair_backend.BINDINGS},
            },
        },
    )
    old_state = write_json(
        old_root / "state.json",
        {
            "run_id": old_root.name,
            "stage": "formal",
            "status": "STOPPED_BOUNDED",
            "failure": None,
            "updates_used": 5901,
            "latest_model": {
                "checkpoint": str(full_save),
                "sha256": loaded_full.sha256,
                "bytes": full_save.stat().st_size,
                "update": 5901,
                "stage": "formal",
            },
        },
    )
    old_budget = write_json(
        old_root / "budget.json",
        {
            "authorized": True,
            "limits": {"smoke": 0, "formal": 9621},
            "used": {"smoke": 0, "formal": 5901},
            "attempts": {"a1": {"status": "STOPPED_BOUNDED", "updates": 5901}},
        },
    )
    target_run = tmp_path / "hdd" / job.name
    grant_path = write_json(
        tmp_path / "grant.json",
        {
            "version": SHORT_TREAD_GRANT_VERSION,
            "status": "APPROVED",
            "target_run": str(target_run),
            "source_run": {"path": str(old_run), "sha256": file_sha256(old_run)},
            "source_state": {"path": str(old_state), "sha256": file_sha256(old_state)},
            "source_budget": {"path": str(old_budget), "sha256": file_sha256(old_budget)},
            "source_checkpoint_sha256": loaded_full.sha256,
            "source_updates_charged": 5901,
            "retired_remaining_updates": 3720,
            "formal_updates": 10_000,
            "wall_clock_s": None,
            "initialization_mode": "actor_only",
        },
    )
    grant_job = replace(
        job,
        assets={
            **job.assets,
            **{k: None for k in stair_backend.BINDINGS},
            "stair_impact_solver": None,
            SHORT_TREAD_GRANT_KEY: {"path": str(grant_path), "sha256": file_sha256(grant_path)},
        },
    )
    deps = stair_backend.atomic_dependencies(grant_job)
    assert deps["atomic_stair_seed"]["sha256"] == loaded_full.sha256
    stair_backend.validate_submission_target(grant_job, target_run.parent, job.name)
    with pytest.raises(ValueError, match="exact --run-id"):
        stair_backend.validate_submission_target(grant_job, target_run.parent, "wrong_run")
    with pytest.raises(ValueError, match="differs from the settled predecessor"):
        stair_backend.atomic_dependencies(
            replace(grant_job, limits=replace(grant_job.limits, formal_updates=10_001))
        )


def test_short_tread_stop_compact_skill_end_to_end_warmup_and_resume(tmp_path):
    from native_stand.learning.inference import InferenceSpec, build_actor
    from native_stand.simulation.driver import Backend
    from native_stand.tasks.stair import atomic

    recipe = load_job_config(SHORT_TREAD_STOP_RECIPE)
    d = decoder()
    center = d.center.centers(torch.tensor([ATOMIC_STAND_HEIGHT]))[0].tolist()
    spec = InferenceSpec(
        atomic.KIND, 31, (16,), 6, atomic.input_contract(), atomic.output_contract(center)
    )
    full_save = tmp_path / "old_v5" / "checkpoints" / "model_update_5901.pt"
    actor_state = build_actor(spec).state_dict()
    save_full(
        full_save,
        {
            "actor": actor_state,
            "critic": {"dummy": torch.ones(1)},
            "optimizer": {"state": {0: {"step": 99}}, "param_groups": [{}, {}]},
            "std": torch.full((6,), -1.0),
            "rng": torch.get_rng_state(),
            "counters": {"updates": 5901, "samples": 5901 * 8},
            "inference_spec": spec.record(),
            "output_contract": spec.output_contract,
            "warmup_updates_done": 2,
        },
    )
    loaded_full = load_actor_source(full_save)
    target_run = tmp_path / "short_stop_run"
    grant_path = write_json(tmp_path / "grant.json", {"target_run": str(target_run)})
    job = replace(
        recipe,
        name=target_run.name,
        model=replace(recipe.model, actor_hidden_dims=(16,), critic_hidden_dims=(16,)),
        initialization=InitializationConfig("actor_only", full_save, loaded_full.sha256),
        runtime=replace(recipe.runtime, device="cpu", envs=2, steps_per_env=4),
        limits=replace(recipe.limits, formal_updates=4),
        ppo=replace(recipe.ppo, epochs=1, minibatches=1, critic_warmup_updates=2),
        storage=replace(recipe.storage, background_checkpoints=False),
        assets={
            **recipe.assets,
            "preparation_only": False,
            "stair_atomic_policy": spec.record(),
            SHORT_TREAD_GRANT_KEY: {"path": str(grant_path), "sha256": file_sha256(grant_path)},
        },
    )
    motion_ref = {"path": str(full_save), "sha256": loaded_full.sha256}

    def make_env(cfg):
        skill = StairSkill(
            FrozenActor(),
            d,
            d,
            reward_version=SHORT_TREAD_STOP_REWARD,
            action_version=ATOMIC_ACTION,
            compact_execution=True,
        )
        core = skill.environment_class(Core)(skill, n=cfg.runtime.envs)
        refs = {"motion_controller": motion_ref, "atomic_stair_seed": motion_ref}
        return TrainingEnvironment(core, NS(close=lambda: None), skill, {}, refs, {}, job=cfg)

    backend = Backend(name="stair", make_env=make_env, stage_adapter_factory=StairAdapter)
    adapter = StairAdapter(backend)
    target_run.mkdir(parents=True)
    ctx = NS(
        job=job,
        run_dir=target_run,
        output=target_run / "out",
        updates_used=0,
        refs=ModelIndex(tmp_path / "models.json"),
        source_identity={"modules_sha256": "0" * 64},
        curriculum_state=lambda: {},
        total_updates_before=lambda _s: 0,
        verify_first_update=lambda: None,
        restore_runtime_state=lambda _r: None,
    )
    adapter.build(ctx, "formal", None)
    try:
        # Verify delayed handoff waits at least 15 ms (2 policy steps) before Stair takes over.
        skill = adapter.env.skill
        assert (skill.progress.handoff_delay_ticks >= 15).all()
        assert (skill.progress.handoff_delay_ticks <= 40).all()
        assert (skill.approach_target[:, 0] >= 1.10).all()
        assert (skill.approach_target[:, 0] <= 2.05).all()
        # Update 1 & 2: Critic warmup only (actor_optimizer_steps == 0).
        m1 = adapter.update_once(ctx, 1)
        assert m1["critic_warmup"] and m1["actor_optimizer_steps"] == 0
        assert m1["frozen_motion_catchup_steps"] >= 2
        ctx.updates_used = 1
        m2 = adapter.update_once(ctx, 2)
        assert m2["critic_warmup"] and m2["actor_optimizer_steps"] == 0
        ctx.updates_used = 2
        # Update 3: Actor + Critic both optimize.
        m3 = adapter.update_once(ctx, 3)
        assert not m3["critic_warmup"] and m3["actor_optimizer_steps"] > 0
        ctx.updates_used = 3
        captured = adapter.capture(ctx, {"updates": 3, "samples": 24})
        assert captured["warmup_updates_done"] == 2
        saved_path = save_full(target_run / "checkpoints/model_update_3.pt", captured)
        write_json(target_run / "run.json", {"logical_run_id": "new-run"})
        saved_payload = load_source(saved_path)
    finally:
        adapter.close()

    # Resume from the newly saved full checkpoint: warmup is done, actor optimizes immediately.
    saved_payload.payload["run_identity"] = str(target_run.resolve())
    saved_payload.payload["logical_run_id"] = "new-run"
    saved_payload.payload["config_contract_sha256"] = json_digest(
        {
            k: job.as_run_record()[k]
            for k in ("model", "observation", "action", "control", "reward", "curriculum", "ppo")
        }
    )
    saved_payload.payload["update"] = 3
    saved_payload.payload["stage"] = "formal"
    saved_payload.payload["source_identity"] = ctx.source_identity
    resumed_file = save_full(
        target_run / "checkpoints/model_update_3_resumable.pt", saved_payload.payload
    )
    resumed_source = load_source(resumed_file)
    adapter2 = StairAdapter(backend)
    adapter2.build(ctx, "formal", resumed_source)
    try:
        m4 = adapter2.update_once(ctx, 4)
        assert not m4["critic_warmup"] and m4["actor_optimizer_steps"] > 0
    finally:
        adapter2.close()


def test_quick_tuck_tread_transfer_direct_lift_without_rear_swing_and_v10_unchanged():
    from native_stand.tasks.stair.progress import TreadTransfer

    age = torch.zeros(2, dtype=torch.long)
    bilateral = torch.zeros(2, 2)
    old_t = TreadTransfer(age, bilateral, quick_tuck=False)
    new_t = TreadTransfer(age, bilateral, quick_tuck=True)
    x = physical(2)
    on = torch.ones(2, dtype=torch.bool)
    off = ~on
    # Entry touch latches entry_up = -0.36.
    kwargs = dict(
        valid=off,
        safe=on,
        across=torch.zeros(2, 2, dtype=torch.bool),
        shorten=torch.zeros(2, 2),
        rear=torch.zeros(2, 2),
        lifted=torch.zeros(2, 2),
        gap=torch.zeros(2, 2),
        near=torch.ones(2, 2),
        unload=torch.ones(2, 2),
    )
    old_t.observe(x, touch=on, **kwargs)
    new_t.observe(x, touch=on, **kwargs)
    # Pure vertical tuck/lift with zero rearward swing (rear=0) on row 0, with swing on row 1.
    x["leg_up_m"].fill_(-0.28)  # uplift = +0.08 m
    kwargs.update(
        valid=on,
        shorten=torch.full((2, 2), 0.065),
        rear=torch.tensor([[0.0, 0.0], [0.08, 0.08]]),
        lifted=torch.full((2, 2), 0.15),
    )
    old_scores, _ = old_t.observe(x, touch=off, **kwargs)
    new_scores, _ = new_t.observe(x, touch=off, **kwargs)
    assert old_scores.shape == new_scores.shape == (2, 6, 2)
    # v10 requires rear swing for back_guide (channel 2) and halves lift_guide (channel 3).
    assert (old_scores[0, 2] == 0).all()
    assert (old_scores[1, 2] > 0.9).all()
    assert old_scores[0, 3, 0].item() == pytest.approx(0.5 * old_scores[1, 3, 0].item(), rel=1e-4)
    # v11 awards full direct tuck+lift without rearward swing (row 0 == row 1).
    assert (new_scores[0, 2] > 0.9).all()
    torch.testing.assert_close(new_scores[0, 2], new_scores[1, 2], rtol=0, atol=0)
    torch.testing.assert_close(new_scores[0, 3], new_scores[1, 3], rtol=0, atol=0)
    torch.testing.assert_close(new_scores[0, 3], old_scores[1, 3], rtol=1e-3, atol=1e-3)

    # Confirm v10 prepared recipe fields and stages remain untouched.
    v10 = load_job_config(EARLY_RECEIVE_RECIPE)
    assert v10.reward.version == MOTION_RECEIVE_EARLY_REWARD
    assert v10.reward.fields["front_excess_threshold_m"] == 0.44
    assert v10.reward.fields["support_break_cost"] == 0.25
    assert v10.reward.fields["unloaded_cost_per_s"] == 1.2
    assert v10.ppo.learning_rate == 1e-5 and v10.ppo.exploration_leg_rad == 0.015


def test_quick_tuck_pre_clear_stretch_rear_costs_and_fast_clear_bonus():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_QUICK_TUCK_REWARD, 3)
    receive = p.continuous.motion_receive
    # Stay before edge clearance: wheel_bottom_rel_tread_m < -0.01.
    x["wheel_bottom_rel_tread_m"].fill_(-0.05)
    x["wheel_top_N"].zero_()
    # Row 0: clean tuck (no stretch, rear within 18 cm).
    # Row 1: reverse stretch (+4.2 cm above anchor 0.36 m).
    # Row 2: excessive rear swing (-31.6 cm).
    x["leg_length_m"][0].fill_(0.35)
    x["leg_length_m"][1].fill_(0.402)
    x["leg_length_m"][2].fill_(0.35)
    x["wheel_fore_offset_m"][0].fill_(-0.18)
    x["wheel_fore_offset_m"][1].fill_(-0.18)
    x["wheel_fore_offset_m"][2].fill_(-0.316)

    p.begin_policy_step()
    p.observe(x, approach=off, stair=on)
    # Row 0 pays neither stretch nor rear cost; rows 1 and 2 pay their respective costs.
    assert receive.pre_clear_max_stretch[0].item() == pytest.approx(0.0)
    assert receive.pre_clear_max_stretch[1].item() == pytest.approx(0.042, abs=1e-5)
    assert receive.pre_clear_max_rear[0].item() == pytest.approx(0.18, abs=1e-5)
    assert receive.pre_clear_max_rear[2].item() == pytest.approx(0.316, abs=1e-5)
    assert p.reward[0] > p.reward[1]
    assert p.reward[0] > p.reward[2]

    # Faster clearance receives a strictly higher new_clear bonus.
    p2, x2, on2, off2 = _receive_landing(MOTION_RECEIVE_QUICK_TUCK_REWARD, 2)
    r2 = p2.continuous.motion_receive
    x2["wheel_top_N"].zero_()
    x2["wheel_bottom_rel_tread_m"].zero_()
    args = dict(
        level=p2.course_level,
        valid=on2,
        wheel_over=on2,
        carries=off2,
        foreground=torch.zeros(2),
        touch=off2,
        anchor_length=p2.anchor_length,
        share=torch.ones(2),
    )
    rew = r2.observe(x2, tick=torch.tensor([250, 500]), **args)
    assert rew[0] > rew[1]
    # Once cleared, pre_clear_max_stretch/rear do not update even if leg extends afterward.
    x2["leg_length_m"].fill_(0.45)
    x2["wheel_fore_offset_m"].fill_(-0.35)
    r2.observe(x2, tick=torch.tensor([251, 501]), **args)
    assert (r2.pre_clear_max_stretch == 0).all() and (r2.pre_clear_max_rear == 0).all()


def test_quick_tuck_early_load_monotonic_peak_dwell_and_bounce_chassis_penalties():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_QUICK_TUCK_REWARD, 2)
    receive = p.continuous.motion_receive
    # Step 1: establish clearance + load on both rows, then test peak_load_dwell monotonicity.
    x["wheel_top_N"][0].fill_(30.0)
    x["wheel_top_N"][1].fill_(30.0)
    for _ in range(10):
        p.observe(x, approach=off, stair=on)
    assert receive.peak_load_dwell.tolist() == [10, 10]
    # Drop row 0 into full airborne (both wheels < 2 N), keep row 1 carrying.
    x["wheel_top_N"][0].zero_()
    p.begin_policy_step()
    p.observe(x, approach=off, stair=on)
    # Support break (0.45) + unloaded (2.5 * dt) + airborne (3.0 * dt) = 0.4555.
    assert receive.support_breaks.tolist() == [1, 0]
    assert receive.support_cost[0].item() == pytest.approx(
        0.45 + (2.5 + 3.0) * PHYSICS_DT, abs=1e-6
    )
    # Reload row 0 for 10 ticks: peak_load_dwell stays at 10 (no bounce farming!).
    x["wheel_top_N"][0].fill_(30.0)
    for _ in range(10):
        p.observe(x, approach=off, stair=on)
    assert receive.peak_load_dwell[0].item() == 10
    assert receive.peak_load_dwell[1].item() == 21
    # Verify weak-wheel density, height overshoot (>0.265 m), and chassis load (>=25% weight).
    p2, x2, on2, off2 = _receive_landing(MOTION_RECEIVE_QUICK_TUCK_REWARD, 4)
    r2 = p2.continuous.motion_receive
    # Row 0: nominal 0.25 m, clean dual load.
    # Row 1: height overshoot to 0.29 m.
    # Row 2: chassis carries >= 25% of 70 N (= 17.5 N).
    # Row 3: weak wheel is 0 N while other wheel has load (weak_wheel == 0).
    x2["wheel_top_N"][3, 0] = 0.0
    x2["body_height_rel_tread_m"][1] = 0.29
    x2["chassis_top_N"][2] = 20.0
    args = dict(
        tick=torch.full((4,), 250),
        level=p2.course_level,
        valid=on2,
        wheel_over=on2,
        carries=torch.tensor([True, True, True, False]),
        foreground=torch.zeros(4),
        touch=off2,
        anchor_length=p2.anchor_length,
        share=torch.tensor([1.0, 1.0, 0.75, 1.0]),
    )
    rew = r2.observe(x2, **args)
    assert rew[0] > rew[1]
    assert rew[0] > rew[2]
    assert rew[0] > rew[3]
    assert r2.post_clear_peak_height[1].item() == pytest.approx(0.29)


def test_quick_tuck_heading_from_quat_yaw_cost_and_stage_yaw_gate():
    import math

    # Base upright orientation facing +Y in SDK xyzw convention: +90 deg about world X -> q = (r, 0, 0, r).
    r = math.sqrt(0.5)

    def quat_yaw_pitch(yaw_deg, pitch_deg=0.0):
        # q = q_z(yaw) * q_x(90 deg + pitch) in SDK (x, y, z, w) order.
        a = math.radians(90.0 + pitch_deg) * 0.5
        b = math.radians(yaw_deg) * 0.5
        ca, sa = math.cos(a), math.sin(a)
        cb, sb = math.cos(b), math.sin(b)
        return [cb * sa, sb * sa, sb * ca, cb * ca]

    quats = torch.tensor(
        [
            [r, 0.0, 0.0, r],
            quat_yaw_pitch(0.0, 25.0),
            quat_yaw_pitch(30.0, 0.0),
            quat_yaw_pitch(-35.0, 15.0),
            quat_yaw_pitch(150.0, 0.0),
        ]
    )
    deg = torch.rad2deg(heading_from_quat(quats))
    torch.testing.assert_close(deg, torch.tensor([0.0, 0.0, 30.0, -35.0, 150.0]), atol=1e-4, rtol=0)

    # Verify yaw gate across Stage 0 (<=20 deg) and Stage 1/2 (<=15 deg), and post-clear yaw cost.
    p, x, on, off = _receive_landing(MOTION_RECEIVE_QUICK_TUCK_REWARD, 4)
    receive = p.continuous.motion_receive
    # Stage 0: row 0 = 0 deg, row 1 = 19 deg (pass), row 2 = 21 deg (fail), row 3 = 16 deg (Stage 1 fail).
    p.course_level[:] = torch.tensor([0, 0, 0, 1])
    x["heading_rad"][:] = torch.deg2rad(torch.tensor([0.0, 19.0, 21.0, 16.0]))
    p.begin_policy_step()
    p.observe(x, approach=off, stair=on)
    assert receive.present.tolist() == [True, True, False, False]
    # Higher yaw error pays larger post-clear yaw cost and lowers quality.
    assert p.reward[0] > p.reward[1] > p.reward[2]
    # Stage 2 accepts 14 deg and rejects 16 deg.
    p.course_level[3] = 2
    x["heading_rad"][3] = math.radians(14.0)
    p.observe(x, approach=off, stair=on)
    assert bool(receive.present[3]) is True
    x["heading_rad"][3] = math.radians(16.0)
    p.observe(x, approach=off, stair=on)
    assert bool(receive.present[3]) is False


def test_quick_tuck_peak_front_anti_cheat_and_five_new_histograms_restore():
    import math

    p, x, on, off = _receive_landing(MOTION_RECEIVE_QUICK_TUCK_REWARD, 2)
    receive = p.continuous.motion_receive
    # Pre-clear stretch and rear peak on row 0 before clearing.
    x["wheel_bottom_rel_tread_m"].fill_(-0.05)
    x["leg_length_m"][0].fill_(0.39)
    x["wheel_fore_offset_m"][0].fill_(-0.24)
    p.observe(x, approach=off, stair=on)

    # Clear the edge: row 0 stays compact at 0.39 m; row 1 overshoots to 0.65 m then reverses to 0.39 m.
    x["wheel_bottom_rel_tread_m"].zero_()
    x["leg_length_m"].fill_(0.36)
    x["wheel_fore_offset_m"].zero_()
    x["body_height_rel_tread_m"][0] = 0.255
    x["body_height_rel_tread_m"][1] = 0.285
    x["whole_front_rel_edge_m"][:] = torch.tensor([0.39, 0.65])
    x["heading_rad"][:] = torch.deg2rad(torch.tensor([5.0, 5.0]))
    p.observe(x, approach=off, stair=on)
    # Row 1 reverses back to 0.39 m and lowers to 0.255 m for the entire 50 ms dwell.
    x["whole_front_rel_edge_m"][1] = 0.39
    x["body_height_rel_tread_m"][1] = 0.255
    for _ in range(motion_receive.EARLY_DWELL_MS):
        p.observe(x, approach=off, stair=on)
    p.begin_policy_step()
    done, stood = p.finish(off, controlled=on)
    assert done.all() and stood.all()
    # Row 1's terminal bonus is strictly lower because peak_front = 0.65 m > 0.40 m.
    assert receive.peak_front.tolist() == pytest.approx([0.39, 0.65])
    assert p.reward[0] > p.reward[1]

    # Validate 20 histograms (15 early + 5 quick_tuck) and Course state_dict/restore roundtrip.
    course = Course(MOTION_RECEIVE_QUICK_TUCK_COURSE)
    course.record(p.drain_counts(), histograms=receive.drain_histograms())
    saved = course.state_dict()
    restored = Course(MOTION_RECEIVE_QUICK_TUCK_COURSE)
    restored.restore(saved)
    assert restored.state_dict() == saved
    review = restored.review(50)
    obs = review["motion_receive_summary"]["observations"]
    assert len(obs) == 20
    for key in (
        "impact_to_clear_s",
        "pre_clear_max_stretch_m",
        "pre_clear_max_rear_m",
        "post_clear_peak_height_m",
        "ready_yaw_drift_deg",
    ):
        assert obs[key]["count"] == 2 and obs[key]["median"] is not None
    assert obs["post_clear_peak_height_m"]["median"] == pytest.approx(0.27, abs=0.01)
    assert obs["ready_yaw_drift_deg"]["median"] == pytest.approx(5.0, abs=0.5)
    # Tampering any of the new histograms is rejected on restore.
    saved["receive_histograms"][0][-1][1] += 1
    with pytest.raises(ValueError, match="histogram counts"):
        restored.restore(saved)
    # position_score tightens front target to 0.40 m.
    scores = receive.position_score(torch.tensor([0.39, 0.40, 0.44, 0.50]))
    assert scores[0] == scores[1] == pytest.approx(1.0) and (scores[1:].diff() < 0).all()
    assert math.isclose(scores[2].item(), receive.position_score(torch.tensor([0.44])).item())


@pytest.mark.parametrize("recipe", [QUICK_TUCK_RECIPE, SETTLE_RECIPE, HOLD_RECIPE])
def test_motion_receive_isaac_attach_uses_the_validated_reward_and_stages(recipe):
    job = load_job_config(recipe)
    d = decoder()
    skill = StairSkill(
        FrozenActor(),
        d,
        d,
        reward_version=job.reward.version,
        action_version=job.action.version,
        compact_execution=True,
        fused_geometry=True,
    )
    core = skill.environment_class(Core)(skill)
    observed = core.motion_stair_readback["motion_receive"]
    assert observed["stages"] == job.curriculum.stages
    assert all(observed[key] == value for key, value in job.reward.fields.items())
    assert observed["firmware_c_in_training_loop"] is False
    assert (skill.progress.continuous.motion_receive.landing is not None) == (
        recipe in (SETTLE_RECIPE, HOLD_RECIPE)
    )


def test_settle_keeps_raw_load_clock_separate_from_rear_margin_and_protection():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_SETTLE_REWARD, 5)
    receive = p.continuous.motion_receive
    # The large speed, yaw and wheel offset would reject the old v11 gate.
    x["speed_forward_mps"].fill_(1.10)
    x["planar_speed_mps"].fill_(1.10)
    x["heading_rad"].fill_(0.40)
    x["wheel_fore_offset_m"].fill_(0.13)
    for _ in range(49):
        p.observe(x, approach=off, stair=on)
    assert not p.terminal_decision(off, controlled=on)[0].any()

    x["wheel_rear_rel_edge_m"][[0, 1, 2, 3]] = 0.055
    x["wheel_top_N"][1, 0] = 0.0  # No flash repair in the raw training clock.
    x["chassis_up_N"][2] = 22.0  # Exceeds 30% body weight.
    x["angles_rad"][3, 0] = -0.87
    p.observe(x, approach=off, stair=on)
    done, stood = p.finish(off, controlled=on)
    assert done.tolist() == [True, False, True, True, False]
    assert stood.tolist() == [True, False, False, False, False]
    assert receive.dwell.tolist() == [50, 0, 50, 50, 50]
    assert receive.landing.confirmed_at[0] == 50

    course = Course(MOTION_RECEIVE_SETTLE_COURSE)
    course.record(p.drain_counts(), histograms=receive.drain_histograms())
    saved = course.state_dict()
    restored = Course(MOTION_RECEIVE_SETTLE_COURSE)
    restored.restore(saved)
    assert saved == restored.state_dict()
    review = restored.review(REVIEW_EVERY)
    summary = review["motion_receive_summary"]
    assert summary["raw_load_milestones"] == [3, 3, 3]
    assert review["rows"][0]["v2_chassis_guard_count"] == 1
    assert summary["impact_buckets_mps"]["1.2-1.6"]["protected"] == 2
    assert summary["observations"]["v2_ready_rear_m"]["median"] == pytest.approx(0.055, abs=0.0015)
    for name, *_ in landing_settle.HISTOGRAMS:
        assert summary["observations"][name]["count"] > 0
        assert summary["observations"][name]["median"] is not None
    saved["receive_histograms"][0][-1][1] += 1
    with pytest.raises(ValueError, match="histogram counts"):
        restored.restore(saved)


def test_settle_rewards_only_new_load_milestones_and_costs_real_separation_and_new_front():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_SETTLE_REWARD, 3)
    landing = p.continuous.motion_receive.landing
    for _ in range(25):
        p.observe(x, approach=off, stair=on)
    assert landing.peak_dwell.tolist() == [25] * 3
    paid = landing.milestone_bonus.clone()

    x["wheel_top_N"].zero_()
    x["wheel_bottom_rel_tread_m"][1:] = 0.012
    x["whole_front_rel_edge_m"][:] = torch.tensor([0.48, 0.79, 1.20])
    x["angles_rad"][1, 0] = -0.025
    x["angles_rad"][2, 0] = +0.025
    p.observe(x, approach=off, stair=on)
    assert landing.air_cost[0] == 0 and (landing.air_cost[1:] > 0).all()
    assert landing.air_peak.tolist() == [0, 1, 1]
    assert landing.tip_cost[1] > 0 and landing.tip_cost[2] == 0
    assert landing.front_cost[0] == 0 < landing.front_cost[1] < landing.front_cost[2]
    beyond = landing.front_cost[2].item()
    x["whole_front_rel_edge_m"][2] = 1.25
    p.observe(x, approach=off, stair=on)
    assert landing.front_cost[2] > beyond  # No flat tail past the old 1.18 m cap.
    front_cost = landing.front_cost.clone()

    x["whole_front_rel_edge_m"].fill_(0.48)
    x["wheel_bottom_rel_tread_m"].zero_()
    x["wheel_top_N"].fill_(30.0)
    for _ in range(25):
        p.observe(x, approach=off, stair=on)
    torch.testing.assert_close(landing.milestone_bonus, paid, rtol=0, atol=0)
    torch.testing.assert_close(landing.front_cost, front_cost, rtol=0, atol=0)
    for _ in range(25):
        p.observe(x, approach=off, stair=on)
    assert (landing.milestone_bonus > paid).all()
    assert landing.peak_dwell.tolist() == [50] * 3
    assert not p.terminal_decision(off, controlled=on)[0].any()  # Needs 5 cm at confirmation.


@pytest.mark.parametrize("length", handoff_hold.WAIT_MS)
def test_hold_uses_latched_50ms_and_expires_even_if_unloaded(length):
    p, x, on, off = _receive_landing(MOTION_RECEIVE_HOLD_REWARD, 3)
    receive = p.continuous.motion_receive
    window = receive.handoff_hold
    window.select_duration(torch.arange(3), torch.full((3,), 0.0 if length == 350 else 0.999))
    x["wheel_rear_rel_edge_m"].fill_(0.06)
    for _ in range(50):
        p.observe(x, approach=off, stair=on)
    assert window.first.tolist() == [50] * 3
    assert window.length.tolist() == [length] * 3
    assert not p.terminal_decision(off, controlled=on)[0].any()
    paid = receive.landing.milestone_bonus.clone()

    # A one-sample flash clears raw support. Actual geometry separates in
    # another row. Neither event restarts the post-latch wall clock.
    x["wheel_top_N"][:2] = 0.0
    x["wheel_bottom_rel_tread_m"][1] = 0.013
    x["whole_front_rel_edge_m"][1] = 0.80
    p.observe(x, approach=off, stair=on)
    assert receive.dwell.tolist() == [0, 0, 51]
    assert window.air_peak.tolist() == [0, 1, 0]
    assert window.first.tolist() == [50] * 3
    assert receive.landing.front_cost[1] > 0
    x["wheel_top_N"].fill_(30.0)
    x["wheel_bottom_rel_tread_m"].zero_()
    x["whole_front_rel_edge_m"][1] = 0.56
    # Short linkage/large virtual swing only affects scoring, never ST02.
    x["receive_wheel_to_root_m"][0] = 0.18
    x["receive_swing_rad"][0, 1] = 0.90
    for i in range(1, length - 1):
        if i % 10 == 0:
            window.policy_step(on)
        p.observe(x, approach=off, stair=on)
    assert not p.terminal_decision(off, controlled=on)[0].any()
    x["wheel_top_N"][1, 0] = 0
    x["wheel_rear_rel_edge_m"][2] = 0.045
    p.observe(x, approach=off, stair=on)
    done, stood = p.finish(off, controlled=on)
    assert done.all() and stood.tolist() == [True, False, False]
    assert window.samples.tolist() == [length] * 3
    assert window.raised.tolist() == [1, length, length]
    assert window.support.tolist() == [length - 1, length - 2, length]
    assert window.front_high[1].item() == pytest.approx(0.80)
    assert window.policy_steps.tolist() == [length // 10 - 1] * 3
    torch.testing.assert_close(receive.landing.milestone_bonus, paid, rtol=0, atol=0)

    course = Course(MOTION_RECEIVE_HOLD_COURSE)
    course.record(p.drain_counts(), histograms=receive.drain_histograms())
    saved = course.state_dict()
    restored = Course(MOTION_RECEIVE_HOLD_COURSE)
    restored.restore(saved)
    assert restored.state_dict() == saved
    metrics = restored.review(REVIEW_EVERY)["motion_receive_summary"]
    assert metrics["handoff_hold"]["hold_failed"] == 2
    assert metrics["observations"]["hold_duration_ms"]["median"] == length
    assert metrics["observations"]["impact_to_first_eligible50_s"]["count"] == 3
    saved["receive_histograms"][0][-1][1] += 1
    with pytest.raises(ValueError, match="histogram counts"):
        restored.restore(saved)
    p.reset(torch.tensor([1]), 0)
    assert window.first.tolist() == [50, -1, 50]
    assert window.samples.tolist() == [length, 0, length]
    assert window.expired.tolist() == [True, False, True]


def test_hold_protection_wins_while_waiting_and_at_deadline():
    p, x, on, off = _receive_landing(MOTION_RECEIVE_HOLD_REWARD, 2)
    window = p.continuous.motion_receive.handoff_hold
    window.select_duration(torch.arange(2), torch.zeros(2))
    x["wheel_rear_rel_edge_m"].fill_(0.06)
    for _ in range(65):
        p.observe(x, approach=off, stair=on)
    x["angles_rad"][0, 0] = -0.86
    p.observe(x, approach=off, stair=on)
    done, stood = p.finish(off, controlled=on)
    assert done.tolist() == [True, False] and not stood.any()
    assert not window.expired.any()
    p.reset(torch.tensor([0]), 0)
    on[0] = False
    for _ in range(334):
        p.observe(x, approach=off, stair=on)
    assert window.expired.tolist() == [False, True]
    done, stood = p.finish(on, controlled=on)
    assert done.tolist() == [False, True] and not stood.any()


def test_hold_isaac_receive_pose_matches_frozen_b2_fk_and_bridge_readback():
    from native_stand.simulation.isaac.stair_receive_pose import receive_pose

    # Two asymmetric rows from the read-only B2 10931a07 host, one on
    # either side of the receiving-pose gate. Angle signs and side order matter.
    q = torch.tensor(
        [
            [-0.61282879, 0.04453157, 0.44104058, 0.46039140],
            [0.02263762, -0.22406679, 0.70869678, 0.44718683],
        ]
    )
    orientation = torch.tensor(
        [
            [0.80471718, -0.04545977, 0.04978544, 0.58981782],
            [0.83915991, -0.09877899, 0.08195935, 0.52852249],
        ]
    )
    height, swing = receive_pose(q, orientation)
    torch.testing.assert_close(
        height,
        torch.tensor([[0.33256623, 0.35416937], [0.29840636, 0.34167823]]),
        atol=2e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        swing,
        torch.tensor([[-0.75753204, -0.63549642], [-1.03469275, -0.33339892]]),
        atol=2e-6,
        rtol=0,
    )
    assert (
        (height.mean(-1) >= 0.20) & (swing.abs().amax(-1) <= handoff_hold.MAX_SWING_RAD)
    ).tolist() == [True, False]


@pytest.mark.parametrize("version", [MOTION_RECEIVE_SETTLE_COURSE, MOTION_RECEIVE_HOLD_COURSE])
def test_settle_resume_keeps_engineering_smoke_outside_forty_critic_updates(version):
    course = Course(version)
    count = {
        f"speed_{key}_{field}": 10
        for _, _, key in motion_receive.SPEED_BUCKETS
        for field in ("impact", "crossed", "landing_trained")
    }
    count |= {f"speed_{key}_protected": 0 for _, _, key in motion_receive.SPEED_BUCKETS}

    def observe(c, number):
        return c.review_startup(
            number,
            {
                "value_loss": 1.0 / number,
                "critic_optimizer_steps": 16,
                "actor_optimizer_steps": 16 if number > 43 else 0,
            },
            count,
        )

    for i in range(1, 4):
        assert observe(course, i) is None
    resumed = Course(version)
    resumed.restore(course.state_dict())
    for i in range(4, 51):
        review = observe(resumed, i)
        if i in (40, 43, 50):
            assert review["passed"]
        else:
            assert review is None
    assert review["gate"] == "actor_landing"
    assert review["buckets_mps"]["1.2-1.6"]["impacts"] == 70


@pytest.mark.parametrize("recipe", [QUICK_TUCK_RECIPE, SETTLE_RECIPE, HOLD_RECIPE])
def test_early_stair_reuses_exact_actor_and_only_approved_updates(tmp_path, recipe):
    from native_stand.simulation.isaac.stair_backend import (
        ATOMIC_BUDGET_KEY,
        SETTLE_ZERO_UPDATE_REPAIR,
        atomic_dependencies,
        validate_submission_target,
    )

    def ref(p):
        return {"path": str(p), "sha256": file_sha256(p)}

    new_grant = recipe != QUICK_TUCK_RECIPE
    old_job = load_job_config(QUICK_TUCK_RECIPE if new_grant else EARLY_RECEIVE_RECIPE)
    next_job = load_job_config(recipe)
    assert next_job.ppo.learning_rate == pytest.approx(1.0e-5 if recipe == HOLD_RECIPE else 1.2e-5)
    assert next_job.ppo.exploration_leg_rad == pytest.approx(
        0.015 if recipe == HOLD_RECIPE else 0.018
    )
    assert next_job.ppo.exploration_wheel_rad_s == pytest.approx(2.0)
    assert next_job.ppo.critic_warmup_updates == (43 if new_grant else 40)

    used, limit, allowed = (2659, 2659, 200) if new_grant else (4601, 7263, 2662)
    status = "COMPLETED" if new_grant else "STOPPED_BOUNDED"
    old_dir = tmp_path / old_job.name
    save = old_dir / f"checkpoints/model_update_{used}.pt"
    save.parent.mkdir(parents=True)
    save_full(
        save,
        {
            **dict.fromkeys(("actor", "critic", "optimizer", "std", "rng"), {}),
            "counters": {"updates": used},
            "run_identity": str(old_dir),
            "logical_run_id": "v10-logical",
            "source_identity": {"contract": "v10-src"},
        },
    )
    saved_meta = {
        "checkpoint": str(save),
        "update": used,
        "bytes": save.stat().st_size,
        "sha256": file_sha256(save),
        "stage": "formal",
    }
    run_id = next_job.name
    authorization = (
        dict(status="APPROVED", retired_remaining_updates=0, formal_updates=200, wall_clock_s=None)
        if new_grant
        else {"remaining_updates": allowed}
    )
    table = {
        "run": ref(
            write_json(
                old_dir / "run.json",
                {
                    "run_id": old_dir.name,
                    "logical_run_id": "v10-logical",
                    "limits": {"formal_updates": limit},
                    "config": old_job.as_run_record(),
                    "source": {"contract": "v10-src"},
                },
            )
        ),
        "state": ref(
            write_json(
                old_dir / "state.json",
                {
                    "run_id": old_dir.name,
                    "stage": "formal",
                    "status": status,
                    "failure": None,
                    "updates_used": used,
                    "attempt_id": "a2",
                    "latest_model": saved_meta,
                },
            )
        ),
        "budget": ref(
            write_json(
                old_dir / "budget.json",
                {
                    "authorized": True,
                    "used": {"formal": used, "smoke": 0},
                    "limits": {"formal": limit, "smoke": 0},
                    "attempts": {
                        "a1": {"status": "STOPPED_BOUNDED", "updates": 3, "exit_code": 0},
                        "a2": {"status": status, "updates": used - 3, "exit_code": 0},
                    },
                },
            )
        ),
        "allocation": ref(
            write_json(
                tmp_path / "allocation.json",
                {
                    "version": MOTION_RECEIVE_HOLD_GRANT
                    if recipe == HOLD_RECIPE
                    else MOTION_RECEIVE_SETTLE_GRANT
                    if new_grant
                    else MOTION_RECEIVE_QUICK_TUCK_TRANSFER,
                    "predecessor_run": str(old_dir),
                    "predecessor_charged_updates": used,
                    **authorization,
                    "new_run": str(tmp_path / run_id),
                    "source_checkpoint_sha256": saved_meta["sha256"],
                },
            )
        ),
    }
    job = replace(
        next_job,
        name=run_id,
        initialization=InitializationConfig("actor_only", save, saved_meta["sha256"]),
        limits=replace(next_job.limits, formal_updates=allowed),
        assets={**next_job.assets, "preparation_only": False, ATOMIC_BUDGET_KEY: table},
    )
    validate_submission_target(job, tmp_path, run_id)
    assert atomic_dependencies(job)["atomic_stair_seed"] == ref(save)
    if recipe == HOLD_RECIPE:
        predecessor = read_json(old_dir / "run.json")
        bad = write_json(
            old_dir / "run.json",
            {**predecessor, "config": load_job_config(SETTLE_RECIPE).as_run_record()},
        )
        with pytest.raises(ValueError, match="settled predecessor"):
            atomic_dependencies(
                replace(job, assets={**job.assets, ATOMIC_BUDGET_KEY: {**table, "run": ref(bad)}})
            )
        write_json(old_dir / "run.json", predecessor)
    for bad_limit in (allowed - 1, allowed + 1):
        with pytest.raises(ValueError, match="remaining budget"):
            atomic_dependencies(replace(job, limits=replace(job.limits, formal_updates=bad_limit)))
    with pytest.raises(ValueError, match="exact --run-id"):
        validate_submission_target(job, tmp_path, "different_run")
    with pytest.raises(ValueError, match="complete save"):
        atomic_dependencies(
            replace(job, initialization=replace(job.initialization, sha256="0" * 64))
        )

    if recipe != SETTLE_RECIPE:
        return
    # A repaired release may use the original grant only before any charge
    # and with the same effective learner and execution contracts.
    failed = tmp_path / run_id
    failed.mkdir()
    failure = "v12 plant attach failed"
    state = dict(
        run_id=run_id,
        status="FAILED",
        stage="formal",
        attempt_id="a",
        updates_used=0,
        samples_used=0,
        failure=failure,
        latest_model=None,
    )
    book = dict(
        authorized=True,
        limits={"smoke": 0, "formal": allowed},
        used={"smoke": 0, "formal": 0},
        attempts={"a": dict(stage="formal", status="FAILED", updates=0, reason=failure)},
    )
    replacement = tmp_path / f"{run_id}_r1"
    repair = dict(
        version=SETTLE_ZERO_UPDATE_REPAIR,
        new_run=str(replacement),
        original_allocation=table["allocation"],
        formal_updates=allowed,
        budget_refreshed=False,
        failed_run={
            k: ref(write_json(failed / f"{k}.json", record))
            for k, record in {
                "run": dict(run_id=run_id, config=job.as_run_record()),
                "state": state,
                "budget": book,
            }.items()
        },
    )

    def repaired_job():
        return replace(
            job,
            name=replacement.name,
            assets={
                **job.assets,
                ATOMIC_BUDGET_KEY: {
                    **table,
                    "allocation": ref(write_json(tmp_path / "repair.json", repair)),
                },
            },
        )

    retry = repaired_job()
    validate_submission_target(retry, tmp_path, replacement.name)
    refs = atomic_dependencies(retry)
    assert refs["atomic_stair_original_allocation"] == table["allocation"]
    assert refs["atomic_stair_seed"] == ref(save)
    with pytest.raises(ValueError, match="unchanged job"):
        atomic_dependencies(replace(retry, ppo=replace(retry.ppo, learning_rate=1e-6)))
    book["used"]["formal"] = 1
    repair["failed_run"]["budget"] = ref(write_json(failed / "budget.json", book))
    with pytest.raises(ValueError, match="zero-update failure"):
        atomic_dependencies(repaired_job())
