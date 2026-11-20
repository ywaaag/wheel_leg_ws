"""CPU consumers for standalone V4 Stair handoff, PPO and complete resume."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from native_stand.artifacts.checkpoint import load_source, save_full
from native_stand.artifacts.io import file_sha256, json_digest, write_json
from native_stand.artifacts.model_refs import ModelIndex
from native_stand.experiments.config import InitializationConfig, job_from_record, load_job_config
from native_stand.experiments.worker import _execute_stage
from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
from native_stand.recovery.domain import Mode
from native_stand.simulation import dispatch
from native_stand.simulation.isaac.stair_backend import validate_job
from native_stand.simulation.isaac.stair_skill import StairSkill, StairStepFault
from native_stand.simulation.isaac.stair_training import StairAdapter, TrainingEnvironment
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.spec import WIDE_OUTPUT_VERSION
from native_stand.tasks.registry import build_task_from_registry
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
    CRITIC_DIM,
    NEW_COURSE,
    NEW_REWARD,
    PHYSICS_DT,
    RECENTER_COURSE,
    RECENTER_REWARD,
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
        wheel_motor_fraction=torch.zeros(n, 2),
        wheel_fore_offset_m=torch.full((n, 2), -0.31),
        other_up_N=empty + 120,
    )


@pytest.mark.parametrize("recipe", [RECIPE, TREAD_RECIPE, RECENTER_RECIPE, NEW_RECIPE])
def test_registry_plan_rejects_wrong_contract_or_backend_and_disallows_eval(recipe):
    job = load_job_config(recipe)
    validate_job(job)
    expected = 49 if recipe == NEW_RECIPE else ACTOR_DIM
    assert build_task_from_registry(job).actor_dim == expected
    # A real worker reads the serialized run record, not the CLI config object.
    worker_job = job_from_record(json.loads(json.dumps(job.as_run_record())))
    assert build_task_from_registry(worker_job).actor_dim == expected
    assert dispatch.execution_service(job)["module"].endswith("stair_backend")
    wrong = replace(job, action=replace(job.action, version=WIDE_OUTPUT_VERSION))
    assert dispatch.execution_service(wrong)["service"] == "unsupported"
    assert dispatch.execution_service(replace(job, backend="mujoco"))["service"] == "unsupported"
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
        self.recovery_snapshot = torch.zeros(n, 31)
        self.motion_road_exit = torch.zeros(n, dtype=torch.bool)
        self.last_request = torch.zeros(n, 6)
        self.target_fifo = torch.arange(32.0).clone()
        self.student_obs = {ACTOR_KEY: torch.zeros(n, 31)}
        self.skill.initialize(self, {})
        self.skill.attach(self)
        self.sample = physical(n)
        self.skill._measure = lambda: self.sample
        self.skill.contact_pairs = NS(
            read=lambda: (
                self.sample["wheel_top_N"],
                self.sample["wheel_riser_N"],
                torch.zeros(n, 2),
            )
        )
        self.turn = 0

    def select_initial_family(self, *_):
        pass

    def reset(self):
        self.turn = 0
        self.identified_dr.episodes.add_(1)
        self.skill.reset(self, self.ids)
        return self.observe(), {}

    def observe(self):
        actor = self.student_obs[ACTOR_KEY]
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


def test_broken_contact_pairs_raise_instead_of_triggering_or_counting_task_failure():
    env = make_fixture()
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
