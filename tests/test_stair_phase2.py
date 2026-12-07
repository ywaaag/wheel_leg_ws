"""CPU-only consumers for the independently versioned Stair 2A preparation."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from tensordict import TensorDict

from native_stand.artifacts.checkpoint import load_source, save_full
from native_stand.artifacts.io import file_sha256, json_digest
from native_stand.artifacts.metrics import MetricsWriter
from native_stand.experiments.config import job_from_record, load_job_config
from native_stand.learning import inference
from native_stand.learning.policies.factory import build_policy
from native_stand.learning.ppo import assembly
from native_stand.simulation.dispatch import execution_service
from native_stand.simulation.isaac.stair_backend import validate_job
from native_stand.simulation.isaac.stair_phase2 import StairPhase2Skill, without_unseen_step
from native_stand.simulation.isaac.stair_phase2_admission import (
    balance_references,
    support_grant_references,
)
from native_stand.simulation.isaac.stair_training import StairAdapter, TrainingEnvironment
from native_stand.tasks.stair import phase2 as p
from native_stand.tasks.stair.course import (
    PHASE2_FIELDS,
    Course,
    phase2_smoke_review,
    phase2_summary,
)
from native_stand.tasks.stair.phase2_events import Phase2Progress, Sample
from native_stand.tasks.stair.phase2_observations import (
    ACTOR_FIELDS,
    CRITIC_FIELDS,
    ContactedLip,
    SnapshotHistory,
    encode_snapshot,
    visible_prefix,
)

FROZEN_TEST_SCOPE = "PORTABLE"
PREPARED = Path("configs/jobs/stair_phase2a_teacher_prepared.json")


def make_values(n):
    return {
        field: torch.ones(n, width) for field, width, _, _ in (*ACTOR_FIELDS[7:], *CRITIC_FIELDS)
    }


def encoded(values, tick, hit, valid):
    return encode_snapshot(
        values,
        observed_tick=tick,
        hit_tick=hit,
        clear_tick=hit + 3,
        hold_tick=hit + 60,
        geometry_valid=valid,
    )


def _records(diff, tick, hit):
    values = make_values(len(hit))
    valid, lip = ContactedLip(diff).resolve(tick, hit, torch.ones_like(hit, dtype=torch.bool))
    values["contacted_rise"] = lip[:, 1:2] - lip[:, 2:3]
    values["contacted_lip_valid"] = valid.float()
    return encoded(values, tick, hit, valid)


def test_preimpact_replacing_entire_future_obstacle_cannot_change_either_observation():
    orig = torch.tensor([[0.40, 0.20, 0.0], [0.55, 0.25, 0.0], [0.60, 0.12, 0.0]])
    alt = torch.tensor([[0.44, 0.32, 0.0], [0.53, 0.14, 0.0], [0.31, 0.22, 0.0]])
    hit = torch.tensor([-1, 20, 20])
    ticks = torch.tensor([50, 19, 20])
    a, b = _records(orig, ticks, hit), _records(alt, ticks, hit)
    assert torch.equal(a[:2], b[:2])
    # At equality the event has already been solved, and the new obstacle
    # produces exactly the expected counterfactual geometry in Actor/Critic.
    assert a[2, 46 - 25] == orig[2, 1] / 0.25
    assert b[2, 46 - 25] == alt[2, 1] / 0.25


def test_preimpact_nan_poisoned_geometry_and_separate_chassis_force():
    values = make_values(2)
    for key, _, _, gate in (*ACTOR_FIELDS[7:], *CRITIC_FIELDS):
        if gate in ("hit", "geometry", "clear", "hold"):
            values[key][0] = float("nan")
    rec = encoded(
        values, torch.tensor([11, 12]), torch.tensor([12, 12]), torch.ones(2, dtype=torch.bool)
    )
    assert torch.isfinite(rec).all()
    assert rec[0, 28 - 25 : 32 - 25].view(torch.int32).tolist() == [0] * 4
    assert rec[0, 41 - 25 : 47 - 25].view(torch.int32).tolist() == [0] * 6
    lp = ContactedLip(torch.tensor([[float("nan"), float("nan"), 0.0], [0.3, 0.2, 0.0]]))
    yes, batch = lp.resolve(11, torch.tensor([12, 11]), torch.ones(2, dtype=torch.bool))
    assert yes.tolist() == [False, True] and torch.isfinite(batch).all()
    ground = torch.arange(12, dtype=torch.float32).view(2, 2, 3)
    a = without_unseen_step(ground + 7, ground, yes)
    b = without_unseen_step(ground + 71, ground, yes)
    assert torch.equal(a[0], b[0]) and (a[1] != b[1]).all()


def new_state(n):
    return Phase2Progress(n, "cpu", PHASE2_FIELDS)


def test_real_riser_499_500n_and_observation_source_tick_boundary():
    s = new_state(3)
    allowed = torch.ones(3, dtype=torch.bool)
    hit0 = s.observe_contact(
        10,
        torch.tensor([[4.99, 0], [0, 4.99], [200, 0]]),
        torch.full((3,), 1.5),
        approach=allowed,
        invalid=~allowed,
    )
    assert hit0.tolist() == [False, False, True]
    hit1 = s.observe_contact(
        11,
        torch.tensor([[0, 5], [4.99, 0], [0, 0]]),
        torch.full((3,), 1.6),
        approach=allowed,
        invalid=torch.tensor([0, 1, 0]).bool(),
    )
    assert hit1.tolist() == [True, False, False] and s.hit_tick.tolist() == [11, -1, 10]
    lip = ContactedLip(torch.tensor([[0.6, 0.20, 0.0]] * 3))
    values = make_values(3)
    for when, wants in (
        (10, [False, False, True]),
        (11, [True, False, True]),
        (12, [True, False, True]),
    ):
        geo, _ = lip.resolve(when, s.hit_tick, ~s.contact_fault)
        out = encoded(values, when, s.hit_tick, geo)
        assert out[:, 41 - 25].bool().tolist() == wants


def test_interleaved_reset_discards_old_fifo_geometry_and_counters_for_one_row_only():
    state = new_state(3)
    h = SnapshotHistory(torch.ones(3, 6), capacity=41)
    state.hit_tick.copy_(torch.tensor([8, 5, 10]))
    state.hold_tick.copy_(torch.tensor([600, 700, 800]))
    state.dwell[:] = 53
    state.impact[:] = True
    h.write(17, torch.full((3, 59), 17.0), torch.full((3, 6), 17.0))
    state.reset(torch.tensor([1]), 2)
    h.reset(torch.tensor([1]))
    h.write(18, torch.full((3, 59), 18.0), torch.full((3, 6), 18.0))
    inputs = h.read(torch.tensor([17, 17, 18]))
    assert inputs[:, 0].tolist() == [17, 0, 18]
    assert state.hit_tick.tolist() == [8, -1, 10]
    assert state.hold_tick.tolist() == [600, -1, 800]
    assert state.dwell.tolist() == [53, 0, 53]
    assert state.course_level.tolist() == [0, 2, 0]
    # A reused ring slot with a different absolute tick is not a valid packet.
    h.write(58, torch.full((3, 59), 58.0), torch.full((3, 6), 58.0))
    assert h.read(torch.tensor([17, 17, 17])).abs().sum() == 0


def test_six_channel_mirror_and_previous_read_from_adopted_not_shadow_target():
    sample = torch.tensor([[1.5, 0.9, 92, -0.7, 0.8, -111.0]])
    mirrored = sample[:, [3, 4, 5, 0, 1, 2]] * sample.new_tensor([-1, 1, 1, -1, 1, 1])
    projected = p.project_targets(sample)
    torch.testing.assert_close(
        p.project_targets(mirrored),
        projected[:, [3, 4, 5, 0, 1, 2]] * sample.new_tensor([-1, 1, 1, -1, 1, 1]),
    )
    torch.testing.assert_close(p.project_targets(projected), projected)
    sensor = torch.linspace(-1, 1, 31)[None]
    adopted = torch.tensor([[0.30, 0.45, 25.0, -0.21, 0.43, -20.0]])
    ref = torch.tensor([[0.10, 0.0, 0.0, -0.10, 0.0, 0.0]])
    command = torch.tensor([[2.0, -0.12, 0.40]])
    prefix = visible_prefix(sensor, adopted, ref, command)
    torch.testing.assert_close(
        prefix[0, 16:22],
        torch.tensor([0.20 / 1.5, 0.45 / 1.5, -0.11 / 1.5, 0.43 / 1.5, 0.25, -0.20]),
    )
    torch.testing.assert_close(prefix[0, 22:], torch.tensor([0.5, -0.03, 0.8]))
    assert torch.equal(prefix[:, :16], sensor[:, :16])
    assert torch.equal(adopted, torch.tensor([[0.30, 0.45, 25.0, -0.21, 0.43, -20.0]]))
    actor = StairPhase2Skill(None, None, None, action_version=p.ACTION)
    actor.snapshots = SnapshotHistory(adopted)
    actor.snapshots.write(15, torch.full((1, 59), 15.0), sensor[:, 10:16] * 20.0)
    actor.snapshots.write(25, torch.full((1, 59), 25.0), sensor[:, 10:16] * 20.0)
    cpu = NS(
        identified_packets=NS(age=torch.tensor([0.0]), leg_age=torch.tensor([10.0])),
        identified_dr=NS(dq=NS()),
        motion_timing=NS(base=NS(tick=25, adopted=adopted, requested=projected)),
        reference=ref,
        motion_observation_command=command,
    )
    value = actor.value_input(cpu, sensor)
    env = TrainingEnvironment.__new__(TrainingEnvironment)
    env.core = NS(actor_valid_pre=lambda: torch.tensor([True]))
    env.skill = actor
    actor.progress = new_state(1)
    actor.progress.hit_tick[0] = 10
    env.num_envs = 1
    env.phase2a, env.paired = True, False
    packed = env._pack({assembly.ACTOR_KEY: sensor, assembly.CRITIC_KEY: value})
    assert packed[assembly.ACTOR_KEY].shape == (1, 47)
    assert packed[assembly.CRITIC_KEY].shape == (1, 84)
    torch.testing.assert_close(packed[assembly.ACTOR_KEY][0, :25], prefix[0])
    assert packed[assembly.CRITIC_KEY][0, 46] == 15.0


def stance(n, **overrides):
    def zero():
        return torch.zeros(n)

    v = lambda x: torch.full((n,), float(x))  # noqa: E731
    w = lambda x: torch.full((n, 2), float(x))  # noqa: E731
    return Sample(
        **{
            "geometry_valid": torch.ones(n, dtype=torch.bool),
            "wheel_bottom": w(0),
            "wheel_rear": w(0.07),
            "wheel_center": w(0.13),
            "wheel_load": w(57),
            "weight": v(188),
            "up_total": v(114),
            "chassis_up": zero(),
            "front": v(0.47),
            "wheel_fore": w(0.0),
            "swing": w(0.0),
            "target_length": w(0.16),
            "extension_power": w(0),
            "length": w(0.16),
            "root_height": v(0.22),
            "com_height": v(0.39),
            "com_vz": zero(),
            "pitch": zero(),
            "roll": zero(),
            "pitch_rate": zero(),
            "omega": zero(),
            "heading": zero(),
            "vx": zero(),
            "vy": zero(),
            "net_gap": w(0),
            **overrides,
        }
    )


def advance(state, tick, sample, *, initialize=False, safety=None):
    n = len(state.impact)
    t = torch.ones(n, dtype=torch.bool)
    if initialize:
        state.last_speed[:] = 1.5
        state.select_duration(torch.arange(n), torch.linspace(0, 1, n))
    touch = state.observe_contact(
        tick, torch.full((n, 2), 5.0), sample.vx, approach=~state.impact, invalid=~t
    )
    if initialize:
        state.first_adoption_ms[:] = 18
    # CPU fixtures move the first control use by 18ms, same boundary as V4.
    stair = t & (tick >= 18)
    state.begin_policy_step()
    state.observe(sample, touch=touch, stair=stair)
    done, ok = state.finish(~t if safety is None else safety, controlled=stair)
    return done, ok


def test_first50_is_not_terminal_boundary_350_450_and_guard_priority():
    s = new_state(3)
    adopted = torch.zeros(3, 2)
    approach = stance(
        3,
        wheel_rear=adopted - 0.05,
        wheel_bottom=adopted - 0.20,
        wheel_load=adopted,
        wheel_center=adopted - 0.06,
        length=adopted + 0.34,
        target_length=adopted + 0.33,
    )
    for t in range(0, 19):
        d, o = advance(s, t, approach if t < 18 else stance(3), initialize=t == 0)
        assert not d.any() and not o.any()
    for t in range(19, 518):
        a = stance(3)
        if t == 123:
            a.wheel_load[0] = 0
        if t == 467:
            a.pitch[0] = -0.86
        if t == 517:
            a.wheel_load[2] = 0
        d, o = advance(s, t, a)
        if t in (67, 68, 123, 466):
            assert s.hold_tick.tolist() == [67, 67, 67]
            assert not d.any()
        if t == 467 - 50:  # exactly 350 ms from t_hold0
            assert d.tolist() == [True, False, False] and o.tolist() == [True, False, False]
        if t == 467:
            # Row 1 succeeds at 400 ms; row 0 was already settled, remains idempotent.
            assert d.tolist() == [False, True, False] and o.tolist() == [False, True, False]
        if t == 517:
            assert d.tolist() == [False, False, True] and not o.any()
    row = dict(zip(PHASE2_FIELDS, s.drain_counts()[0], strict=True))
    assert row["stood"] == 2 and row["ended"] == 3


@pytest.mark.parametrize("domain_guard", [True, False])
def test_protection_wins_on_same_tick_as_good_hold_deadline(domain_guard):
    s = new_state(1)
    for t in range(418):
        a = stance(1)
        if domain_guard and t == 417:
            a.chassis_up[0] = 70.0
        external = torch.tensor([not domain_guard and t == 417])
        d, o = advance(s, t, a, initialize=t == 0, safety=external)
        assert bool(d) == (t == 417)
        assert not o.any()
    terms = s.drain_components()
    assert terms["terminal_guard"] == -4 and terms["terminal_success"] == 0


def reward_order_fixture(*, reward_version=p.REWARD):
    """Compare the *same reward and terminal consumer*, with SI histories and finite deadlines."""
    cases = (
        "wall_stall",
        "only_tuck",
        "straight_clear_unloaded",
        "straight_clear_guarded",
        "straight_clear_then_hold",
        "bounce_duplicate",
        "straight_clear_load10",
        "straight_clear_load50",
    )
    n = len(cases)
    state = Phase2Progress(n, "cpu", PHASE2_FIELDS, reward_version=reward_version)
    discount_sum = torch.zeros(n)
    duration = torch.zeros(n, dtype=torch.long)
    for t in range(1001):
        a = stance(n)
        for i in range(n):
            clear = i >= 2 and t >= 245
            rise = min(1, max(0, (t - 18) / (245 - 18))) if i >= 2 else 0
            a.wheel_bottom[i] = -0.20 * (1 - rise)
            a.wheel_center[i] = -0.06 + 0.199 * rise
            a.wheel_rear[i] = a.wheel_center[i] - 0.069
            a.wheel_fore[i] = -0.085 * min(1, (t / 110)) * (1 - 0.85 * rise)
            a.front[i] = 0.26 + 0.21 * rise
            a.root_height[i] = 0.20 + 0.02 * rise
            a.vx[i] = 0.15 * rise if t < 300 else 0
            a.target_length[i] = 0.34 - 0.175 * (min(1, max(0, (t - 18) / 160)) if i > 0 else 0.0)
            a.length[i] = a.target_length[i] + 0.003
            a.pitch_rate[i] = -1.2 * rise
            if not clear or i == 2 or (i == 3 and not 292 <= t < 299):
                a.wheel_load[i] = 0
            if i == 3 and t == 299:
                a.pitch[i] = -0.86
                a.pitch_rate[i] = -3.2
            if i == 5 and t in (305, 334, 363):
                a.wheel_load[i] = 0
                a.net_gap[i] = 0.006
            if (i == 6 and t >= 255) or (i == 7 and t >= 295):
                a.wheel_load[i] = 0
                a.wheel_rear[i] = 0.045
        a.up_total.copy_(a.wheel_load.sum(-1))
        d, _ = advance(state, t, a, initialize=t == 0)
        duration[d] = t
        discount_sum += state.reward * (0.995 ** max(0, (t - 18) // 10))
        if state.finalized.all():
            break
    components = state.components.tolist()
    return {
        label: dict(
            total=float(state.episode_return[i]),
            discounted=float(discount_sum[i]),
            duration_ms=int(duration[i]),
            load_highwater_ms=int(state.load_peak[i]),
            stood=bool(state.stood[i]),
            crossed=bool(state.crossed[i]),
            guard=bool(state.guard[i]),
            terms=dict(zip(state.term_names, components[i], strict=True)),
        )
        for i, label in enumerate(cases)
    }


@pytest.mark.parametrize("reward_version", [p.REWARD, p.PLACEMENT_REWARD])
def test_reward_scale_wins_against_wall_stall_and_never_repeats_load_highwater_awards(
    reward_version,
):
    data = reward_order_fixture(reward_version=reward_version)
    worst_stall = max(data[x]["total"] for x in ("wall_stall", "only_tuck"))
    assert data["only_tuck"]["crossed"] is False
    for key in ("straight_clear_unloaded", "straight_clear_guarded"):
        assert data[key]["crossed"] and not data[key]["stood"]
        assert data[key]["total"] >= worst_stall + p.REWARD_MARGIN
        assert data[key]["discounted"] > max(
            data[x]["discounted"] for x in ("wall_stall", "only_tuck")
        )
    assert data["straight_clear_guarded"]["guard"]
    assert data["straight_clear_then_hold"]["stood"] and data["bounce_duplicate"]["stood"]
    assert data["bounce_duplicate"]["terms"]["net_air"] < 0
    assert (
        0
        < data["bounce_duplicate"]["terms"]["load_milestones"]
        <= (data["straight_clear_then_hold"]["terms"]["load_milestones"])
    )


def test_support_priority_rewards_full_dwell_above_partial_or_unloaded_clear():
    data = reward_order_fixture(reward_version=p.SUPPORT_REWARD)
    clear = data["straight_clear_unloaded"]
    tiers = [
        max(
            (data[k] for k in ("wall_stall", "only_tuck", "straight_clear_guarded")),
            key=lambda row: row["total"],
        ),
        clear,
        data["straight_clear_load10"],
        data["straight_clear_load50"],
        data["straight_clear_then_hold"],
    ]
    assert clear["crossed"] and clear["total"] <= 0
    assert [row["load_highwater_ms"] for row in tiers[1:4]] == [0, 10, 50]
    assert tiers[-1]["stood"]
    assert tiers[3]["terms"]["load_milestones"] >= 6.0 * 0.80
    holder = tiers[-1]["terms"]
    assert holder["terminal_success"] > holder["load_milestones"]
    assert 0 < data["bounce_duplicate"]["terms"]["load_milestones"] <= holder["load_milestones"]
    for key in ("discounted", "total"):
        assert all(
            b[key] - a[key] >= p.REWARD_MARGIN for a, b in zip(tiers[:-1], tiers[1:], strict=True)
        )


def test_support_priority_does_not_charge_forward_motion_more_after_load50():
    state = Phase2Progress(2, "cpu", PHASE2_FIELDS, reward_version=p.SUPPORT_REWARD)
    wall = stance(2, wheel_bottom=torch.full((2, 2), -0.20), wheel_load=torch.zeros(2, 2))
    advance(state, 0, wall, initialize=True)
    sample = stance(2)
    sample.wheel_load[0] = 0
    for t in range(18, 68):
        advance(state, t, sample)
    assert state.load_peak.tolist() == [0, 50]
    assert state.hold_tick.tolist() == [-1, 67]
    names = state.term_names
    before = state.components.clone()
    sample.vx.fill_(0.6)
    sample.front.add_(0.1)
    advance(state, 68, sample)
    costs = (state.components - before)[
        :, [names.index(k) for k in ("forward_speed", "forward_accel", "front_peak")]
    ]
    assert (costs < 0).all()
    torch.testing.assert_close(costs[0], costs[1], rtol=0, atol=0)


@pytest.mark.parametrize("version", [p.PLACEMENT_REWARD, p.SUPPORT_REWARD])
def test_productive_lift_cannot_be_earned_just_by_tipping_or_while_touching_riser(version):
    state = Phase2Progress(2, "cpu", PHASE2_FIELDS, reward_version=version)
    approach = stance(
        2,
        length=torch.full((2, 2), 0.33),
        wheel_bottom=torch.full((2, 2), -0.20),
        wheel_rear=torch.full((2, 2), -0.12),
        wheel_load=torch.zeros(2, 2),
    )
    lifted = stance(
        2,
        length=torch.tensor([[0.23, 0.23], [0.33, 0.33]]),
        pitch=torch.tensor([-0.12, -0.70]),
        pitch_rate=torch.tensor([-1.0, -6.0]),
        wheel_bottom=torch.full((2, 2), -0.01),
        wheel_rear=torch.tensor([[-0.055, -0.055], [-0.12, -0.12]]),
        wheel_center=torch.zeros(2, 2),
        wheel_load=torch.full((2, 2), 100.0),
    )
    advance(state, 0, approach, initialize=True)
    advance(state, 17, lifted)
    assert not state.lift_peak.any()
    assert not state.cross_peak.any()
    advance(state, 18, lifted)
    assert state.lift_peak[0] > 4 * state.lift_peak[1]
    assert state.cross_peak[0] > 8 * state.cross_peak[1]
    assert not state.crossed.any()
    assert not state.load_peak.any()
    before = state.components.clone()
    advance(state, 19, lifted)
    torch.testing.assert_close(state.components[:, :2], before[:, :2])


@pytest.mark.parametrize("version", [p.PLACEMENT_REWARD, p.SUPPORT_REWARD])
def test_productive_lift_does_not_charge_exploration_as_executed_extension(version):
    state = Phase2Progress(1, "cpu", PHASE2_FIELDS, reward_version=version)
    sample = stance(
        1,
        length=torch.full((1, 2), 0.33),
        wheel_bottom=torch.full((1, 2), -0.20),
        wheel_rear=torch.full((1, 2), -0.12),
        wheel_load=torch.zeros(1, 2),
    )
    advance(state, 0, sample, initialize=True)
    sample.length.fill_(0.29)
    sample.target_length.fill_(0.150)
    advance(state, 18, sample)
    sample.length.fill_(0.27)
    sample.target_length.fill_(0.210)
    advance(state, 19, sample)
    i = list(p.TERM_WEIGHTS).index("active_extension")
    assert state.components[0, i] == 0
    sample.length.fill_(0.29)
    advance(state, 20, sample)
    assert state.components[0, i] < 0


def test_registry_checkpoint_and_restore_cpu(tmp_path):
    job = load_job_config(PREPARED)
    validate_job(job)
    roundtrip = job_from_record(json.loads(json.dumps(job.as_run_record())))
    validate_job(roundtrip)
    assert execution_service(job)["module"].endswith("stair_backend")
    assert job.limits.formal_updates == 0 and job.initialization.mode == "scratch"
    with pytest.raises(ValueError, match="2A"):
        validate_job(replace(job, ppo=replace(job.ppo, learning_rate=3e-5)))
    torch.manual_seed(33921)
    obs = TensorDict(
        {
            assembly.ACTOR_KEY: torch.zeros(3, 47),
            assembly.CRITIC_KEY: torch.zeros(3, 84),
            assembly.CONTROL_KEY: torch.ones(3, 1, dtype=torch.bool),
        },
        batch_size=[3],
    )
    learner = build_policy(job, obs, device="cpu")["ppo"]
    assert learner.actor_kl_guard[0] == 0.02
    assert [opt["lr"] for opt in learner.optimizer.param_groups] == [9e-5, 3e-4]
    torch.testing.assert_close(
        learner.actor.log_std.exp(), torch.tensor([0.08, 0.08, 6, 0.08, 0.08, 6])
    )
    course = Course(p.COURSE)
    progress = new_state(1)
    for t in range(70):
        advance(progress, t, stance(1), initialize=t == 0)
    env = TrainingEnvironment.__new__(TrainingEnvironment)
    env.interface = p.ACTOR
    env.course = course
    env.num_envs = 1
    counters = torch.tensor([11])
    env.core = NS(identified_dr=NS(episodes=counters), device="cpu")
    env.skill = NS(progress=progress, action_version=p.ACTION, set_level=lambda level: None)
    env.reset = lambda: progress.reset(torch.tensor([0]), course.level)
    state = env.runtime_state()
    from native_stand.learning.ppo.stair_phase2 import inference_spec

    inf = inference_spec(job)
    body = assembly.capture_full(
        learner, counters={"updates": 0}, curriculum={}, mixing={}, source_identity={}
    )
    body.update(
        inference_spec=inf.record(), output_contract=p.output_contract(), runtime_state=state
    )
    path = tmp_path / "full.pt"
    save_full(path, body)
    loaded = load_source(path)
    restored = build_policy(job, obs, device="cpu", source=loaded)["ppo"]
    assembly.restore_full(restored, loaded.payload)
    for a, b in zip(learner.actor.parameters(), restored.actor.parameters(), strict=True):
        assert torch.equal(a, b)
    cp = inference.from_source(loaded, inf)
    torch.testing.assert_close(
        cp.mean(obs[assembly.ACTOR_KEY]), learner.actor.mean(obs[assembly.ACTOR_KEY])
    )
    counters[:] = 88
    env.load_runtime_state(loaded.payload["runtime_state"])
    assert counters.tolist() == [11] and progress.hold_tick.tolist() == [-1]
    assert course.state_dict() == state["course"]


def test_placement_recipe_has_no_standalone_update_grant():
    prepared = PREPARED.with_name("stair_phase2a_productive_lift_prepared.json")
    job = load_job_config(prepared)
    validate_job(job)
    assert job.reward.version == p.PLACEMENT_REWARD
    assert job.limits.formal_updates == 0
    with pytest.raises(ValueError, match="2A"):
        validate_job(
            replace(
                job,
                limits=replace(job.limits, formal_updates=997),
                assets={
                    key: value for key, value in job.assets.items() if key != "preparation_only"
                },
            )
        )


def test_support_priority_uses_one_fresh_grant_and_frozen_reward_receipt(tmp_path):
    prepared = PREPARED.with_name("stair_phase2a_support_priority_prepared.json")
    job = load_job_config(prepared)
    p.validate_job(job)
    assert job.limits.formal_updates == 0 and job.initialization.mode == "scratch"
    assets = {k: v for k, v in job.assets.items() if k != "preparation_only"}
    job = replace(job, limits=replace(job.limits, formal_updates=p.SUPPORT_UPDATES), assets=assets)
    with pytest.raises(ValueError, match="2A"):
        p.validate_job(job)
    path = tmp_path / "reward_order.json"
    path.write_text(
        json.dumps(
            {
                "version": p.SUPPORT_REWARD,
                "reward_contract_sha256": json_digest(job.as_run_record()["reward"]),
                "passed": True,
                "old_score_reconstructed": True,
                "u200_fixed_cases": 6,
                "u200_guide_timeout_cases": 1,
            }
        )
    )
    ref = dict(path=str(path), sha256=file_sha256(path))
    assets[p.SUPPORT_GRANT] = {"target_run": str(tmp_path / job.name), "reward_order": ref}
    p.validate_job(job)
    assert p.advisory_reviews(job) and not p.from_settled_placement(job)
    assert support_grant_references(job) == {"phase2a_reward_order": ref}
    for total in (994, 997, 1000, 10001):
        with pytest.raises(ValueError, match="2A"):
            p.validate_job(replace(job, limits=replace(job.limits, formal_updates=total)))
    path.write_text("{}")
    with pytest.raises(ValueError, match="grant identity differs"):
        support_grant_references(job)


def test_repaired_scratch_bias_and_single_sample_load_spike():
    from native_stand.tasks.stair.phase2_lift import nonmain_load_cost

    job = load_job_config(PREPARED.with_name("stair_phase2a_productive_lift_prepared.json"))
    obs = TensorDict(
        {
            assembly.ACTOR_KEY: torch.zeros(2, 47),
            assembly.CRITIC_KEY: torch.zeros(2, 84),
            assembly.CONTROL_KEY: torch.ones(2, 1, dtype=torch.bool),
        },
        batch_size=[2],
    )
    actor = build_policy(job, obs, device="cpu")["ppo"].actor
    from native_stand.learning.ppo.recovery_cubic import cubic_targets

    neutral = cubic_targets(actor.mlp[-1].bias.tanh(), actor.center, actor.lower, actor.upper)
    torch.testing.assert_close(p.project_targets(neutral), torch.tensor(p.PLACEMENT_START_TARGET))
    # A one-tick impulse must not outweigh a later 100 ms of non-main support.
    up = torch.tensor([100.0, 100.0, 3000.0, 6000.0])
    cost = nonmain_load_cost(up, torch.tensor([95.0, 0.0, 0.0, 0.0]), torch.full_like(up, 100.0))
    assert cost[0] == 0 and 0 < cost[1] < cost[2] < cost[3] < 100 * cost[1]


def test_placement_revision_keeps_settled_balance_and_respects_prior_attempt(tmp_path):
    source = tmp_path / "original"
    checkpoint = source / "checkpoints" / "model_update_3.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint identity fixture")
    reference = {
        "checkpoint": str(checkpoint),
        "sha256": file_sha256(checkpoint),
        "update": 3,
        "stage": "formal",
    }
    old = load_job_config(PREPARED).as_run_record()
    old["limits"]["formal_updates"] = 1000
    rows = {
        "run": dict(run_id="original", logical_run_id="logical", limits=old["limits"], config=old),
        "state": dict(
            run_id="original",
            attempt_id="smoke",
            stage="formal",
            status="STOPPED_BOUNDED",
            failure=None,
            updates_used=3,
            latest_model=reference,
            continuation_model=reference,
        ),
        "budget": dict(
            limits=dict(smoke=0, formal=1000),
            used=dict(smoke=0, formal=3),
            authorized=True,
            attempts={
                "smoke": dict(
                    status="STOPPED_BOUNDED",
                    exit_code=0,
                    reason="phase2a_engineering_return_order_unknown",
                    updates=3,
                )
            },
        ),
    }
    table = {"target_run": str(tmp_path / "repair")}
    for key, body in rows.items():
        path = source / f"{key}.json"
        path.write_text(json.dumps(body))
        table[key] = dict(path=str(path), sha256=file_sha256(path))
    made = load_job_config(PREPARED.with_name("stair_phase2a_productive_lift_prepared.json"))
    job = replace(
        made,
        name="repair",
        limits=replace(made.limits, formal_updates=997),
        assets={p.ASSET: p.asset_contract(), p.BALANCE: table},
    )
    assert (
        balance_references(job, ())["phase2a_predecessor_checkpoint"]["sha256"]
        == reference["sha256"]
    )
    with pytest.raises(ValueError, match="settled prior balance"):
        balance_references(replace(job, limits=replace(job.limits, formal_updates=1000)), ())
    (source / "budget.json").write_text("{}")
    with pytest.raises(ValueError, match="predecessor identity differs"):
        balance_references(job, ())


def test_advisory_continuation_requires_bound_full_checkpoint_and_exact_balance(tmp_path):
    prepared = load_job_config(PREPARED.with_name("stair_phase2a_productive_lift_prepared.json"))
    old_root = tmp_path / "repaired"
    checkpoint = old_root / "checkpoints" / "model_update_3.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"bound checkpoint")
    ref = {
        "checkpoint": str(checkpoint),
        "sha256": file_sha256(checkpoint),
        "stage": "formal",
        "update": 3,
    }
    parent = prepared.as_run_record()
    parent["limits"]["formal_updates"] = 997
    parent["assets"][p.BALANCE] = {"target_run": str(old_root)}
    rows = {
        "run": dict(
            run_id=old_root.name, logical_run_id="id", limits=parent["limits"], config=parent
        ),
        "state": dict(
            run_id=old_root.name,
            attempt_id="test",
            stage="formal",
            status="STOPPED_BOUNDED",
            failure=None,
            updates_used=3,
            latest_model=ref,
            continuation_model=ref,
        ),
        "budget": dict(
            authorized=True,
            limits=dict(smoke=0, formal=997),
            used=dict(smoke=0, formal=3),
            attempts={
                "test": dict(
                    status="STOPPED_BOUNDED",
                    exit_code=0,
                    reason="phase2a_engineering_return_order_unknown",
                    updates=3,
                )
            },
        ),
    }
    table = {"target_run": str(tmp_path / "advisory")}
    for key, value in rows.items():
        path = old_root / (key + ".json")
        path.write_text(json.dumps(value))
        table[key] = {"path": str(path), "sha256": file_sha256(path)}
    job = replace(
        prepared,
        name="advisory",
        initialization=replace(
            prepared.initialization, mode="full", checkpoint=checkpoint, sha256=ref["sha256"]
        ),
        limits=replace(prepared.limits, formal_updates=994),
        assets={p.ASSET: p.asset_contract(p.PLACEMENT_REWARD, advisory=True), p.BALANCE: table},
    )
    p.validate_job(job)
    assert balance_references(job, ())["phase2a_predecessor_checkpoint"]["path"] == str(checkpoint)
    with pytest.raises(ValueError, match="settled prior balance"):
        balance_references(replace(job, limits=replace(job.limits, formal_updates=997)), ())
    with pytest.raises(ValueError, match="unchanged full learner"):
        balance_references(
            replace(job, initialization=replace(job.initialization, sha256="a" * 64)), ()
        )


def promote_fixture(count=96):
    row = {key: 0 for key in PHASE2_FIELDS}
    row.update(ended=count * 3, impact=count * 3)
    row["clear_without_hold_count"] = count * 3
    for key in p.SPEED_KEYS:
        row.update(
            {
                f"{key}_{name}": v
                for name, v in dict(
                    impact=count,
                    crossed=count,
                    guard=0,
                    stood=90,
                    joint_pass=82,
                    left=32,
                    right=32,
                    together=32,
                    load10=count,
                    load25=count,
                    load50=count,
                ).items()
            }
        )
    return [row[key] for key in PHASE2_FIELDS]


def test_course_and_u3_guard_are_consumers_of_finished_rows_only(tmp_path):
    good = promote_fixture()
    course = Course(p.COURSE)
    zero = [0] * len(course.fields)
    course.record([good, zero, zero])
    clone = Course(p.COURSE)
    clone.restore(course.state_dict())
    assert clone.review(50)["decision"] == "PASSED"
    clone.record([good, zero, zero])
    assert clone.review(100)["next_level"] == 1
    skinny = good.copy()
    skinny[PHASE2_FIELDS.index("speed_19_22_right")] = 10
    course.record([skinny, zero, zero])
    assert course.review(50)["decision"] == "PASSED"  # The earlier good window supplies coverage.
    course.record([skinny, zero, zero])
    assert course.review(100)["decision"] == "UNKNOWN"
    report = phase2_summary(dict(zip(PHASE2_FIELDS, zero, strict=True)))
    assert not phase2_smoke_review(report)["passed"]
    # Actual adapter stores the gate result and closes the engineering block.
    adapter = StairAdapter(NS())
    adapter.first_optimization_verified = False
    adapter.ppo = NS(mask_summary={"Actor_post_Adam_accepted_KL_peak": 0.019})
    adapter.env = NS(
        course=Course(p.COURSE),
        skill=NS(progress=new_state(1), level=0, set_level=lambda level: None),
    )
    context = NS(updates_used=3, verify_first_update=lambda: None, limit_reason=None)
    metrics = {}
    adapter._after_phase2a(context, metrics, [zero] * 3)
    assert context.limit_reason == "phase2a_engineering_return_order_unknown"
    assert metrics["stair_phase2a"]["engineering_return_order"]["status"] == "UNKNOWN"
    path = tmp_path / "metrics.jsonl"
    writer = MetricsWriter(path, every_updates=1, tensorboard=False)
    assert writer.write({"update": 3, **metrics})
    assert json.loads(path.read_text())["stair_phase2a"] == metrics["stair_phase2a"]


def test_phase2a_continuation_reviews_learner_u100_without_stopping_training():
    course = Course(p.COURSE)
    zero = [0] * len(course.fields)
    adapter = StairAdapter(NS())
    adapter.phase2a_source_updates = 3
    adapter.first_optimization_verified = True
    adapter.ppo = NS(mask_summary={})
    adapter.env = NS(
        course=course,
        skill=NS(progress=new_state(1), level=0, set_level=lambda level: None),
    )
    # The original frozen startup point had no qualifying return comparison.
    course.record([zero] * 3)
    context = NS(updates_used=97, limit_reason=None)
    metrics = {}
    adapter._after_phase2a(context, metrics, [zero] * 3)
    assert metrics["stair_training_window"]["decision"] == "UNKNOWN"
    assert metrics["stair_training_window"]["through_update"] == 100
    assert metrics["stair_phase2a"]["checkpoint_review"] == {
        "learner_update": 100,
        "stops_training": False,
    }
    assert metrics["stair_phase2a"]["training_chain_updates"] == 103
    assert context.limit_reason is None


def test_isaac_sample_consumer_stamps_ground_force_geometry_and_true_joint_velocity(monkeypatch):
    """Exercise the real skill consumer on SI physics snapshots without importing Isaac."""
    n = 2
    skill = StairPhase2Skill(None, None, None, action_version=p.ACTION)
    support = torch.zeros(n, 3, 3)
    support[:, :2, 2] = 54.0
    step = support.clone()
    step[:, 2, 1] = -123.0  # Pre-hit obstacle force cannot appear in the prefix.
    f = torch.zeros(n, 3)
    physical_dq = torch.tensor([[1.0, 2, 3, 4, 5, 6], [8.0, 7, 6, 5, 4, 3]])
    root = f.clone()
    root[:, 2] = 0.40
    orientation = torch.tensor([[0.7071068, 0, 0, 0.7071068]] * n)
    wheels = root[:, None, :].repeat(1, 2, 1)
    wheels[..., 1] = 0.4
    wheels[..., 2] = 0.06
    com_z = torch.tensor([0.38, 0.34, 0.45])
    com_pos = torch.zeros(n, 3, 3)
    com_pos[..., 2] = com_z
    com_speed = com_pos * 0.25
    nominal_mass = torch.tensor([15.0] * n)
    actual_mass = torch.tensor([[10.0, 3.0, 2.0], [10.0, 3.0, 2.0]])
    adopted = torch.tensor([[0.1, 0.2, 15.0, -0.1, 0.2, 12.0]] * n)
    base = NS(tick=0, adopted=adopted, motor_actual=torch.zeros(n, 6))
    dr = NS(
        dq=NS(),
        target_delay=torch.full((n,), 5),
        mu=torch.full((n, 2), 0.5),
        com=f,
    )
    payload = NS(
        root_lin_vel_w=NS(torch=f.clone()),
        root_ang_vel_w=NS(torch=f.clone()),
        root_pos_w=NS(torch=root),
        root_quat_w=NS(torch=orientation),
        body_link_pos_w=NS(torch=wheels),
        body_com_pos_w=NS(torch=com_pos),
        body_com_lin_vel_w=NS(torch=com_speed),
        joint_vel=NS(torch=physical_dq),
    )
    env = NS(
        robot=NS(data=payload),
        ids=list(range(6)),
        motion_timing=NS(base=base, dr=dr),
        identified_packets=NS(age=torch.zeros(n), leg_age=torch.zeros(n)),
        identified_dr=dr,
        sensor=NS(data=NS(net_forces_w=NS(torch=step))),
        wheel_body_ids=[0, 1],
        wheel_sensor_ids=[0, 1],
        reference=torch.zeros(n, 6),
        motion_observation_command=torch.tensor([[1.8, 0.04, 0.4]] * n),
    )
    skill.env = env
    skill.snapshots = SnapshotHistory(adopted)
    skill.local_lip = ContactedLip(torch.tensor([[0.46, 0.20, 0.0], [0.55, 0.20, 0.0]]))
    skill.first_heading = torch.zeros(n)
    skill.nominal_mass, skill.phase2_mass = nominal_mass, actual_mass
    skill.motion_owned = torch.ones(n, dtype=torch.bool)
    skill.stair_owned = ~skill.motion_owned
    skill.progress = new_state(n)
    skill.wheel_wall = torch.zeros(n, 2)
    skill.wheel_top = torch.zeros(n, 2)
    skill.phase2_wheel_shapes = torch.tensor([0, 1])
    skill.non_main_phase2 = torch.tensor([2])
    skill.chassis_sensor_id = 2
    skill.anchors = torch.zeros(n, 2, 3)
    skill.local_forward = torch.tensor([0.0, 0.0, -1.0])
    skill.angles_gravity = skill.local_forward.expand(n, 3)
    skill.body_weight_N = actual_mass.sum(-1) * 9.81
    skill.handoff_draw = torch.zeros(n)
    skill.impact_origin = torch.full((n,), -1)
    low = high = wheels.clone()
    low[..., 2] = 0
    monkeypatch.setattr(skill, "bounds", lambda: (low, high))

    def upright_inverse(_orientation, vector):
        return torch.stack((vector[..., 0], vector[..., 2], -vector[..., 1]), -1)

    sensor = torch.full((n, 31), -9.0)
    out = []
    for tick in range(13):
        base.tick = tick
        skill.wheel_wall[0, 0] = 5.0 if tick == 11 else 0.0
        skill._measure_progress(
            tick, torch.zeros(n, 3), support, torch.zeros(n, dtype=torch.bool), upright_inverse
        )
        out.append(skill.value_input(env, sensor))
    assert out[10][:, 28:35].abs().sum() == 0
    assert out[10][:, 41:47].abs().sum() == 0
    assert out[11][:, 41].tolist() == [1.0, 0.0]
    assert out[11][:, 28].tolist() == pytest.approx([0.05, 0.0])
    assert out[11][:, 32].tolist() == pytest.approx([-1.23, 0.0])
    torch.testing.assert_close(out[11][:, 10:16], physical_dq / 20.0)
    torch.testing.assert_close(out[11][:, 49], (com_speed[..., 2] * actual_mass).sum(-1) / 15 / 2)
    # The new hit cannot release a cached older observation; only one reset row is invalidated.
    env.identified_packets.leg_age[:] = 2
    assert skill.value_input(env, sensor)[:, 41:47].abs().sum() == 0


def test_first_adopted_packet_uses_existing_v4_interpolation_and_projected_target(monkeypatch):
    from native_stand.students.step_checks import StepChecks

    dtype = torch.float32
    adopted = torch.tensor([[0.02, 0.03, 11.0, -0.03, 0.07, 12.0]], dtype=dtype)
    raw = torch.tensor([[1.45, 1.45, 90.0, -1.49, 1.46, 85.0]], dtype=dtype)
    skill = StairPhase2Skill(None, None, None, action_version=p.ACTION, compact_execution=True)
    state = skill.progress = new_state(1)
    state.tick, state.hit_tick[0], state.impact[0] = 20, 0, True
    skill.bridge_scale = adopted.new_tensor([1.5, 1.5, 100, 1.5, 1.5, 100])
    skill.entry_target = torch.zeros_like(adopted)
    skill.previous_adopted = None
    skill.motion_owned = torch.tensor([True])
    skill.stair_owned = torch.tensor([False])
    skill.first_stair_origin = torch.tensor([-1])
    skill.impact_origin = torch.tensor([0])
    core = NS(
        motion_timing=NS(base=NS(tick=20, adopted=adopted, adopted_origin=torch.full((1, 6), 20)))
    )
    skill.env = core
    monkeypatch.setattr(skill, "ordinary", lambda _core: torch.tensor([True]))
    checks = StepChecks()
    desired = skill.physical_targets(raw, checks)
    checks.verify()
    request, owned = skill.actions(core, raw)
    assert owned.tolist() == [True]
    torch.testing.assert_close(request * skill.bridge_scale, adopted.lerp(desired, 1 / 3))
    torch.testing.assert_close(core.motion_timing.base.adopted, adopted)
    core.motion_timing.base.tick = 26  # PD adopted packet origin 20 on tick 25.
    skill._track_v4_adoption()
    assert state.first_adoption_ms.tolist() == [25]
    for ticks, mix in ((10, 2 / 3), (20, 1.0)):
        state.stair_ticks[0] = ticks
        request, _ = skill.actions(core, raw)
        torch.testing.assert_close(request * skill.bridge_scale, adopted.lerp(desired, mix))


def test_phase2_budget_only_enables_the_authorized_block_and_keeps_review_boundaries():
    preparation = load_job_config(PREPARED)
    p.validate_job(preparation)
    assert preparation.limits.formal_updates == 0
    assert preparation.assets[p.ASSET]["block_ceiling_updates"] == 1000
    job = replace(
        preparation,
        assets={k: v for k, v in preparation.assets.items() if k != "preparation_only"},
        limits=replace(preparation.limits, formal_updates=1000),
    )
    p.validate_job(job)
    with pytest.raises(ValueError, match="2A"):
        p.validate_job(replace(job, limits=replace(job.limits, formal_updates=1001)))
    with pytest.raises(ValueError, match="2A"):
        p.validate_job(replace(job, limits=replace(job.limits, chain_wall_s=3600.0)))
    adapter = StairAdapter(NS())
    adapter.first_optimization_verified = True
    adapter.ppo = NS(mask_summary={})
    course = Course(p.COURSE)
    adapter.env = NS(course=course, skill=NS(progress=new_state(1), level=0))
    rows = [[0] * len(course.fields) for _ in course.levels]
    for update in (100, 300, 500, 999):
        context = NS(updates_used=update, limit_reason=None)
        adapter._after_phase2a(context, {}, rows)
        expected = f"phase2a_checkpoint_review_u{update}" if update < 999 else None
        assert context.limit_reason == expected
