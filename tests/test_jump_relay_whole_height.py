from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from test_jump_relay import packet

from native_stand.artifacts.checkpoint import (
    FULL_STATE_KEYS,
    SCHEMA_VERSION,
    LoadedSource,
    load_actor_source,
    load_source,
    save_full,
)
from native_stand.artifacts.io import file_sha256, read_json, write_json
from native_stand.artifacts.metrics import MetricsWriter
from native_stand.experiments.config import (
    ConfigError,
    InitializationConfig,
    job_from_record,
    load_job_config,
)
from native_stand.learning.ppo import assembly, jump_relay
from native_stand.simulation.dispatch import require_supported
from native_stand.simulation.engine import GenericPPOAdapter
from native_stand.simulation.jump_relay_backend import (
    REQUIRED,
    allocation,
    learner_binding,
    validate_whole_height_source,
)
from native_stand.simulation.jump_relay_deployment import export_execution
from native_stand.simulation.jump_relay_isaac import IsaacRelay, MotionFrameBank
from native_stand.tasks.jump import relay, relay_height
from native_stand.tasks.jump.relay_supervision import inference_spec

FROZEN_TEST_SCOPE = "PORTABLE"


def job_for(version):
    recipe = "height_v7" if version == 7 else "whole_height_v8"
    root = Path(__file__).resolve().parents[1]
    return load_job_config(root / "configs" / "jobs" / f"jump_relay_{recipe}_isaac_prepared.json")


def test_v8_learner_only_inherits_the_v7_mean_and_clock(tmp_path):
    old, current = (job_for(v) for v in (7, 8))
    require_supported(current, "train")
    assert relay.build_task(current).contract["schedule"]["jump_ms"] == 850
    assert len(relay.critic_fields(current)) == len(relay.critic_fields(old))
    assert current.model.critic_input == 694
    old_mean = assembly.build_actor(old)
    old_mean.log_std.data.fill_(-3)
    full = dict.fromkeys(FULL_STATE_KEYS)
    full.update(
        schema_version=SCHEMA_VERSION,
        actor=old_mean.state_dict(),
        counters={"updates": 400},
        update=400,
        critic_privileged_version=relay.HEIGHT_CRITIC,
        action_version=old.action.version,
        interface_version=old.model.interface,
        runtime_state=dict(version=relay.EXECUTION, course=dict(version=relay.HEIGHT_COURSE)),
        output_contract=relay.contract(old),
    )
    checkpoint = tmp_path / "preserved-u400.pt"
    reference = dict(path="new-motion.pt", sha256="f" * 64)
    current = replace(
        current,
        initialization=InitializationConfig("actor_only", checkpoint, "d" * 64),
        assets={**current.assets, "jump_bindings": {"motion_actor": reference}},
    )
    source = LoadedSource(full, checkpoint, "d" * 64)
    transferred = jump_relay.bootstrap_actor(current, source)
    x = torch.randn(80, 115)
    x[:, -2] = torch.arange(80) * 0.01
    x[:, -1] = x[:, -2] / 0.8
    y = x.clone()
    y[:, -1] = x[:, -2] / 0.85
    torch.testing.assert_close(transferred.mean(y), old_mean.mean(x), rtol=1e-5, atol=1e-6)
    for name, value in old_mean.mlp.state_dict().items():
        after = transferred.mlp.state_dict()[name]
        if name == "0.weight":
            torch.testing.assert_close(after[:, -1], value[:, -1] * (850 / 800))
            assert torch.equal(after[:, :-1], value[:, :-1])
        else:
            assert torch.equal(value, after)
    with pytest.raises(ValueError, match="identified v7 full u400"):
        jump_relay.bootstrap_actor(
            current,
            LoadedSource(
                {**full, "update": 1000, "counters": {"updates": 1000}},
                source.path,
                source.sha256,
            ),
        )


def state_sample(*, whole, height=0.4, contact=False, vz=2.2):
    m = packet(contact=contact, h=whole, vz=vz)
    m["COM"][:, 2] = height
    m["whole_clearance"] = torch.tensor([whole])
    m["support_force_N"] = m["normal"].sum(-1)
    return m


def test_v8_pays_one_bilateral_launch_and_tracks_first_flight_across_handoff():
    zeros = torch.zeros(1)
    ok, q = ~zeros.bool(), torch.zeros((1, 4))
    progress = relay_height.WholeHeightProgress(zeros)
    launch = relay_height.LaunchProgress(zeros)

    def tick(ms, sample):
        return progress.tick(sample, ms, 850, ok, zeros, zeros, leg_q=q, observed=ok, launch=launch)

    supported = state_sample(whole=0.0, contact=True)
    supported["length"][:, 0] += 0.07
    supported["tilt"][:, 0] = 0.2
    tick(10, supported)
    assert not progress.form_ticks.any() and progress.entry_peak[0, 0] > 0.06
    assert progress.form_quality()[0].item()
    launch.work[:] = 10
    for ms in range(831, 851):
        # The highest recorded COM during Jump precedes the end of debounce.
        clearance = 0.10 if ms == 833 else 0.05
        rise = 0.18 if ms == 833 else 0.0
        payout = tick(ms, state_sample(whole=clearance, height=0.4 + rise))
    assert progress.takeoff_ms.item() == 831 and payout.item() == pytest.approx(0.8)
    assert progress.rise.item() == pytest.approx(0.18)
    assert progress.whole.item() == pytest.approx(0.10)
    assert progress.pending_flight().item()
    progress.return_flight(state_sample(whole=0.25, height=0.61), 851, ok, zeros, q)
    touch = state_sample(whole=0, height=0.43, contact=True)
    touch["support_force_N"].fill_(2000)
    progress.return_flight(touch, 900, ok, zeros, q)
    progress.return_flight(state_sample(whole=0.7, height=0.9), 950, ok, zeros, q)
    assert progress.landed.item() and progress.first_land_ms.item() == 900
    assert progress.rise.item() == pytest.approx(0.21)
    assert progress.whole.item() == pytest.approx(0.25)
    assert progress.lead_paid.item() == pytest.approx(0.8)
    assert progress.land_peak.item() == 2000
    assert progress.terminal_reward(ok, zeros + 20).item() > 60
    assert progress.terminal_reward(~ok, zeros + 20).item() == -20

    cost_bound = 0.85 * relay.PROCESS_COST_RATE_BOUND * relay.process_time_scale(850, True)
    assert cost_bound == pytest.approx(9.31)
    assert 20 * job_for(8).ppo.gamma ** 84 > relay.WHOLE_LEAD + cost_bound


def test_v8_ignores_slipped_or_unconfirmed_departure_and_one_sided_push():
    ref = torch.zeros(1)
    q, yes = torch.zeros((1, 4)), ~ref.bool()
    launch = relay_height.LaunchProgress(ref)
    launch.work[0] = torch.tensor([12.0, 0.0])
    a = relay_height.WholeHeightProgress(ref)

    def tick(ms, m):
        return a.tick(m, ms, 850, yes, ref, ref, leg_q=q, observed=yes, launch=launch)

    touch = state_sample(whole=0, contact=True)
    tick(100, touch)
    unqualified = state_sample(whole=0.0, height=0.7)
    unqualified["clearance"].fill_(0.2)  # the other bodies still touch
    tick(101, unqualified)
    assert a.streak.item() == 0
    tick(102, state_sample(whole=0.30, height=0.60))
    tick(103, touch)  # no full flight
    for ms in range(104, 124):
        tick(ms, state_sample(whole=0.11, height=0.45))
    assert a.taken.item() and a.whole.item() == pytest.approx(0.11)
    assert a.lead_paid.item() == 0.0
    form = state_sample(whole=0.09, height=0.42)
    form["length"][:, 0] += 0.04
    tick(125, form)
    assert not a.form_quality()[0].item()


def test_v8_all_parts_drop_the_envelope_to_the_lowest_at_the_same_frame():
    pytest.importorskip("warp")
    from native_stand.simulation.jump_body_clearance import BodyClearance

    names = ("wheel", "guide", "rod", "chassis")
    frame = np.eye(4).tolist()
    description = {
        "collision_shapes": [
            dict(
                body="wheel",
                kind="Cylinder",
                body_frame=frame,
                axis=0,
                radius=0.06,
                half_height=0.02,
            ),
            dict(body="guide", kind="Sphere", body_frame=frame, radius=0.03),
            dict(
                body="rod", kind="Capsule", body_frame=frame, axis=2, radius=0.02, half_height=0.15
            ),
            dict(body="chassis", kind="Cube", body_frame=frame, half_size=[0.1, 0.1, 0.05]),
        ],
    }
    visual = {
        3: [np.array([[-0.1, -0.1, -0.12], [0.1, -0.1, -0.12], [0, 0.1, -0.12], [0, 0, 0.04]])]
    }
    clearance = BodyClearance(names, description, visual, rows=2, device="cpu")
    poses = torch.zeros(2, 4, 7)
    poses[..., 6] = 1
    poses[..., 2] = torch.tensor([[0.46, 0.41, 0.43, 0.42], [0.26, 0.52, 0.62, 0.57]])
    # Second frame tilts the cylinder axis vertically; use the half width.
    poses[1, 0, 4] = 2**-0.5
    poses[1, 0, 6] = 2**-0.5
    coll, whole = clearance(poses[..., :3], poses[..., 3:])
    torch.testing.assert_close(coll[:, 0], torch.tensor([0.40, 0.38, 0.26, 0.37]))
    torch.testing.assert_close(whole.amin(0), torch.tensor([0.26, 0.24]))
    assert whole.amin(0).max() < whole.amax(1).min()


def test_v8_dr_and_short_guard_advance_only_on_real_fresh_outcomes():
    c = relay_height.WholeHeightCourseWindow()
    vx = c.commands(np.random.default_rng(41), 4096)
    assert (vx >= 1.0).sum() == 3195 and vx.max() == 2.0
    assert all((vx == command).sum() >= 400 for command in (0.0, 1.0, 2.0))

    def cohort(**more):
        counts = dict(
            height_anchor_attempted=200,
            height_anchor_caught=181,
            height_anchor_caught_dual_height=60,
            height_anchor_expected_entry=150,
            short_shadow_paired=200,
            **more,
        )
        return [[counts.get(k, 0) for k in c.fields]] * 3

    for _ in range(16):
        c.record(cohort(short_shadow_false_positive=20))
    assert c.level == c.hard_level and not c.force_full_catch
    c.record(cohort(short_shadow_false_positive=8))  # exactly 4%
    assert not c.force_full_catch
    c.record(cohort(short_shadow_false_positive=9))
    resumed = relay_height.WholeHeightCourseWindow()
    resumed.restore(c.state_dict())
    assert resumed.force_full_catch and resumed.state_dict() == c.state_dict()
    rule = job_for(8).assets["jump_relay"]
    ref = torch.zeros(1)
    assert relay_height.DualCatch(ref, rule, reused=True).selected.end_ms == 750
    assert relay_height.DualCatch(ref, rule, reused=True, force_full=True).selected.end_ms == 1200


def test_v8_actual_outcome_consumer_publishes_whole_height_impact_and_shadow(tmp_path):
    ref = torch.tensor([0.0, 1.0, 2.0, 2.0])
    ready = torch.ones_like(ref, dtype=torch.bool)
    env = IsaacRelay.__new__(IsaacRelay)
    env.whole_enabled = env.height_enabled = env.tuck_enabled = True
    env.air = a = relay_height.WholeHeightProgress(ref)
    env.launch = relay_height.LaunchProgress(ref)
    env.course = relay_height.WholeHeightCourseWindow()
    env.scene = SimpleNamespace(physics=SimpleNamespace(mass=torch.full((4, 1), 20.0)))
    env.command_v = env.trigger_speed = ref
    env.speed_band = ref.long()
    env.eligible, env.failed, env.plant_fault = ready, ~ready, ~ready
    env.catch_ms = env.catch_window_ms = env.catch_executed_ms = 1200
    env.approach_ms, env.jump_ms, env.approach_replayed, env.sample_level = 1750, 850, False, 0
    env.catch = relay_height.DualCatch(ref, job_for(8).assets["jump_relay"], reused=False)
    env.catch.short.passed[:] = torch.tensor([True, True, False, True])
    a.taken[:] = a.landed[:] = ready
    a.rise.fill_(0.23)
    a.whole.fill_(0.35)
    a.form_ticks.fill_(820)
    a.land_peak[:] = torch.tensor([10, 16, 20, 30]) * (20.0 * 9.81)
    succeeded = torch.tensor([True, False, True, True])
    env.episode_return = torch.where(succeeded, 55.0, -20.0)
    sample = {k: v.expand((4, *v.shape[1:])) for k, v in packet(contact=True).items()}
    env._record_outcomes(sample, succeeded)
    result = env.last
    assert result["rates"]["short_shadow_false_positive_rate"] == 0.25
    assert result["rates"]["high_jump_short_missed_rate"] == 1 / 3
    assert result["means"]["caught_whole_clearance_m"] == pytest.approx(0.35)
    assert result["percentiles"]["impact_peak_p50_BW"] == pytest.approx(18)
    assert result["percentiles"]["impact_peak_p90_BW"] == pytest.approx(27)
    assert result["counts"]["height_anchor_caught_dual_height"] == 3
    assert "virtual_5cm_span_m" not in result["means"]
    writer = MetricsWriter(tmp_path / "metrics.jsonl", every_updates=1, tensorboard=False)
    logged = {}
    writer._board = SimpleNamespace(add_scalar=lambda key, value, step: logged.update({key: value}))
    writer.write(dict(update=1, jump_relay=result))
    assert logged["jump_relay/percentiles/impact_peak_p90_BW"] == pytest.approx(27)
    assert logged["jump_relay/means/caught_whole_clearance_m"] == pytest.approx(0.35)


def test_v8_formal_config_admits_actor_seed_and_locks_export_clock(tmp_path):
    raw = read_json(job_for(8).config_path)
    raw["assets"].pop("preparation_only")
    raw["initialization"] = dict(mode="actor_only", checkpoint="v7/u400.pt", sha256="a" * 64)
    raw["limits"]["formal_updates"] = 8177
    raw["assets"]["jump_bindings"] = {
        "motion_actor": {"path": "m.pt", "sha256": "b" * 64},
        "motion_export": {"path": "m.json", "sha256": "c" * 64},
    }
    job = load_job_config(write_json(tmp_path / "v8_formal.json", raw))
    assert job.initialization.checkpoint == tmp_path / "v7/u400.pt"
    frozen = job_from_record(read_json(write_json(tmp_path / "run.json", job.as_run_record())))
    assert relay.build_task(frozen).contract == relay.build_task(job).contract
    assert frozen.limits.formal_updates == 8177
    assert export_execution(job, inference_spec(job))["jump_ms"] == 850
    bad_clock = replace(
        job,
        assets={**job.assets, "jump_relay": {**job.assets["jump_relay"], "jump_ms": 800}},
    )
    with pytest.raises(ValueError, match="five-frame timed relay"):
        export_execution(bad_clock, inference_spec(bad_clock))
    raw["curriculum"]["version"] += "_unknown"
    with pytest.raises(ConfigError, match="actor_only只接入"):
        load_job_config(write_json(tmp_path / "wrong.json", raw))


@pytest.fixture
def v7_predecessor(tmp_path):
    run = tmp_path / "failed-v7"
    old = job_for(7)
    refs = {k: {"path": str(tmp_path / k), "sha256": "a" * 64} for k in REQUIRED}
    old = replace(old, assets={**old.assets, "jump_bindings": refs})
    mean, critic = assembly.build_actor(old), assembly.build_critic(old)
    mean.log_std.data.fill_(-2.5)
    ppo = SimpleNamespace(
        actor=mean,
        critic=critic,
        optimizer=torch.optim.Adam(
            [{"params": mean.parameters()}, {"params": critic.parameters()}]
        ),
    )
    src_id = {"commit": "fixture-v7"}

    def make_checkpoint(update):
        state = assembly.capture_full(ppo, counters={"updates": update}, source_identity=src_id)
        state.update(
            update=update,
            run_identity=str(run),
            logical_run_id="v7-ledger",
            relay_binding=learner_binding(old),
            action_version=old.action.version,
            interface_version=old.model.interface,
            critic_privileged_version=old.model.critic_privileged_version,
            output_contract=relay.contract(old),
            training_rng={"fixture_not_restorable": True},
            runtime_state=dict(
                version=relay.EXECUTION, course=dict(version=relay.HEIGHT_COURSE, level=1)
            ),
        )
        return save_full(run / f"checkpoints/model_update_{update}.pt", state)

    u400 = make_checkpoint(400)
    u1000 = make_checkpoint(1000)
    write_json(
        run / "run.json",
        dict(
            run_id=run.name, logical_run_id="v7-ledger", source=src_id, config=old.as_run_record()
        ),
    )
    return run, u400, u1000, mean, refs


class WholeLearningStateOnly(IsaacRelay):
    def __init__(self, job):
        self.course = relay_height.WholeHeightCourseWindow()
        self.rng = np.random.default_rng(job.runtime.seed)
        self._frame_bank = MotionFrameBank(4, 7)
        self._frame_bank.append(SimpleNamespace(level=0))

    def observations(self):
        return TensorDict(
            dict(
                student_actor=torch.zeros(2, 115),
                student_critic=torch.zeros(2, 694),
                recovery_actor_valid=torch.ones(2, 1, dtype=torch.bool),
            ),
            batch_size=[2],
        )

    def initialize_from_training_state(self, state):
        raise AssertionError("actor_only must not restore v7 execution state")


def test_v8_adapter_initializes_from_v7_u400_and_resumes_own_full_state(v7_predecessor, tmp_path):
    _, u400, _, old, refs = v7_predecessor
    new_refs = {
        **refs,
        "motion_actor": {"path": str(tmp_path / "u2900.pt"), "sha256": "b" * 64},
        "motion_export": {"path": str(tmp_path / "u2900.json"), "sha256": "c" * 64},
        "motion_gate": {"path": str(tmp_path / "gate_v2.json"), "sha256": "d" * 64},
        "motion_gate_evidence": {"path": str(tmp_path / "verify.json"), "sha256": "e" * 64},
    }
    base = job_for(8)
    job = replace(
        base,
        runtime=replace(base.runtime, device="cpu", envs=2),
        storage=replace(base.storage, background_checkpoints=False),
        initialization=InitializationConfig("actor_only", u400, file_sha256(u400)),
        assets={**base.assets, "jump_bindings": new_refs},
    )
    context = SimpleNamespace(
        job=job,
        run_dir=tmp_path / "v8",
        updates_used=0,
        total_updates_before=lambda _: 0,
        curriculum_state=dict,
        source_identity={},
        restore_runtime_state=lambda _: None,
    )
    backend = SimpleNamespace(make_env=WholeLearningStateOnly)
    start = GenericPPOAdapter(backend)
    start.build(context, "formal", None)
    ppo = start.ppo
    a = torch.randn(4, 115)
    a[:, -2] = torch.tensor([0.0, 0.2, 0.5, 0.79])
    a[:, -1] = a[:, -2] / 0.8
    b = a.clone()
    b[:, -1] = b[:, -2] / 0.85
    torch.testing.assert_close(ppo.actor.mean(b), old.mean(a), rtol=1e-5, atol=2e-6)
    assert ppo.critic.input_dim == 694 and not ppo.optimizer.state
    assert start.env.course.level == 0 and not start.env.course.force_full_catch

    for group in ppo.optimizer.param_groups:
        group["params"][0].grad = torch.ones_like(group["params"][0])
    ppo.optimizer.step()
    start.env.course.level = start.env.course.hard_level
    start.env.course.force_full_catch = True
    start.env.rng.random()
    captured = start.capture(context, {"updates": 1})
    captured["run_identity"] = str(context.run_dir)
    saved = load_source(save_full(context.run_dir / "checkpoints/model_update_1.pt", captured))
    context.updates_used = 1
    again = GenericPPOAdapter(backend)
    again.build(context, "formal", saved)
    torch.testing.assert_close(again.ppo.actor.mean(b), ppo.actor.mean(b))
    assert [x["step"].item() for x in again.ppo.optimizer.state.values()] == [1, 1]
    assert (
        again.env.course.force_full_catch and again.env.runtime_state() == start.env.runtime_state()
    )
    assert not again.env._frame_bank.frames and torch.equal(torch.get_rng_state(), captured["rng"])


def test_v8_lineage_separates_v7_failed_debit_latest_save_and_u400_seed(v7_predecessor, tmp_path):
    run, u400, u1000, _, refs = v7_predecessor
    new_refs = {
        **refs,
        "motion_actor": {"path": str(tmp_path / "u2900.pt"), "sha256": "b" * 64},
        "motion_export": {"path": str(tmp_path / "u2900.json"), "sha256": "c" * 64},
        "motion_gate": {"path": str(tmp_path / "gate_v2.json"), "sha256": "d" * 64},
    }
    base = job_for(8)
    job = replace(
        base,
        limits=replace(base.limits, formal_updates=8177),
        initialization=InitializationConfig("actor_only", u400, file_sha256(u400)),
        assets={**base.assets, "jump_bindings": new_refs},
    )

    def ref(p):
        return dict(path=str(p), sha256=file_sha256(p))

    state = write_json(
        run / "state.json",
        dict(
            run_id=run.name,
            status="FAILED",
            failure="RuntimeError('Jump relay got a nonfinite plant state')",
            updates_used=1049,
            latest_model=dict(checkpoint=str(u1000), sha256=file_sha256(u1000), update=1000),
        ),
    )
    prior = dict(
        run_id=run.name,
        checkpoint=ref(u1000),
        checkpoint_update=1000,
        uncheckpointed_updates=49,
        run=ref(run / "run.json"),
        state=ref(state),
        total_PPO_updates=9226,
        used_PPO_updates=1049,
    )
    grant = dict(
        prior_allocation=prior,
        actor_initialization=ref(u400),
        legacy_not_a_resume_source=True,
        total_PPO_updates=8177,
        chain_wall_s=None,
    )

    def bind(status, *, override_prior=None, override_refs=None):
        p = {**prior, **(override_prior or {})}
        p["budget"] = ref(
            write_json(
                run / "budget.json",
                dict(
                    used={"formal": 1049, "smoke": 0},
                    limits={"formal": 9226, "smoke": 0},
                    attempts={"run": {"status": status}},
                ),
            )
        )
        auth = ref(write_json(tmp_path / "authorization.json", {**grant, "prior_allocation": p}))
        return replace(
            job,
            assets={
                **job.assets,
                "jump_bindings": override_refs or new_refs,
                "relay_authorization": auth,
                "jump_isaac": {"resource_policy": {"authorization": auth}},
            },
        )

    ready = bind("FAILED")
    validate_whole_height_source(ready, allocation(ready), load_actor_source(u400))
    with pytest.raises(ValueError, match="unsettled"):
        allocation(bind("RUNNING"))
    with pytest.raises(ValueError, match="v7 lineage"):
        bad = bind("FAILED", override_prior={"uncheckpointed_updates": 0})
        validate_whole_height_source(bad, allocation(bad), load_actor_source(u400))
    with pytest.raises(ValueError, match="v7 lineage"):
        bad_v4 = bind(
            "FAILED",
            override_refs={**new_refs, "V4": {"path": str(tmp_path / "V4"), "sha256": "9" * 64}},
        )
        validate_whole_height_source(bad_v4, allocation(bad_v4), load_actor_source(u400))
