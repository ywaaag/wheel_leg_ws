"""CPU consumers of the v7 relay handover, launch credit and Actor transfer."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from test_jump_relay import air_tick, packet
from test_jump_relay_history import history_job

from native_stand.artifacts.checkpoint import load_actor_source, load_source, save_full
from native_stand.artifacts.io import file_sha256, read_json, read_jsonl, write_json
from native_stand.artifacts.metrics import MetricsWriter
from native_stand.experiments.config import (
    ConfigError,
    InitializationConfig,
    job_from_record,
    load_job_config,
)
from native_stand.learning.ppo import assembly
from native_stand.simulation.dispatch import require_supported
from native_stand.simulation.engine import GenericPPOAdapter
from native_stand.simulation.jump_relay_backend import (
    REQUIRED,
    RelayAdapter,
    allocation,
    learner_binding,
    validate_height_source,
)
from native_stand.simulation.jump_relay_isaac import IsaacRelay, MotionFrameBank
from native_stand.simulation.relay_diagnostic import RelayNonfiniteFault, RelayNonfiniteTrace
from native_stand.tasks.jump import relay, relay_height

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize("source", ["physx_root_state", "motion_raw_mean"])
def test_relay_worker_keeps_the_first_nonfinite_packet(tmp_path, source):
    # The root error disappears before the policy boundary and a lower row
    # number fails later. A final read or a minimum row index would misdiagnose it.
    env = IsaacRelay.__new__(IsaacRelay)
    env._nonfinite_trace = RelayNonfiniteTrace()
    env.tuck_enabled, env.fast_tick = True, None
    env.sample_level, env.mode, env.approach_replayed = 3, "approach", True
    env.num_envs, env.substeps = 3, 0
    env.command_v = torch.zeros(3)
    env.control_fault = torch.zeros(3, dtype=torch.bool)
    env.failed = env.control_fault.clone()
    env.plant_fault = env.control_fault.clone()
    env.measurement = SimpleNamespace(section=lambda *_, **__: nullcontext(), count=lambda *_: None)
    drive = env.drive = SimpleNamespace(
        tick=600, fault=env.control_fault.clone(), pd_ok=~env.control_fault
    )
    scene = env.scene = SimpleNamespace(actual_ticks=100)
    armed = False

    def measured():
        root = torch.zeros(3, 13)
        if armed and source == "physx_root_state" and scene.actual_ticks == 112:
            root[2, 7] = torch.nan
        return dict(
            root=root,
            gravity=torch.zeros(3, 3),
            spring=torch.full((3, 2), 0.18),
            closure=torch.zeros(3, 4),
            clearance=torch.zeros(3, 2),
            restricted=torch.zeros(3, dtype=torch.bool),
        )

    def joint_state():
        q = torch.zeros(3, 6)
        if armed and source == "physx_root_state" and scene.actual_ticks == 115:
            q[0, 3] = torch.inf
        return q, torch.zeros_like(q)

    def drive_step(*_):
        drive.tick += 1
        return (torch.zeros(3, 6),) * 3

    def apply(*_):
        scene.actual_ticks += 1

    def submit(target, *, fault_mask):
        assert fault_mask is env.control_fault and torch.isfinite(target).all()

    env._binding_packet = joint_state
    env.sample = measured()
    drive.step_relay, drive.submit = drive_step, submit
    scene.measured, scene.apply_effort = measured, apply
    env._interval(torch.zeros(3, 6), 1700)
    assert (
        not env._nonfinite_trace.samples and not (tmp_path / "runtime_fault_detail.json").exists()
    )
    armed = True

    if source == "motion_raw_mean":
        raw = torch.zeros(3, 6)
        raw[1, 4] = -torch.inf
        env._motion_obs = lambda: (torch.zeros(3, 31), torch.zeros(3, 16))
        env.motion = SimpleNamespace(mean=lambda _: raw)
        env.motion_center, env.motion_scale = torch.zeros(3, 6), torch.ones(3, 6)
        target = env._motion_target()  # The decoder clamps the Inf, but the raw evidence survives.
    else:
        target = torch.zeros(3, 6)
    env.prepare_rollout = lambda: env._interval(target, 1710)
    adapter = RelayAdapter(backend=None)
    adapter.env = env
    adapter.job = load_job_config(
        Path(__file__).parents[1] / "configs/jobs/jump_relay_isaac_prepared.json"
    )
    with pytest.raises(RelayNonfiniteFault, match=source) as error:
        adapter.update_once(SimpleNamespace(updates_used=1049, output=tmp_path), 1050)
    receipt = read_json(tmp_path / "runtime_fault_detail.json")
    first = receipt["first"]
    assert receipt == dict(update_before_fault=1049, failure=str(error.value), **error.value.detail)
    assert receipt["approach_replayed"] and receipt["phase"] == "approach"
    assert receipt["detection_physics_tick"] == 120 and receipt["detection_control_tick"] == 620
    assert first["field"] == source
    example = first["examples"][0]
    if source == "physx_root_state":
        assert receipt["flagged_rows"] == 2
        assert (first["physics_tick"], first["control_tick"], example["row"]) == (112, 612, 2)
        assert example["nonfinite_columns"] == [7] and example["values"][7] == "nan"
    else:
        assert receipt["flagged_rows"] == 1
        assert (first["physics_tick"], first["control_tick"], example["row"]) == (110, 610, 1)
        assert example["nonfinite_columns"] == [4] and example["values"][4] == "-inf"


def height_job(ms=800):
    base = load_job_config(
        Path(__file__).parents[1] / "configs/jobs/jump_relay_height_v7_isaac_prepared.json"
    )
    return replace(
        base,
        runtime=replace(base.runtime, steps_per_env=ms // 10),
        assets={**base.assets, "jump_relay": {**base.assets["jump_relay"], "jump_ms": ms}},
    )


def test_height_plans_are_distinct_from_v6_and_require_integer_catch_windows():
    for ms in (800, 850):
        job = height_job(ms)
        require_supported(job, "train")
        schedule = relay.build_task(job).contract["schedule"]
        assert schedule["jump_ms"] == ms and schedule["training_reused_catch_ms"] == 750
        assert schedule["training_catch_ms"] == 1200 and job.model.critic_input == 687
    rule = job.assets["jump_relay"]
    for invalid in (
        {"reused_catch_ms": 750.0},
        {"reused_catch_stable_ms": 300.0},
        {"catch_ms": 1100},
    ):
        with pytest.raises(ValueError, match="catch windows"):
            relay.build_task(replace(job, assets={**job.assets, "jump_relay": {**rule, **invalid}}))


def test_formal_height_config_admits_actor_seed_and_preserves_run_contract(tmp_path):
    raw = read_json(height_job().config_path)
    raw["assets"].pop("preparation_only")
    raw["initialization"] = dict(mode="actor_only", checkpoint="v6/u400.pt", sha256="a" * 64)
    raw["limits"]["formal_updates"] = 9226
    path = write_json(tmp_path / "training.json", raw)
    job = load_job_config(path)
    assert job.initialization.checkpoint == tmp_path / "v6/u400.pt"
    contract = relay.build_task(job).contract
    frozen = job_from_record(
        read_json(write_json(tmp_path / "run_config.json", job.as_run_record()))
    )
    assert relay.build_task(frozen).contract == contract
    assert frozen.initialization == job.initialization
    assert frozen.limits.formal_updates == 9226
    raw["curriculum"]["version"] += "_unknown"
    with pytest.raises(ConfigError, match="actor_only只接入"):
        load_job_config(write_json(tmp_path / "wrong_course.json", raw))


@pytest.fixture
def predecessor(tmp_path):
    run = tmp_path / "paid-v6"
    old = history_job()
    refs = {k: {"path": str(tmp_path / k), "sha256": "a" * 64} for k in REQUIRED}
    old = replace(old, assets={**old.assets, "jump_bindings": refs})
    mean, critic = assembly.build_actor(old), assembly.build_critic(old)
    mean.log_std.data.fill_(-2.8)
    ppo = SimpleNamespace(
        actor=mean,
        critic=critic,
        optimizer=torch.optim.Adam(
            [{"params": mean.parameters()}, {"params": critic.parameters()}]
        ),
    )
    src_id = {"commit": "fixture-v6"}
    state = assembly.capture_full(ppo, counters={"updates": 400}, source_identity=src_id)
    state.update(
        update=400,
        run_identity=str(run),
        logical_run_id="v6-ledger",
        relay_binding=learner_binding(old),
        action_version=old.action.version,
        interface_version=old.model.interface,
        critic_privileged_version=old.model.critic_privileged_version,
        output_contract=relay.contract(old),
        # A transfer that attempts to restore the old RNG or environment would fail.
        training_rng={"fixture_not_restorable": True},
        runtime_state=dict(
            version=relay.EXECUTION, course=dict(version=relay.TEACHER_COURSE, level=2)
        ),
    )
    path = save_full(run / "checkpoints/model_update_400.pt", state)
    record = dict(
        run_id=run.name, logical_run_id="v6-ledger", source=src_id, config=old.as_run_record()
    )
    write_json(run / "run.json", record)
    return path, mean, refs


class LearningStateOnly(IsaacRelay):
    def __init__(self, job):
        self.course = relay_height.HeightCourseWindow()
        self.rng = np.random.default_rng(job.runtime.seed)
        self._frame_bank = MotionFrameBank(4, 7)
        self._frame_bank.append(SimpleNamespace(level=0))

    def observations(self):
        return TensorDict(
            dict(
                student_actor=torch.zeros(2, 115),
                student_critic=torch.zeros(2, 687),
                recovery_actor_valid=torch.ones(2, 1, dtype=torch.bool),
            ),
            batch_size=[2],
        )

    def initialize_from_training_state(self, state):
        raise AssertionError("actor_only must not restore v6 execution state")


def test_complete_v6_seed_copies_only_the_mean_and_v7_resume_restores_its_own_state(
    predecessor, tmp_path
):
    path, old, refs = predecessor
    job = height_job(850)
    job = replace(
        job,
        runtime=replace(job.runtime, device="cpu", envs=2),
        storage=replace(job.storage, background_checkpoints=False),
        initialization=InitializationConfig("actor_only", path, file_sha256(path)),
        assets={**job.assets, "jump_bindings": refs},
    )
    context = SimpleNamespace(
        job=job,
        run_dir=tmp_path / "v7",
        updates_used=0,
        total_updates_before=lambda _: 0,
        curriculum_state=dict,
        source_identity={},
        restore_runtime_state=lambda _: None,
    )
    backend = SimpleNamespace(make_env=LearningStateOnly)
    start = GenericPPOAdapter(backend)
    start.build(context, "formal", None)
    ppo = start.ppo
    a = torch.randn(4, 115)
    a[:, -2] = torch.tensor([0.0, 0.2, 0.4, 0.69])
    a[:, -1] = a[:, -2] / 0.7
    b = a.clone()
    b[:, -1] = b[:, -2] / 0.85
    torch.testing.assert_close(ppo.actor.mean(b), old.mean(a), rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(
        ppo.actor.log_std.exp() * torch.tensor([1.5, 1.5, 80.0] * 2),
        torch.tensor([0.14, 0.14, 4.5] * 2),
    )
    assert ppo.critic.input_dim == 687 and not ppo.optimizer.state and start.env.course.level == 0

    # Populate both Adam groups with fixture gradients and exercise the actual
    # serializer and common same-run resume, without an environment rollout.
    for group in ppo.optimizer.param_groups:
        group["params"][0].grad = torch.ones_like(group["params"][0])
    ppo.optimizer.step()
    start.env.course.level, start.env.course.cohorts = 1, 2
    start.env.rng.random()
    captured = start.capture(context, {"updates": 1})
    captured["run_identity"] = str(context.run_dir)
    saved = load_source(save_full(context.run_dir / "checkpoints/model_update_1.pt", captured))
    context.updates_used = 1
    again = GenericPPOAdapter(backend)
    again.build(context, "formal", saved)
    torch.testing.assert_close(again.ppo.actor.mean(b), ppo.actor.mean(b))
    torch.testing.assert_close(again.ppo.actor.log_std, ppo.actor.log_std)
    assert [x["step"].item() for x in again.ppo.optimizer.state.values()] == [1, 1]
    assert again.env.runtime_state() == start.env.runtime_state()
    assert not again.env._frame_bank.frames and torch.equal(torch.get_rng_state(), captured["rng"])


def test_v7_budget_is_derived_from_the_stopped_run_not_the_u400_seed(predecessor, tmp_path):
    path, _, refs = predecessor
    run = path.parent.parent
    base = height_job()
    job = replace(
        base,
        limits=replace(base.limits, formal_updates=9239),
        initialization=InitializationConfig("actor_only", path, file_sha256(path)),
        assets={**base.assets, "jump_bindings": refs},
    )

    def ref(p):
        return dict(path=str(p), sha256=file_sha256(p))

    state = write_json(
        run / "state.json",
        dict(
            run_id=run.name,
            status="STOPPED_BOUNDED",
            failure=None,
            updates_used=452,
            latest_model={"update": 452},
        ),
    )
    prior = dict(
        run_id=run.name,
        checkpoint=ref(path),
        run=ref(run / "run.json"),
        state=ref(state),
        total_PPO_updates=9691,
        used_PPO_updates=452,
    )
    grant = dict(
        prior_allocation=prior,
        actor_initialization=ref(path),
        legacy_not_a_resume_source=True,
        total_PPO_updates=9239,
        chain_wall_s=None,
    )

    def bind(status):
        prior["budget"] = ref(
            write_json(
                run / "budget.json",
                dict(
                    used={"formal": 452, "smoke": 0},
                    limits={"formal": 9691, "smoke": 0},
                    attempts={"run": {"status": status}},
                ),
            )
        )
        auth = ref(write_json(tmp_path / "authorization.json", grant))
        return replace(
            job,
            assets={
                **job.assets,
                "relay_authorization": auth,
                "jump_isaac": {"resource_policy": {"authorization": auth}},
            },
        )

    ready = bind("EXITED")
    validate_height_source(ready, allocation(ready), load_actor_source(path))
    with pytest.raises(ValueError, match="unsettled"):
        allocation(bind("RUNNING"))


def test_launch_credit_requires_real_bilateral_support_and_fresh_extension():
    ref = torch.ones(1)
    p = relay_height.LaunchProgress(ref)
    q = packet(contact=True)
    q["spring"] = torch.tensor([[0.187, 0.189]])
    p.start(q)
    crouch = {**q, "length": torch.tensor([[0.26, 0.26]]), "spring": torch.tensor([[0.155, 0.156]])}
    moved = {**q, "length": torch.tensor([[0.28, 0.282]])}
    motor = torch.tensor([[40.0, -20.0, 40.0, -20.0]])
    dq = torch.tensor([[4.0, -2.0, 4.0, -2.0]])
    valid = ref.bool()
    for invalid in (
        {**crouch, "normal": torch.zeros(1, 2)},
        {**crouch, "normal": torch.tensor([[20.0, 0.0]])},
        {**crouch, "guide_contact": valid},
    ):
        p.tick(invalid, moved, valid, motor, dq)
    assert not p.supported_work.any() and not p.spring_compression().any()
    p.tick(q, crouch, valid, motor, dq)
    p.tick(crouch, moved, valid, motor, dq)
    torch.testing.assert_close(p.spring_compression(), torch.tensor([[0.032, 0.033]]))
    torch.testing.assert_close(p.work, torch.tensor([[0.2, 0.2]]))
    p.tick(moved, moved, valid, motor, torch.zeros_like(dq))  # stall at the limit
    p.tick(moved, crouch, valid, motor, dq)
    p.tick(crouch, moved, valid, motor, dq)
    torch.testing.assert_close(p.work, torch.tensor([[0.2, 0.2]]))
    torch.testing.assert_close(p.supported_work, torch.tensor([[0.8, 0.8]]))
    assert p.memory(ref).shape == (1, 11)


def test_late_takeoff_keeps_launch_reward_gated_and_failure_negative_at_850ms():
    v = torch.zeros(1)
    ok = ~v.bool()
    a = relay.AirProgress(v, tuck_course=True, extended_tuck=True, teacher=True, high=True)
    late_push = air_tick(a, packet(contact=True, vz=1.0), 410, 850, ok, v, v)
    assert late_push.item() == pytest.approx(0.5)
    for ms in range(411, 431):
        out = air_tick(a, packet(contact=False, h=0.05, vz=2.2), ms, 850, ok, v, v)
    assert a.takeoff_ms.item() == 411 and out.item() > 0
    assert a.departure_vz.item() == pytest.approx(2.2)
    p = relay_height.LaunchProgress(v)
    p.work.fill_(30.0)
    p.capacity.fill_(30.0)
    a.rise.fill_(0.12)
    small = a.terminal_reward(ok, v + 20, launch=p)
    a.rise.fill_(0.18)
    tall = a.terminal_reward(ok, v + 20, launch=p)
    torch.testing.assert_close(tall - small, v + 0.06 * (110 + 160))
    assert a.terminal_reward(~ok, v + 20, launch=p).item() == -20.0
    max_cost = 0.85 * relay.PROCESS_COST_RATE_BOUND * relay.process_time_scale(850, True)
    assert max_cost == pytest.approx(9.31)
    assert 4 + max_cost < 20 * height_job(850).ppo.gamma ** 84


@pytest.mark.parametrize("reused", [False, True])
def test_motion_window_scores_real_landing_and_publishes_paired_misses(reused, tmp_path):
    # Rows: brief wobble in the short window, fails after the short threshold,
    # tall catch with poor jump form, and touchdown too late for either window.
    n = 4
    env = IsaacRelay.__new__(IsaacRelay)
    env.fast_tick = None
    env.height_enabled = env.tuck_enabled = True
    env.drive = SimpleNamespace(jump_owned=True, adopted=torch.zeros(n, 6))
    env.anchor = torch.zeros_like(env.drive.adopted)
    env.command_v = torch.tensor([0.0, 1.0, 2.0, 2.0])
    env.trigger_speed = env.command_v.clone()
    env.speed_band = env.command_v.long()
    env.eligible = torch.ones(n, dtype=torch.bool)
    env.failed = env.plant_fault = torch.zeros_like(env.eligible)
    env.air = air = relay.AirProgress(
        env.command_v, tuck_course=True, extended_tuck=True, teacher=True, high=True
    )
    env.launch = relay_height.LaunchProgress(env.command_v)
    env.launch.spring_initial[2:, :].fill_(0.185)
    env.launch.spring_min[2:, :].fill_(0.165)
    env.launch.supported_work[2:, :].fill_(4.0)
    air.taken.fill_(True)
    air.rise[:] = torch.tensor([0.16, 0.09, 0.16, 0.18])
    air.form_ticks.fill_(801)
    air.form_peak[2, 0] = 0.04  # a tall, tucked catch still fails the shape gate
    air.tuck_ready[:] = torch.tensor([True, True, True, True])
    env.course = relay_height.HeightCourseWindow()
    env.sample = {k: x.expand(n, *x.shape[1:]).clone() for k, x in packet(contact=True).items()}
    env.jump_ms, env.catch_ms, env.approach_ms = 800, 1200, 1750
    env.sample_level, env.approach_replayed, env.rolling_start = 0, reused, False
    env.start_rule = {"version": "measured_motion_frame_bank_v2"}
    env._start_frame = SimpleNamespace(approach_ms=1750)
    env._start_frame_uses = int(reused)
    env.catch = relay_height.DualCatch(
        env.command_v, height_job().assets["jump_relay"], reused=reused
    )
    env.catch_window_ms = env.catch.selected.end_ms
    env.measurement = SimpleNamespace(section=lambda _: nullcontext())
    env._motion_target = lambda: env.anchor

    def interval(_, ms, *, catching):
        assert catching and not env.drive.jump_owned
        for t in range(ms + 1, ms + 11):
            m = env.sample
            m["tilt"][0, 0] = 0.15 if t <= 410 or 530 <= t < 550 else 0.0
            m["tilt"][1, 0] = 0.15 if t >= 900 else 0.0
            m["normal"][3].fill_(0.0 if t < 500 else 20.0)
            air.track_landing(m, 800 + t, env.eligible)
            env.catch.tick(m, t, env.command_v, env.command_v, None, env.eligible & air.landed)

    env._interval = interval
    handoff, success = env._motion_return()
    env.episode_return = torch.where(success, 30.0, -20.0)
    env._record_outcomes(handoff, success)
    row = env.last
    assert row["catch_ms"] == row["catch_executed_ms"] == (750 if reused else 1200)
    assert success.tolist() == (
        [False, True, True, False] if reused else [True, False, True, False]
    )
    assert row["rates"]["high_jump_short_missed_rate"] == (None if reused else 1 / 2)
    assert row["counts"]["short_shadow_false_positive"] == int(not reused)
    assert row["means"]["speed_2mps_spring_compression_m"] == pytest.approx(0.020)
    assert row["means"]["speed_2mps_supported_positive_work_J"] == 8.0
    assert row["means"]["speed_2mps_first_touchdown_ms"] == 1050.5
    assert row["speed_bands"][2]["height_anchor_caught_tuck_at_target"] == 0
    assert env.course.cohorts == int(not reused)
    writer = MetricsWriter(tmp_path / "metrics.jsonl", every_updates=1, tensorboard=False)
    board = {}
    writer._board = SimpleNamespace(add_scalar=lambda k, value, step: board.update({k: value}))
    writer.write(dict(update=1, jump_relay=row))
    assert read_jsonl(writer.path)[0]["jump_relay"] == row
    assert board["jump_relay/means/speed_2mps_supported_positive_work_J"] == 8.0
    assert ("jump_relay/rates/high_jump_short_missed_rate" in board) is not reused


def test_height_and_tuck_must_pass_at_each_speed_before_heavy_dr():
    course = relay_height.HeightCourseWindow()
    entries = dict(
        height_anchor_attempted=200,
        height_anchor_caught=190,
        height_anchor_caught_tuck_at_target=65,
        height_anchor_expected_entry=160,
    )
    good = [entries.get(name, 0) for name in course.fields]
    few = good.copy()
    few[course.fields.index("height_anchor_caught_tuck_at_target")] = 59
    for _ in range(8):
        course.record([good, good, few])
    assert course.target_m == 0.12 and not course.qualified_windows
    for target in (0.12, 0.15, 0.18):
        assert course.target_m == target and course.level < course.hard_level
        for _ in range(8):
            course.record([good] * 3)
    assert course.level == course.hard_level
