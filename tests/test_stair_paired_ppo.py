import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.skipif(importlib.util.find_spec("rsl_rl") is None, reason="PPO runtime not installed")
@pytest.mark.parametrize("isolate", [False, True])
def test_one_physical_stream_updates_distinct_ppo_using_only_adopted_actions(tmp_path, isolate):
    import torch
    from tensordict import TensorDict

    from native_stand.artifacts.metrics import MetricsWriter
    from native_stand.experiments.config import load_job_config
    from native_stand.learning.ppo import assembly
    from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
    from native_stand.learning.ppo.paired import PairedCoverageError, PairedRollout
    from native_stand.learning.ppo.performance import Measurement

    torch.manual_seed(422)
    job = load_job_config(
        Path(__file__).resolve().parents[1] / "configs/jobs/stair020_firmware_relay_prepared.json"
    )
    job = replace(
        job,
        runtime=replace(job.runtime, envs=4, steps_per_env=4),
        model=replace(job.model, actor_hidden_dims=(8,), critic_hidden_dims=(8,)),
        ppo=replace(job.ppo, epochs=1, minibatches=1),
    )

    class SharedFixture:
        num_envs = 4
        steps = 0

        def paired_observations(self):
            return {
                k: TensorDict(
                    {
                        ACTOR_KEY: torch.full((4, job.model.actor_input), float(i + self.steps)),
                        CRITIC_KEY: torch.full((4, job.model.critic_input), 0.1 * self.steps),
                        CONTROL_KEY: torch.ones(4, 1, dtype=torch.bool),
                    },
                    batch_size=[4],
                )
                for i, k in enumerate(("motion", "stair"))
            }

        def step_pair(self, actions):
            self.steps += 1
            masks = {
                "motion": [True, False, False, False],
                "stair": [False, False, self.steps > 4, False],
            }
            result = {
                "dones": torch.zeros(4, dtype=torch.bool),
                **{
                    k: {"adopted": torch.tensor(masks[k]), "reward": actions[k][:, 0] * self.steps}
                    for k in actions
                },
            }
            if isolate:
                suspect = torch.zeros(4, dtype=torch.bool)
                if self.steps == 2:
                    suspect[0] = True
                if self.steps == 6:
                    suspect[2] = True
                result["invalid_transition"] = suspect
            return result

    env = SharedFixture()
    ppo = {
        k: assembly.assemble_ppo(
            assembly.build_actor(job), assembly.build_critic(job), obs, job, device="cpu"
        )
        for k, obs in env.paired_observations().items()
    }
    seen = {}
    weights = {k: p.actor.mlp[-1].weight.detach().clone() for k, p in ppo.items()}
    for k, p in ppo.items():
        p.critic_control_only = True
        original = p.update

        def audited(original=original, p=p, k=k):
            mask = p.storage.observations[CONTROL_KEY].squeeze(-1)
            sampled = p.storage.actions[mask]
            actor_inputs = p.storage.observations[ACTOR_KEY][mask]
            torch.testing.assert_close(
                p.actor.log_prob(actor_inputs, sampled),
                p.storage.actions_log_prob[mask].reshape(-1),
                atol=1e-5,
                rtol=1e-5,
            )
            if isolate:
                row = 0 if k == "motion" else 2
                assert not mask[1, row]
                assert p.storage.dones[1, row, 0]
                torch.testing.assert_close(p.storage.returns[1, row], p.storage.values[1, row])
            seen[k] = mask.clone()
            return original()

        p.update = audited
    pair = PairedRollout(ppo, steps=4, max_windows=2, measurement=Measurement(False, "cpu"))
    result = pair.update(env, stop_requested=lambda: False)
    assert pair.optimization_started
    assert pair.completed == ["motion", "stair"]
    assert result["shared_physical_transitions"] == 32
    assert result["learners"]["motion"]["rollout_window"] == 1
    assert result["learners"]["stair"]["rollout_window"] == 2
    assert seen["motion"].sum(0).tolist() == [4 - isolate, 0, 0, 0]
    assert seen["stair"].sum(0).tolist() == [0, 0, 4 - isolate, 0]
    for key, learner in ppo.items():
        assert result["learners"][key]["actor_optimizer_steps"] == 1
        assert result["learners"][key]["critic_optimizer_steps"] == 1
        assert not torch.equal(learner.actor.mlp[-1].weight, weights[key])
    metrics = {"policies": result["learners"], "physical_transitions": 32}
    output = tmp_path / "metrics.jsonl"
    writer = MetricsWriter(output, every_updates=1, tensorboard=False)
    assert writer.write({"update": 1, "stair_paired_rollout": metrics})
    from native_stand.artifacts.io import read_jsonl

    assert read_jsonl(output)[0]["stair_paired_rollout"] == metrics

    # The same real storage must not keep a partial batch or change either
    # optimizer if the next paired rollout has no eligible Stair transitions.
    command = env.step_pair
    env.step_pair = lambda actions: {
        **(result := command(actions)),
        "stair": {**result["stair"], "adopted": torch.zeros(4, dtype=torch.bool)},
    }
    before = {k: p.actor.mlp[-1].weight.detach().clone() for k, p in ppo.items()}
    with pytest.raises(PairedCoverageError) as failed:
        pair.update(env, stop_requested=lambda: False)
    assert failed.value.detail["last_window_adopted"] == {"stair": 0}
    assert pair.completed == [] and not pair.optimization_started
    assert all(
        p.storage.step == 0 and torch.equal(p.actor.mlp[-1].weight, before[k])
        for k, p in ppo.items()
    )


@pytest.mark.parametrize("optimization_started", [False, True])
def test_shared_step_fault_preserves_only_finished_paired_state(
    tmp_path, monkeypatch, optimization_started
):
    from types import SimpleNamespace as NS

    import torch

    from native_stand.artifacts.checkpoint import load_source
    from native_stand.artifacts.io import read_json
    from native_stand.experiments import worker
    from native_stand.experiments.budget import Budget
    from native_stand.experiments.config import load_job_config
    from native_stand.experiments.owner import create_run
    from native_stand.experiments.state import RunStateStore
    from native_stand.simulation.driver import run_stage
    from native_stand.simulation.isaac.stair_skill import StairStepFault
    from native_stand.simulation.isaac.stair_training import StairAdapter
    from native_stand.tasks.stair import firmware_relay as relay

    job = load_job_config(Path(__file__).parent / "fixtures/cpu_motion_job.json")
    job = replace(
        job,
        task="stair",
        assets={relay.RUNTIME: {"paired": relay.paired_recipe(relay.PAIRED_FLAT_DETECTION)}},
        limits=replace(job.limits, smoke_updates=0, formal_updates=4),
        storage=replace(job.storage, checkpoint_every_updates=50, milestones=()),
    )
    run = create_run(job, runs_root=tmp_path, run_id="paired_fault")
    Budget.create(run / "budget.json", smoke_updates=0, formal_updates=4)
    store = RunStateStore(run)
    store.create(run_id=run.name, owner={"pid": 0}, stage="formal")
    partial = {name: [] for name in ("motion", "stair")}

    class Adapter(StairAdapter):
        def build(self, context, *args):
            self.env = NS(paired=True, skill=NS(isolated_faults=[]))
            self.weight = torch.zeros(1)
            self.pair = NS(
                learners={name: NS(storage=rows) for name, rows in partial.items()},
                completed=[],
                update=self.fake_pair_update,
            )

        def fake_pair_update(self, env, *, stop_requested):
            if self.pair_update_number == 3:
                self.pair.completed = []
                self.pair.optimization_started = optimization_started
                for rows in partial.values():
                    rows.append("uncommitted rollout")
                raise StairStepFault("step safety: runtime fault", {"rows": [0]})
            self.pair.completed = list(partial)
            self.weight.add_(1)
            return {"actor_steps": 2, "reward_mean": 1.0}

        def after_update(self, context, index, metrics):
            pass

        def after_save(self, context, reference):
            # A fault save cannot rebuild the failed physics scene.
            assert reference["update"] == 1

        def capture(self, context, counters):
            assert not any(partial.values())
            state = dict(
                actor={"w": self.weight},
                critic={"w": self.weight},
                optimizer={"w": self.weight},
                std=torch.ones(1),
                rng=torch.get_rng_state(),
                counters=counters,
            )
            return {**state, "paired_motion": state}

        def close(self):
            pass

    adapter = Adapter(NS())
    monkeypatch.setattr(worker, "build_task", lambda _: None)
    monkeypatch.setattr(worker.dispatch, "execution_service", lambda _: {"service": "generic"})
    monkeypatch.setattr(
        worker, "_execute_stage", lambda ctx, stage, src: run_stage(ctx, adapter, stage=stage)
    )
    assert worker.main(["--run-dir", str(run)]) != 0
    state = store.read()
    assert state["status"] == "FAILED" and state["updates_used"] == 2, state["failure"]
    book = read_json(run / "budget.json")
    assert book["ppo_learner_updates"] == {"motion": 2, "stair": 2}
    attempt = book["attempts"][state["attempt_id"]]
    fault = read_json(Path(attempt["output_dir"]) / "runtime_fault_detail.json")
    assert fault["rows"] == [0] and fault["update_before_fault"] == 2
    update = 1 if optimization_started else 2
    last = state["latest_model"]
    assert last["update"] == update
    saved = load_source(last["checkpoint"]).payload
    assert saved["actor"]["w"].item() == saved["paired_motion"]["actor"]["w"].item() == update


def test_frozen_approach_outcomes_do_not_unlock_the_live_course():
    import torch

    from native_stand.tasks.stair.firmware_relay import FIELDS, RelayEpisode, motion_reward

    score = RelayEpisode(2, "cpu", 0)
    score.hit[:, 0] = True
    score.matched_detection[:, 0] = True
    score.adopted[:, 0] = True
    score.raised[1] = True
    score.record(
        done=torch.ones(2, dtype=torch.bool),
        unsafe=torch.zeros(2, dtype=torch.bool),
        flat=torch.zeros(2, dtype=torch.bool),
        frozen=torch.tensor([False, True]),
    )
    live, frozen = (
        dict(zip(FIELDS, fn()[0], strict=True))
        for fn in (score.drain_counts, score.drain_frozen_counts)
    )
    assert (live["impact"], live["motion_return_and_raise"]) == (1, 0)
    assert (frozen["impact"], frozen["motion_return_and_raise"]) == (1, 1)
    command = torch.tensor([[2.0, 0.0, 0.40], [2.0, 0.0, 0.40]])
    density = motion_reward(
        command=command,
        height=command[:, 2],
        vx=torch.tensor([2.0, 1.0]),
        yaw=command[:, 1],
        angles=torch.zeros(2, 2),
        tilt_speed=torch.zeros(2),
        load=torch.full((2, 2), 90.0),
        weight=torch.full((2,), 190.0),
        legs=torch.zeros(2, 4),
        flat=torch.tensor([False, False]),
        tracking_cost=True,
    )
    assert density[0].item() == pytest.approx(0.0, abs=1e-6)
    assert density[1] < density[0]


def test_c_detection_ends_only_the_failed_matched_flat_control():
    from types import SimpleNamespace as NS

    import torch

    from native_stand.simulation.isaac.stair_relay_skill import FirmwareStairSkill
    from native_stand.simulation.isaac.stair_skill import StairStepFault
    from native_stand.tasks.stair.firmware_relay import FIELDS, RelayEpisode

    # Live flat, frozen flat, clean flat, true riser, rehearsal.
    skill = FirmwareStairSkill.__new__(FirmwareStairSkill)
    skill.lesson = RelayEpisode(5, "cpu", 0)
    zeros = torch.zeros(5, dtype=torch.bool)
    skill.flat = torch.tensor([True, True, True, False, True])
    skill.rehearsal = torch.tensor([False, False, False, False, True])
    skill.frozen_approach = torch.tensor([False, True, False, False, False])
    skill.motion_receiver = zeros.clone()
    skill.gate = NS(return_ms=torch.full((5,), -1))
    skill.fixed_every = 4
    skill.end_flat_at_detection = True
    skill.flat_fault_rule = None
    skill.invalid_step = zeros.clone()
    skill.bad_native_status = zeros.clone()
    skill.raised = zeros.clone()
    skill.stopped = zeros.clone()
    skill.actual_motion = zeros.clone()
    skill.actual_sample = zeros.clone()
    skill.frozen_sample = skill.frozen_approach.clone()
    skill.relay_sample_counts = torch.zeros(4, dtype=torch.long)
    skill.motion_segment_done = zeros.clone()
    skill.motion_handoff_credit = zeros.float()
    skill.progress = NS(reward=zeros.float())
    skill._score_motion = lambda unsafe, success: None

    skill.lesson.hit[3, 0] = True
    skill._record_c_action(torch.tensor([True, True, False, True, True]), zeros)
    assert skill.motion_handoff_credit.tolist() == [-0.5, 0.0, 0.0, 0.0, 0.0]
    skill._record_c_action(zeros, torch.tensor([False, False, False, True, False]))
    assert skill.motion_handoff_credit.tolist() == [-0.5, 0.0, 0.0, 0.5, 0.0]

    ended, passed = skill._terminal_and_next_motion(zeros, (("runtime fault", zeros),))
    assert ended.tolist() == [True, True, False, False, False]
    assert not passed.any() and not skill.invalid_step.any()
    live = dict(zip(FIELDS, skill.lesson.drain_counts()[0], strict=True))
    frozen = dict(zip(FIELDS, skill.lesson.drain_frozen_counts()[0], strict=True))
    for report in (live, frozen):
        assert report["ended"] == report["flat_false_detection"] == report["flat_ended"] == 1
        assert report["impact"] == report["motion_return_and_raise"] == 0
    # A simultaneous 5 mm violation must still fail before any normal reset.
    with pytest.raises(StairStepFault, match="runtime fault"):
        skill._terminal_and_next_motion(zeros, (("runtime fault", ended),))


def test_matched_flat_repair_receipt_rejects_other_housekeeping_faults():
    from native_stand.simulation.isaac.stair_relay_admission import (
        _validate_matched_flat_guide_receipt,
    )
    from native_stand.tasks.stair import firmware_relay as relay

    runtime = {"paired": relay.paired_recipe(relay.PAIRED_REHEARSAL_PLANE)}
    receipt = {
        "rows": [1561],
        "stair_age_s": [0.195],
        "severe_penetration_m": 0.005,
        "geometry": {"gaps_m": [[-0.00625, -0.00526, -0.000002]]},
        "colliders": [
            {"body": "guide_wheel_lower_left_01", "type": "Cylinder"},
            {"body": "guide_wheel_lower_left_02", "type": "Cylinder"},
            {"body": "left_wheel", "type": "Cylinder"},
        ],
    }
    _validate_matched_flat_guide_receipt(receipt, 2048, runtime)
    with pytest.raises(ValueError, match="matched-flat"):
        _validate_matched_flat_guide_receipt({**receipt, "rows": [2016]}, 2048, runtime)
    with pytest.raises(ValueError, match="actual Stair control"):
        _validate_matched_flat_guide_receipt({**receipt, "stair_age_s": [0]}, 2048, runtime)
    receipt["geometry"]["gaps_m"][0][2] = -0.0051
    with pytest.raises(ValueError, match="guide-wheel"):
        _validate_matched_flat_guide_receipt(receipt, 2048, runtime)


def test_flat_spin_isolation_keeps_geometry_and_other_safety_limits():
    import torch

    from native_stand.simulation.isaac.stair_row_safety import isolated_flat_spin_candidate
    from native_stand.tasks.stair import firmware_relay as relay

    gaps = torch.tensor(
        [
            [-0.005045, 0.0, 0.035],  # Single unloaded main wheel, exact fault shape.
            [-0.005045, 0.0, 0.035],  # Same gap, stair or other cohort.
            [-0.005045, 0.0, 0.035],  # Same gap, closure fault.
            [0.010, 0.0, -0.005045],  # Non-main-wheel collider.
            [-0.012, 0.0, 0.035],  # Deep penetration.
            [-0.005045, 0.0, 0.035],  # A loaded affected wheel.
            [-0.005045, -0.0052, 0.035],  # Both main wheels affected.
            [-0.004999, 0.0, 0.035],  # A legal gap is not a reset.
            [-0.005045, float("nan"), 0.035],
        ]
    )
    keep = torch.ones(len(gaps), dtype=torch.bool)
    cohort = keep.clone()
    cohort[1] = False
    other = ~keep
    other[2] = True
    loads = torch.zeros(len(gaps), 2)
    loads[5, 0] = 102.0
    result = isolated_flat_spin_candidate(
        gaps,
        torch.tensor([0, 1]),
        loads,
        in_scope=cohort,
        physical_fault=keep,
        other_fault=other,
        penetration_limit_m=0.005,
        config=relay.paired_recipe(relay.PAIRED_FLAT_GUARD)["flat_spin_projection_isolation"],
    )
    assert result.tolist() == [True, *([False] * (len(gaps) - 1))]


def test_paired_budget_preserves_completed_peer_after_interrupted_pair(tmp_path):
    from native_stand.artifacts.io import read_json
    from native_stand.experiments.budget import Budget, BudgetError

    target = tmp_path / "budget.json"
    book = Budget.create(target, smoke_updates=0, formal_updates=2)
    pair = ("motion", "stair")
    book.reserve("first", "formal", tmp_path / "first")
    book.charge("first", tmp_path / "first", updates=0, learners=("motion",))
    book.finalize("first", tmp_path / "first", "FAILED")
    assert book.used()["formal"] == 0
    assert book.learner_remaining("formal", pair) == 1
    book.reserve("retry", "formal", tmp_path / "retry")
    book.charge("retry", tmp_path / "retry", learners=pair)
    with pytest.raises(BudgetError, match="learner budget exhausted"):
        book.charge("retry", tmp_path / "retry", learners=pair)
    assert read_json(target)["ppo_learner_updates"] == {"motion": 2, "stair": 1}
    assert read_json(target)["attempts"]["retry"]["updates"] == 1
