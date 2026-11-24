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
    assert pair.completed == []
    assert all(
        p.storage.step == 0 and torch.equal(p.actor.mlp[-1].weight, before[k])
        for k, p in ppo.items()
    )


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
