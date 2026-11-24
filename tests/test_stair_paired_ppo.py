import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.skipif(importlib.util.find_spec("rsl_rl") is None, reason="PPO runtime not installed")
def test_one_physical_stream_updates_distinct_ppo_using_only_adopted_actions():
    import torch
    from tensordict import TensorDict

    from native_stand.experiments.config import load_job_config
    from native_stand.learning.ppo import assembly
    from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
    from native_stand.learning.ppo.paired import PairedRollout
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
            return {
                "dones": torch.zeros(4, dtype=torch.bool),
                **{
                    k: {"adopted": torch.tensor(masks[k]), "reward": actions[k][:, 0] * self.steps}
                    for k in actions
                },
            }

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
            seen[k] = mask.clone()
            return original()

        p.update = audited
    pair = PairedRollout(ppo, steps=4, max_windows=2, measurement=Measurement(False, "cpu"))
    result = pair.update(env, stop_requested=lambda: False)
    assert pair.completed == ["motion", "stair"]
    assert result["shared_physical_transitions"] == 32
    assert result["learners"]["motion"]["rollout_window"] == 1
    assert result["learners"]["stair"]["rollout_window"] == 2
    assert seen["motion"].sum(0).tolist() == [4, 0, 0, 0]
    assert seen["stair"].sum(0).tolist() == [0, 0, 4, 0]
    for key, learner in ppo.items():
        assert result["learners"][key]["actor_optimizer_steps"] == 1
        assert result["learners"][key]["critic_optimizer_steps"] == 1
        assert not torch.equal(learner.actor.mlp[-1].weight, weights[key])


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
