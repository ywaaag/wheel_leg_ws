"""Two on-policy streams from one physical step; each PPO keeps its own GAE."""

from contextlib import nullcontext
from time import monotonic

import torch

from .assembly import CONTROL_KEY


class PairedCoverageError(RuntimeError):
    def __init__(self, windows, retained, recent, minimum):
        self.detail = {
            "rollout_windows": windows,
            "learners_with_batch": sorted(retained),
            "last_window_adopted": recent,
            "minimum_adopted": minimum,
        }
        super().__init__(f"Shared world found insufficient C-adopted rows after {windows} windows")


class PairedRollout:
    def __init__(self, learners, *, steps, max_windows, measurement):
        self.learners = learners
        self.steps = steps
        self.max_windows = max_windows
        self.timer = measurement
        self.completed = []
        self.optimization_started = False

    def update(self, env, *, stop_requested):
        self.completed.clear()
        self.optimization_started = False
        retained = set()
        stats = {}
        names = tuple(self.learners)
        started = monotonic()
        minimum = max(1, env.num_envs // 16)
        with self.timer.section("rollout"), torch.inference_mode():
            for window in range(1, self.max_windows + 1):
                pending = tuple(k for k in names if k not in retained)
                obs = env.paired_observations()
                counts = obs[names[0]][CONTROL_KEY].new_zeros((len(pending),), dtype=torch.long)
                totals = counts.new_zeros(len(pending), dtype=torch.float32)
                check_window = getattr(env, "rollout_checks", None)
                with check_window(self.steps) if check_window else nullcontext():
                    for _ in range(self.steps):
                        actions = {}
                        for name, ppo in self.learners.items():
                            if name in retained:
                                actions[name] = ppo.actor(obs[name], stochastic_output=True)
                            else:
                                actions[name] = ppo.act(obs[name])
                        step = env.step_pair(actions)
                        obs = env.paired_observations()
                        invalid = step.get("invalid_transition")
                        for i, name in enumerate(pending):
                            ppo = self.learners[name]
                            adopted = step[name]["adopted"].reshape(-1, 1)
                            mask = ppo.transition.observations[CONTROL_KEY]
                            mask &= adopted
                            reward = step[name]["reward"].reshape(-1, 1)
                            dones = step[name].get("dones", step["dones"])
                            if invalid is not None:
                                mask &= ~invalid.reshape(-1, 1)
                                totals[i] += reward.masked_fill(invalid.reshape(-1, 1), 0.0).sum()
                                # Terminate the broken interval with zero TD
                                # error at its valid pre-action observation.
                                # Neither solver output nor reset state can
                                # enter the preceding valid return.
                                reward = torch.where(
                                    invalid.reshape(-1, 1), ppo.transition.values, reward
                                )
                                dones = dones | invalid.reshape_as(dones)
                            else:
                                totals[i] += reward.sum()
                            counts[i] += mask.sum()
                            # A peer can control an interval; its consequences stay
                            # on the physical GAE time line, never in this Actor loss.
                            ppo.process_env_step(obs[name], reward, dones, {})
                readback = torch.stack((counts.float(), totals)).cpu().tolist()
                for i, name in enumerate(pending):
                    ppo = self.learners[name]
                    count = int(readback[0][i])
                    if count < minimum:
                        ppo.storage.clear()
                        continue
                    # No inference tensors in advantages used by backward.
                    with torch.inference_mode(False), torch.no_grad():
                        ppo.compute_returns(obs[name])
                    retained.add(name)
                    stats[name] = {
                        "adopted_samples": count,
                        "reward_mean": readback[1][i] / (env.num_envs * self.steps),
                        "rollout_window": window,
                    }
                if len(retained) == len(names):
                    break
                if stop_requested():
                    for ppo in self.learners.values():
                        ppo.storage.clear()
                    return {"incomplete": True, "learner_state_checkpoint_safe": True}
            else:
                for ppo in self.learners.values():
                    ppo.storage.clear()
                raise PairedCoverageError(
                    window,
                    retained,
                    dict(zip(pending, map(int, readback[0]), strict=True)),
                    minimum,
                )

        self.optimization_started = True
        with self.timer.section("learning"):
            for name, ppo in self.learners.items():
                with self.timer.section(f"learning.{name}", parent="learning"):
                    ppo.actor_update_enabled = True
                    loss = ppo.update()
                    self.completed.append(name)
                    detail = ppo.mask_summary
                    stats[name].update(
                        losses=loss,
                        actor_optimizer_steps=int(detail["actor_optimizer_steps"]),
                        critic_optimizer_steps=int(detail["critic_optimizer_steps"]),
                        actor_accepted_KL_peak=detail.get("Actor_post_Adam_accepted_KL_peak"),
                    )
        return {
            "learners": stats,
            "shared_rollout_windows": window,
            "shared_physical_transitions": window * env.num_envs * self.steps,
            "minimum_adopted_samples": minimum,
            "reward_mean": sum(s["reward_mean"] for s in stats.values()) / len(stats),
            "actor_steps": sum(s["actor_optimizer_steps"] for s in stats.values()),
            "seconds_per_update": monotonic() - started,
        }
