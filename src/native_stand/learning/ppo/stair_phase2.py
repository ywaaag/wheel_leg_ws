"""Fresh physical-Gaussian 2A actor, using the common controlled PPO."""

from math import atanh

import torch

from native_stand.artifacts.io import identified_digest
from native_stand.learning.inference import InferenceSpec
from native_stand.tasks.motion.encoding import LEGS
from native_stand.tasks.stair import phase2
from native_stand.tasks.stair.phase2_observations import input_contract

from . import assembly
from .stair_atomic import StairAtomicActor


class Phase2Actor(StairAtomicActor):
    def mean_and_logits(self, inputs):
        target, logits = super().mean_and_logits(inputs)
        return phase2.project_targets(target), logits


def inference_spec(job):
    return InferenceSpec(
        phase2.KIND,
        phase2.ACTOR_DIM,
        job.model.actor_hidden_dims,
        6,
        input_contract(),
        phase2.output_contract(),
    )


def validate_inference(spec):
    if (
        (spec.input_dim, spec.output_dim, spec.hidden_dims) != (47, 6, (256, 256, 128))
        or spec.input_contract != input_contract()
        or spec.output_contract != phase2.output_contract()
    ):
        raise ValueError("Stair 2A inference fields, center or trajectory envelope differ")


def placement_initial_logits():
    """Invert the existing output map for a measured physical start target."""
    centers = dict(zip(LEGS, phase2.CENTER, strict=True))
    logits = []
    for i, target in enumerate(phase2.PLACEMENT_START_TARGET):
        if i not in centers:
            logits.append(atanh(target / 100))
            continue
        delta = target - centers[i]
        reach = 1.5 - centers[i] if delta >= 0 else 1.5 + centers[i]
        lo, hi = 0.0, 1.0
        for _ in range(32):
            mid = (lo + hi) / 2
            if 0.15 * mid + (reach - 0.15) * mid**3 < abs(delta):
                lo = mid
            else:
                hi = mid
        logits.append(atanh((lo + hi) / 2) * (-1 if delta < 0 else 1))
    return logits


def build_policy(job, observation_sample, *, device="cpu", source=None):
    spec = inference_spec(job)
    actor = Phase2Actor(spec)
    std = torch.full((6,), job.ppo.exploration_wheel_rad_s)
    std[list(LEGS)] = job.ppo.exploration_leg_rad
    with torch.no_grad():
        actor.log_std.copy_(std.log())
        # The mean starts near the certified low center; PPO noise is physical.
        actor.mlp[-1].weight.mul_(0.05)
        actor.mlp[-1].bias.zero_()
        if job.reward.version in (phase2.PLACEMENT_REWARD, phase2.SUPPORT_REWARD):
            actor.mlp[-1].bias.copy_(actor.log_std.new_tensor(placement_initial_logits()))
    if source is not None:
        payload = source.payload
        if (
            "optimizer" not in payload
            or identified_digest(payload.get("inference_spec")) != identified_digest(spec.record())
            or identified_digest(payload.get("output_contract"))
            != identified_digest(spec.output_contract)
            or not torch.equal(payload["std"].cpu(), std.log())
        ):
            raise ValueError("Stair 2A only restores a full learner with its own contract")
    critic = assembly.build_critic(job).to(device)
    ppo = assembly.assemble_ppo(actor.to(device), critic, observation_sample, job, device=device)
    ppo.actor_kl_guard = (job.ppo.kl_limit, job.ppo.max_actor_backtracks)
    return dict(
        ppo=ppo,
        observation_keys=dict(
            actor=assembly.ACTOR_KEY, critic=assembly.CRITIC_KEY, action_valid=assembly.CONTROL_KEY
        ),
        action_valid_key=assembly.CONTROL_KEY,
    )
