"""One MLP maps the current MCU observation to six physical targets."""

import torch

from native_stand.artifacts.io import identified_digest
from native_stand.learning.inference import InferenceSpec
from native_stand.tasks.motion.encoding import LEGS
from native_stand.tasks.stair import atomic

from . import assembly
from .networks import StudentNetwork
from .recovery_cubic import cubic_targets


class StairAtomicActor(StudentNetwork):
    def __init__(self, spec):
        super().__init__(
            actor=True,
            input_dim=spec.input_dim,
            hidden_dims=spec.hidden_dims,
            output_dim=spec.output_dim,
            init_std=torch.ones(spec.output_dim),
        )
        self.log_std.requires_grad_(False)
        contract = spec.output_contract
        for key in ("center", "lower", "upper"):
            name = "center_rad" if key == "center" else f"leg_{key}_rad"
            self.register_buffer(key, torch.tensor(contract[name]), persistent=False)

    def mean(self, inputs):
        return self.mean_and_logits(inputs)[0]

    def mean_and_logits(self, inputs):
        logits = self.mlp(inputs)
        return cubic_targets(logits.tanh(), self.center, self.lower, self.upper), logits

    def distribution(self, inputs):
        return torch.distributions.Normal(
            self.mean(inputs), self.log_std.exp(), validate_args=False
        )


def inference_spec(job):
    spec = InferenceSpec.from_record(job.assets["stair_atomic_policy"])
    if spec.kind != atomic.KIND or spec.hidden_dims != job.model.actor_hidden_dims:
        raise ValueError("Atomic Stair recipe and Actor inference shape differ")
    return spec


def build_actor(job, source):
    spec = inference_spec(job)
    if source is None or identified_digest(
        source.payload.get("inference_spec")
    ) != identified_digest(spec.record()):
        raise ValueError("Atomic Stair requires a source under its own explicit inference contract")
    actor = StairAtomicActor(spec)
    std = torch.full((6,), job.ppo.exploration_wheel_rad_s)
    std[list(LEGS)] = job.ppo.exploration_leg_rad
    with torch.no_grad():
        actor.log_std.copy_(std.log())
    payload = source.payload
    is_full_restore = "optimizer" in payload and (
        source.sha256 != job.initialization.sha256 or job.initialization.mode == "full"
    )
    if is_full_restore:
        if identified_digest(payload.get("output_contract")) != identified_digest(
            spec.output_contract
        ) or not torch.equal(payload["std"].cpu(), std.log()):
            raise ValueError("Atomic Stair full resume action or exploration differs")
    elif source.sha256 != job.initialization.sha256:
        raise ValueError("Atomic Stair Actor-only source SHA differs")
    else:
        if payload.get("output_contract") is not None and identified_digest(
            payload.get("output_contract")
        ) != identified_digest(spec.output_contract):
            raise ValueError("Atomic Stair Actor-only output contract differs")
        actor.load_state_dict({**payload["actor"], "log_std": std.log()}, strict=True)
    return actor


def build_policy(job, observation_sample, *, device="cpu", source=None):
    actor = build_actor(job, source).to(device)
    critic = assembly.build_critic(job).to(device)
    return dict(
        ppo=assembly.assemble_ppo(actor, critic, observation_sample, job, device=device),
        observation_keys=dict(
            actor=assembly.ACTOR_KEY, critic=assembly.CRITIC_KEY, action_valid=assembly.CONTROL_KEY
        ),
        action_valid_key=assembly.CONTROL_KEY,
    )
