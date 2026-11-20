"""Physical PPO around the verified autonomous Stair mean."""

import torch
from torch import nn

from native_stand.artifacts.io import identified_digest
from native_stand.learning.distillation.stair_autonomous import AutonomousStairActor
from native_stand.learning.inference import InferenceSpec
from native_stand.tasks.motion.encoding import FRAME_DIM, LEGS
from native_stand.tasks.stair.action import smoothstep
from native_stand.tasks.stair.autonomous_supervision import COMPOSED_OUTPUT, DIM, KIND
from native_stand.tasks.stair.spec import NEW_ACTION

from . import assembly
from .networks import StudentNetwork
from .recovery_cubic import cubic_targets

TIME_RANGE_S = (0.68, 2.25)
MAX_LOGIT_DELTA = 0.15
EARLY_ACTION_DELTA = (0.12, 0.12, 12.0, 0.12, 0.12, 12.0)
CORRECTION_RAMP_S = (0.08, 0.60)


class StairPhysicalActor(StudentNetwork):
    """Shared PPO sampling API, with an embedded deterministic BC seed."""

    def __init__(self, spec, *, ppo_std=None):
        nn.Module.__init__(self)
        self.seed = AutonomousStairActor(spec).requires_grad_(False)
        self.input_dim = DIM
        self.output_dim = 6
        self.is_actor = True
        self.is_recurrent = False
        self.log_std = nn.Parameter(
            torch.zeros(6) if ppo_std is None else ppo_std.log(), requires_grad=False
        )
        self._current_distribution = None
        self.transition_offset = nn.Linear(spec.hidden_dims[-1], 1)
        self.action_delta = nn.Linear(spec.hidden_dims[-1], 6)
        for layer in (self.transition_offset, self.action_delta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        dims = (spec.input_dim, *spec.hidden_dims)
        self.correction = nn.Sequential(
            *(
                layer
                for a, b in zip(dims, dims[1:], strict=False)
                for layer in (nn.Linear(a, b), nn.ELU())
            )
        )

    def mean(self, x):
        from native_stand.students.step_checks import StepChecks

        checks = StepChecks()
        seed = self.seed
        base, age, _ = seed.approach_targets(x, checks=checks)
        feat = self.correction(x)
        offset = self.transition_offset(feat).squeeze(-1).tanh()
        begin, end = seed.prior_taper
        shift = torch.where(offset <= 0, begin - TIME_RANGE_S[0], TIME_RANGE_S[1] - end)
        width = offset.square() * 0.16
        blend = smoothstep((age - begin - offset * shift) / (end - begin + width))[:, None]
        start, stop = CORRECTION_RAMP_S
        delta = self.action_delta(feat).tanh() * smoothstep((age - start) / (stop - start))[:, None]
        base = base + delta * delta.new_tensor(EARLY_ACTION_DELTA)
        tail = (
            seed.tail_prior.mlp(x[:, :FRAME_DIM]) + seed.tail_correction * seed.residual(x).tanh()
        )
        targets = cubic_targets(
            (tail + MAX_LOGIT_DELTA * delta).tanh(), seed.center, seed.lower, seed.upper
        )
        result = base.lerp(targets, blend)
        checks.require(torch.isfinite(result), "new Stair physical mean")
        checks.verify(ValueError)
        return result

    def distribution(self, inputs):
        return torch.distributions.Normal(
            self.mean(inputs), self.log_std.exp(), validate_args=False
        )


def declared_output(spec):
    return {
        "action_version": NEW_ACTION,
        "base_inference": InferenceSpec.from_record(spec).record(),
        "new_heads": dict(
            transition_start_range_s=list(TIME_RANGE_S),
            transition_max_extra_width_s=0.16,
            correction_ramp_s=list(CORRECTION_RAMP_S),
            early_physical_delta_max=list(EARLY_ACTION_DELTA),
            recovery_logit_max_delta=MAX_LOGIT_DELTA,
        ),
        "mechanical_target": dict(
            leg_lower_rad=[-1.5] * 4, leg_upper_rad=[1.5] * 4, wheel_abs_rad_s=100.0
        ),
        "raw_action": "fixed physical Gaussian at mean; rad/rad_s before target protection",
        "mean_exact_at_initialization": True,
    }


def inference_spec(base):
    return InferenceSpec(
        "stair_continuous_physical",
        DIM,
        base.hidden_dims,
        6,
        base.input_contract,
        declared_output(base.record()),
    )


def validate_inference(spec):
    base = InferenceSpec.from_record(spec.output_contract["base_inference"])
    if (
        base.kind != KIND
        or base.output_contract["action_version"] != COMPOSED_OUTPUT
        or (spec.input_dim, spec.hidden_dims, spec.output_dim) != (DIM, base.hidden_dims, 6)
        or spec.input_contract != base.input_contract
        or identified_digest(spec.output_contract)
        != identified_digest(declared_output(base.record()))
    ):
        raise ValueError(
            "New Stair inference differs from the composed Actor and PPO action contract"
        )


def build_actor(job, source):
    spec = InferenceSpec.from_record(job.assets["new_stair_policy"])
    if spec.kind != KIND or spec.output_contract["action_version"] != COMPOSED_OUTPUT:
        raise ValueError("New Stair requires the validated autonomous bundled Actor")
    if tuple(job.model.actor_hidden_dims) != spec.hidden_dims:
        raise ValueError("New Stair PPO correction shape differs from its frozen seed")
    std = torch.full((6,), job.ppo.exploration_wheel_rad_s)
    std[list(LEGS)] = job.ppo.exploration_leg_rad
    actor = StairPhysicalActor(spec, ppo_std=std)
    if source is None:
        raise ValueError("New Stair cannot train without a bound BC seed or complete PPO state")
    payload = source.payload
    if "optimizer" in payload:
        if (
            source.sha256 == job.initialization.sha256
            or identified_digest(payload.get("output_contract"))
            != identified_digest(declared_output(spec.record()))
            or not torch.equal(payload["std"].cpu(), actor.log_std.cpu())
        ):
            raise ValueError("New Stair full resume contract or exploration differs")
        # Generic assembly consumes the full state after factory construction.
        return actor
    if source.sha256 != job.initialization.sha256 or identified_digest(
        InferenceSpec.from_record(payload["inference_spec"]).record()
    ) != identified_digest(spec.record()):
        raise ValueError("New Stair seed must be the SHA-bound selected BC Actor")
    actor.seed.load_state_dict(payload["actor"], strict=True)
    return actor


def build_policy(job, observation_sample, *, device="cpu", source=None):
    actor = build_actor(job, source).to(device)
    critic = assembly.build_critic(job).to(device)
    ppo = assembly.assemble_ppo(actor, critic, observation_sample, job, device=device)
    return dict(
        ppo=ppo,
        observation_keys=dict(
            actor=assembly.ACTOR_KEY, critic=assembly.CRITIC_KEY, action_valid=assembly.CONTROL_KEY
        ),
        action_valid_key=assembly.CONTROL_KEY,
    )
