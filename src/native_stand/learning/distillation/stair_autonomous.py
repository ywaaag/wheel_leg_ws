"""One deterministic Actor, initialized to the physical Stair behavior."""

import torch
from torch import nn

from native_stand.learning.ppo.networks import StudentNetwork
from native_stand.learning.ppo.recovery_cubic import cubic_targets
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import LEGS, WHEELS
from native_stand.tasks.stair.action import smoothstep
from native_stand.tasks.stair.autonomous_supervision import (
    RECOVERY_VIEW,
    local_age,
    teacher_observation,
)
from native_stand.tasks.stair.spec import ACTOR_DIM, FRAME_DIM


class AutonomousStairActor(nn.Module):
    def __init__(self, spec):
        super().__init__()
        out = spec.output_contract
        prior = out["prior"]
        self.prior = StudentNetwork(
            actor=True,
            input_dim=ACTOR_DIM,
            hidden_dims=prior["dimensions"][1:-1],
            output_dim=6,
            init_std=torch.ones(6),
        )
        del self.prior.log_std
        self.prior.requires_grad_(False)
        self.output = ActionDecoder.from_contract(prior["output_contract"]["center_definition"])
        self.prior_taper = tuple(out["correction_envelope_s"])
        dims = [spec.input_dim, *spec.hidden_dims, 6]
        layers = []
        for i, (a, b) in enumerate(zip(dims, dims[1:], strict=False)):
            layers.append(nn.Linear(a, b))
            if i < len(dims) - 2:
                layers.append(nn.ELU())
        self.residual = nn.Sequential(*layers)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.register_buffer("center", torch.tensor(out["center_rad"]))
        self.register_buffer("lower", torch.tensor(out["leg_lower_rad"]))
        self.register_buffer("upper", torch.tensor(out["leg_upper_rad"]))
        self.prior_sha256 = prior["sha256"]
        self.prior_output_contract = prior["output_contract"]
        self.tail_prior = None
        if tail := out.get("recovery_prior"):
            self.tail_prior = StudentNetwork(
                actor=True,
                input_dim=FRAME_DIM,
                hidden_dims=tail["dimensions"][1:-1],
                output_dim=6,
                init_std=torch.ones(6),
            )
            del self.tail_prior.log_std
            self.tail_prior.requires_grad_(False)
            self.tail_sha256 = tail["sha256"]
            self.tail_correction = out["max_cubic_coordinate_correction"]

    def initialize_prior(self, source):
        if (
            source.sha256 != self.prior_sha256
            or source.payload.get("output_contract") != self.prior_output_contract
        ):
            raise ValueError("Autonomous Stair prior differs from the frozen source")
        self.prior.load_state_dict(
            {k: v for k, v in source.payload["actor"].items() if k != "log_std"}, strict=True
        )

    def verify_prior(self, source):
        expected = {k: v for k, v in source.payload["actor"].items() if k != "log_std"}
        current = self.prior.state_dict()
        if (
            source.sha256 != self.prior_sha256
            or source.payload.get("output_contract") != self.prior_output_contract
            or current.keys() != expected.keys()
            or any(not value.cpu().equal(expected[key].cpu()) for key, value in current.items())
        ):
            raise ValueError("Autonomous Stair checkpoint changed its frozen impact prior")

    def _recovery_weights(self, source):
        if self.tail_prior is None or source.sha256 != self.tail_sha256:
            raise ValueError("Autonomous Stair Recovery initialization has a different identity")
        result = {k: v for k, v in source.payload["actor"].items() if k.startswith("mlp.")}
        w = result["mlp.0.weight"]
        x = w.new_zeros(1, ACTOR_DIM)
        x[:, 24] = 0.34 / 0.50
        task = teacher_observation(x, RECOVERY_VIEW)[0, FRAME_DIM:]
        result["mlp.0.weight"] = w[:, :FRAME_DIM].contiguous()
        result["mlp.0.bias"] = result["mlp.0.bias"] + w[:, FRAME_DIM:] @ task
        return result

    def initialize_recovery(self, source):
        self.tail_prior.load_state_dict(self._recovery_weights(source), strict=True)

    def verify_recovery(self, source):
        expected = self._recovery_weights(source)
        if any(
            not value.cpu().equal(expected[k].cpu())
            for k, value in self.tail_prior.state_dict().items()
        ):
            raise ValueError("Autonomous Stair checkpoint changed its embedded Recovery prior")

    def _cubic_coordinate(self, target):
        # Analytic real solution to .15*x + (reach - .15)*x**3 = target - center.
        leg_delta = target[..., LEGS] - self.center
        reach = torch.where(leg_delta >= 0, self.upper - self.center, self.center - self.lower)
        factor = reach - 0.15
        z = (0.05 / factor).sqrt()
        legs = 2 * z * ((leg_delta / (2 * factor * z.pow(3))).asinh() / 3).sinh()
        raw = target / 100.0
        raw[..., LEGS] = legs
        return raw

    def forward(self, observation, stochastic_output=False):
        if stochastic_output:
            raise ValueError("Autonomous Stair is a deterministic BC Actor")
        x = observation["student_actor"]
        if x.ndim != 2:
            raise ValueError("Autonomous Stair requires a batch of causal Actor rows")
        base, age, scale = self.approach_targets(x)
        residual = self.residual(x).tanh()
        if self.tail_prior is not None:
            return base.lerp(self.recovery_targets(x, residual), scale)
        coordinate = self._cubic_coordinate(base)
        reach = torch.where(residual >= 0, 1 - coordinate, 1 + coordinate)
        moved = coordinate + scale * residual * reach
        # Exact old targets at zero residual, including during the initial impact.
        q = base + (
            cubic_targets(moved, self.center, self.lower, self.upper)
            - cubic_targets(coordinate, self.center, self.lower, self.upper)
        )
        q = q.clone()
        q[:, LEGS] = q[:, LEGS].clamp(self.lower, self.upper)
        q[:, WHEELS] = q[:, WHEELS].clamp(-100.0, 100.0)
        return q

    def approach_targets(self, x, *, checks=None):
        base = self.output.decode(self.prior.mean(x[:, :ACTOR_DIM]), x[:, 23] * 0.5, checks=checks)[
            "requested_target"
        ]
        start, end = self.prior_taper
        age = local_age(x)
        return base, age, smoothstep((age - start) / (end - start))[:, None]

    def recovery_targets(self, x, residual):
        mean = self.tail_prior.mlp(x[:, :FRAME_DIM])
        corrected = (mean + self.tail_correction * residual).tanh()
        return cubic_targets(corrected, self.center, self.lower, self.upper)
