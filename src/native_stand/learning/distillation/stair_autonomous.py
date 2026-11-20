"""One deterministic Actor, initialized to the physical Stair behavior."""

import torch
from torch import nn

from native_stand.learning.ppo.networks import StudentNetwork
from native_stand.learning.ppo.recovery_cubic import cubic_targets
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import LEGS, WHEELS
from native_stand.tasks.stair.action import smoothstep
from native_stand.tasks.stair.autonomous_supervision import local_age
from native_stand.tasks.stair.spec import ACTOR_DIM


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
        base = self.output.decode(self.prior.mean(x[:, :ACTOR_DIM]), x[:, 23] * 0.5)[
            "requested_target"
        ]
        coordinate = self._cubic_coordinate(base)
        residual = self.residual(x).tanh()
        reach = torch.where(residual >= 0, 1 - coordinate, 1 + coordinate)
        start, end = self.prior_taper
        scale = smoothstep((local_age(x) - start) / (end - start))[:, None]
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
