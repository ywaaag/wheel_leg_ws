"""v8 plus small continuous pre-entry settling costs, without HF or new gates."""

import torch

from native_stand.tasks.recovery.legacy_reward import (
    EARLY_SETTLE_PARAMETERS as PARAMETERS,
)
from native_stand.tasks.recovery.legacy_reward import (
    EARLY_SETTLE_VERSION as VERSION,
)
from native_stand.tasks.recovery.legacy_reward import (
    early_settle_density as settling_density,
)

from .preentry_lifecycle import Lifecycle as Preentry

__all__ = ["VERSION", "PARAMETERS", "settling_density", "Lifecycle"]


class Lifecycle(Preentry):
    def observe(self, **kwargs):
        out = super().observe(**kwargs)
        s = kwargs["state"]
        eligible = kwargs["student"] & (s[:, 11] <= 0.005) & ~kwargs["terminal"]
        command = getattr(self, "command_height", torch.full_like(self.h0, 0.34))
        gate, terms = settling_density(s, kwargs["angular_velocity"], command, eligible)
        delta = kwargs.get("dt_s", 0.01) * sum(terms.values())
        self.reward = self.reward + delta
        self.total_reward += delta
        out["reward"] = self.reward
        out["density"].update(terms)
        out["early_settle_gate"] = gate
        return out
