"""Post-edge rise shaping, in the physics clock and using measured wheel support."""

import torch

from .spec import ATOMIC_STAND_HEIGHT, NEW_STAIR_SECONDS, PHYSICS_DT, STAND_HEIGHT

FIELDS = (
    "edge_transfer",
    "edge_to_load_count",
    "edge_to_load_sum_s",
    "underbody_support",
    "edge_to_stand_count",
    "edge_to_stand_sum_s",
    "quick_stood",
    "safety_ended",
    "edge_to_underbody_sum_s",
    "first_edge_after_impact_sum_s",
    "impact_pitch_rms_sum_rad",
    "impact_roll_rms_sum_rad",
    "impact_pitch_peak_sum_rad",
    "impact_roll_peak_sum_rad",
)
BODY_LOAD_FIELDS = (
    "body_load_held",
    "edge_to_body_load_sum_s",
)
WAIT_RATE = 1.25
STALL_RATE = 0.65
BODY_LOAD_FRACTION = 0.60
MAIN_SUPPORT_SHARE = 0.70
BODY_LOAD_TICKS = 60


class ContinuousSupport:
    def __init__(self, age, *, atomic=False):
        self.atomic = atomic
        self.stand_height = ATOMIC_STAND_HEIGHT if atomic else STAND_HEIGHT
        self.wait_rate = 1.65 if atomic else WAIT_RATE
        self.stall_rate = 0.95 if atomic else STALL_RATE
        self.edge = torch.full_like(age, -1)
        self.load = self.edge.clone()
        self.underbody = self.edge.clone()
        self.best = torch.zeros((len(age), 4), device=age.device)
        self.weights = self.best.new_tensor([1.65, 1.45, 2.25, 1.4])
        self.tilt2 = self.best[:, :2].clone()
        self.peak = self.tilt2.clone()
        if self.atomic:
            self.body_load = self.edge.clone()
            self.body_dwell = torch.zeros_like(age)
            self.load_average = self.best[:, :2].clone()
            self.stand_load = self.load_average.clone()

    def reset(self, ids):
        for timer in (self.edge, self.load, self.underbody):
            timer[ids] = -1
        self.best[ids] = 0
        self.tilt2[ids] = 0
        self.peak[ids] = 0
        if self.atomic:
            self.body_load[ids] = -1
            for value in (self.body_dwell, self.load_average, self.stand_load):
                value[ids] = 0

    def observe(self, p, sample, *, valid, wheel_over, standing):
        from .progress import wide_narrow

        crossed = valid & wheel_over
        new_edge = crossed & (self.edge < 0)
        self.edge.copy_(torch.where(new_edge, p.stair_ticks, self.edge))
        active = valid & (self.edge >= 0)
        elapsed = (p.stair_ticks - self.edge).clamp_min(0) * PHYSICS_DT

        force = sample["wheel_top_N"]
        support = (force.amin(-1) / 25).clamp(0, 1) * crossed
        main_load = force.sum(-1)
        share = (main_load / (main_load + sample["other_up_N"]).clamp_min(1)).clamp(0, 1)
        foreground = sample["wheel_fore_offset_m"].abs().amax(-1)
        height = sample["body_height_rel_tread_m"]
        pitch, roll = sample["angles_rad"].abs().unbind(-1)
        absolute = sample["angles_rad"].abs()
        self.tilt2.add_(absolute.square() * valid[:, None])
        self.peak.copy_(torch.maximum(self.peak, absolute * valid[:, None]))
        central = wide_narrow(foreground, 0.21, 0.065)
        lifted = wide_narrow(height - self.stand_height, 0.14, 0.034)
        level = wide_narrow(pitch, 0.52, 0.13) * wide_narrow(roll, 0.25, 0.09)
        if self.atomic:
            # Only the reward uses forces. Express each wheel's actual vertical
            # reaction relative to the verified reset mass; a resting wheel
            # and a brief contact impulse must not look like sustained load.
            weight = sample["body_weight_N"]
            fraction = force / weight[:, None]
            self.load_average.lerp_(fraction.clamp(0, 1) * crossed[:, None], 0.04)
            support = 0.5 * self.load_average.sum(-1).clamp(0, 1) + 0.5 * (
                self.load_average.amin(-1) / 0.35
            ).clamp(0, 1)
            current = fraction.sum(-1)
            carries = (
                crossed
                & (current >= BODY_LOAD_FRACTION)
                & (share >= MAIN_SUPPORT_SHARE)
                & (force.amin(-1) >= 2)
            )
            self.body_dwell.copy_(torch.where(carries, self.body_dwell + 1, 0))
            new_load = carries & (self.body_dwell >= BODY_LOAD_TICKS) & (self.body_load < 0)
            self.body_load.copy_(torch.where(new_load, p.stair_ticks, self.body_load))
            stand_load = torch.stack((current.clamp(0, 1), share), -1)
            self.stand_load.copy_(torch.where(standing[:, None], self.stand_load + stand_load, 0))
            lifted = wide_narrow(height - self.stand_height, 0.10, 0.025)
            level = wide_narrow(pitch, 0.40, 0.10) * wide_narrow(roll, 0.25, 0.075)

        # As in Recovery, couple rising and alignment to genuine load. Retain
        # a broad entry signal so a low, slightly unloaded pose can start moving.
        quality = torch.stack(
            (
                central * crossed,
                support * share,
                lifted * (0.30 + 0.70 * support),
                level * (0.30 + 0.70 * support),
            ),
            -1,
        )
        base = torch.where(new_edge[:, None], quality, self.best)
        best = torch.where((active & crossed)[:, None], torch.maximum(base, quality), base)
        reward = ((best - base) * self.weights).sum(-1)
        self.best.copy_(best)
        if self.atomic:
            reward *= 1 + 0.8 * torch.exp(-elapsed / 0.55)
            reward += new_load * (0.75 + 1.10 * torch.exp(-elapsed / 0.65))

        first_load = active & p.tread.held & crossed & (force.amin(-1) >= 2) & (self.load < 0)
        self.load.copy_(torch.where(first_load, p.stair_ticks, self.load))
        under = active & crossed & (foreground <= 0.10) & (share >= 0.60) & (force.amin(-1) >= 2)
        if self.atomic:
            under &= current >= 0.45
        first_under = under & (self.underbody < 0)
        self.underbody.copy_(torch.where(first_under, p.stair_ticks, self.underbody))
        if not self.atomic:
            reward += first_load * (0.75 + 0.85 * torch.exp(-elapsed / 0.60))
        reward += first_under * (0.45 + 0.85 * torch.exp(-elapsed / 0.75))
        reward += 0.9 * torch.exp(-(p.stair_ticks * PHYSICS_DT) / 0.9) * new_edge
        # Standing has a continuous dwell requirement; there is no payoff for
        # remaining prone, circling the edge, or repeating progress transitions.
        stalled = (1 - lifted * level * support * central).clamp(0, 1)
        reward -= PHYSICS_DT * active * (self.wait_rate + self.stall_rate * stalled * ~standing)
        tilt = (pitch / 0.52).square() + (roll / 0.30).square()
        shaking = (sample["tilt_speed_rad_s"] / 3.0).square().clamp_max(4)
        reward -= PHYSICS_DT * valid * (0.40 * tilt + 0.16 * shaking + 0.50 * ~active)
        return reward

    def stood_with_body_load(self, ticks):
        return (self.stand_load[:, 0] >= BODY_LOAD_FRACTION * ticks) & (
            self.stand_load[:, 1] >= MAIN_SUPPORT_SHARE * ticks
        )

    def terminal(self, p, *, done, stood, safety_end, controlled):
        time = p.stair_ticks * PHYSICS_DT
        delay = (p.stair_ticks - self.edge).clamp_min(0) * PHYSICS_DT
        failed = done & controlled & ~stood
        # An early abort must not save the remaining post-edge waiting cost.
        tail = (self.wait_rate + self.stall_rate) * (NEW_STAIR_SECONDS - time).clamp_min(0)
        valid_stand = done & stood & (self.edge >= 0)
        bonus = 3.5 * torch.exp(-delay / (1.0 if self.atomic else 1.25)) * valid_stand
        crossed = done & (self.edge >= 0)
        loaded = crossed & (self.load >= 0)
        centered = crossed & (self.underbody >= 0)
        rms = (self.tilt2 / p.stair_ticks[:, None].clamp_min(1)).sqrt()
        measured = done & (p.stair_ticks > 0)
        result = (
            crossed,
            loaded,
            torch.where(loaded, (self.load - self.edge) * PHYSICS_DT, 0.0),
            centered,
            valid_stand,
            torch.where(valid_stand, delay, 0.0),
            valid_stand & (delay <= 2.10),
            done & controlled & safety_end,
            torch.where(centered, (self.underbody - self.edge) * PHYSICS_DT, 0.0),
            torch.where(crossed, self.edge * PHYSICS_DT, 0.0),
            *(torch.where(measured, v, 0.0) for v in rms.unbind(-1)),
            *(torch.where(measured, v, 0.0) for v in self.peak.unbind(-1)),
        )
        if self.atomic:
            carries = crossed & (self.body_load >= 0)
            result += (
                carries,
                torch.where(carries, (self.body_load - self.edge) * PHYSICS_DT, 0.0),
            )
        return bonus - tail * failed, result
