"""Score the Stair-owned interval after the first physically eligible handoff."""

import math

import torch

from .capability_v2 import REAR_M
from .spec import PHYSICS_DT

WAIT_MS = (350, 450)
FRONT_M = 0.60
MIN_WHEEL_TO_ROOT_M = 0.20
MAX_SWING_RAD = math.pi / 4
EDGE_DROP_MS = 10

FIELDS = (
    "hold_started",
    "hold_elapsed",
    "hold_failed",
    "hold_observed_ms",
    "hold_support_ms",
    "hold_raised_ms",
    "hold_policy_transitions",
    "hold_edge_drop_count",
    "hold_positive_reward_sum",
    "hold_cost_sum",
)
HISTOGRAMS = (
    ("impact_to_first_eligible50_s", 0.0, 0.02, "hold_started"),
    ("hold_duration_ms", 349.5, 1.0, "hold_elapsed"),
    ("hold_raw_support_fraction", 0.0, 0.01, "hold_started"),
    ("hold_raised_fraction", 0.0, 0.01, "hold_started"),
    ("hold_longest_true_air_ms", -0.5, 1.0, "hold_started"),
    ("hold_max_front_m", 0.0, 0.01, "hold_started"),
    ("hold_min_rear_m", -0.18, 0.005, "hold_started"),
    ("hold_peak_forward_mps", 0.0, 0.02, "hold_started"),
)


def reward_fields():
    return {
        "receiver": "motion_hold_025_wait_for_c_v13",
        "post_first_eligible_hold_ms": list(WAIT_MS),
        "front_excess_threshold_m": FRONT_M,
        "raised_for_motion_min_mean_wheel_to_root_m": MIN_WHEEL_TO_ROOT_M,
        "raised_for_motion_max_abs_swing_rad": MAX_SWING_RAD,
        "edge_drop_protection_ms": EDGE_DROP_MS,
    }


class HoldWindow:
    def __init__(self, like):
        self.first = torch.full_like(like, -1)
        self.length = torch.full_like(like, sum(WAIT_MS) // 2)
        self.expired = torch.zeros_like(like, dtype=torch.bool)
        self.end_eligible = self.expired.clone()
        self.edge_drop = self.expired.clone()
        zero = torch.zeros_like(like)
        self.samples = zero.clone()
        self.support = zero.clone()
        self.raised = zero.clone()
        self.policy_steps = zero.clone()
        self.air_streak = zero.clone()
        self.air_peak = zero.clone()
        self.drop_streak = zero.clone()
        f = zero.float()
        self.front_high = f.clone()
        self.rear_low = f.clone()
        self.forward_peak = f.clone()
        self.positive = f.clone()
        self.cost = f.clone()

    def reset(self, ids):
        self.first[ids] = -1
        self.length[ids] = sum(WAIT_MS) // 2
        for state in (
            self.expired,
            self.end_eligible,
            self.edge_drop,
            self.samples,
            self.support,
            self.raised,
            self.policy_steps,
            self.air_streak,
            self.air_peak,
            self.drop_streak,
            self.front_high,
            self.rear_low,
            self.forward_peak,
            self.positive,
            self.cost,
        ):
            state[ids] = 0

    def select_duration(self, ids, draw):
        low, high = WAIT_MS
        self.length[ids] = (low + (draw * (high - low + 1)).long()).clamp(low, high)

    def policy_step(self, owned):
        # Called alongside the learner's actual Stair ownership mask, once per
        # policy action. A transition that started before the latch isn't counted.
        self.policy_steps.add_(owned & (self.first >= 0) & ~self.expired)

    def observe(self, sample, *, tick, valid, eligible, supported, airborne, weak):
        first_now = valid & eligible & (self.first < 0)
        active = valid & (self.first >= 0) & ~self.expired & ~self.edge_drop
        self.first.copy_(torch.where(first_now, tick, self.first))
        wheels_off = (
            (sample["wheel_rear_rel_edge_m"] < -0.005)
            & (sample["wheel_bottom_rel_tread_m"] < -0.025)
        ).any(-1)
        self.drop_streak.copy_(torch.where(active & wheels_off, self.drop_streak + 1, 0))
        self.edge_drop |= self.drop_streak >= EDGE_DROP_MS
        finished = active & (tick - self.first >= self.length)
        self.end_eligible |= finished & eligible
        self.expired |= finished

        height = sample["receive_wheel_to_root_m"].mean(-1)
        swing = sample["receive_swing_rad"].abs().amax(-1)
        pose_gap = (MIN_WHEEL_TO_ROOT_M - height).clamp_min(0) / 0.05
        swing_gap = (swing - MAX_SWING_RAD).clamp_min(0) / 0.30
        pose_ok = (pose_gap == 0) & (swing_gap == 0)
        front = sample["whole_front_rel_edge_m"]
        rear = sample["wheel_rear_rel_edge_m"].amin(-1)
        forward = sample["speed_forward_mps"].clamp_min(0)
        self.samples.add_(active)
        self.support.add_(active & supported)
        self.raised.add_(active & pose_ok)
        self.air_streak.copy_(torch.where(active & airborne, self.air_streak + 1, 0))
        self.air_peak.copy_(torch.maximum(self.air_peak, self.air_streak))
        self.front_high.copy_(
            torch.where(
                first_now,
                front,
                torch.where(
                    active,
                    torch.maximum(self.front_high, front),
                    self.front_high,
                ),
            )
        )
        self.rear_low.copy_(
            torch.where(
                first_now,
                rear,
                torch.where(
                    active,
                    torch.minimum(self.rear_low, rear),
                    self.rear_low,
                ),
            )
        )
        self.forward_peak.copy_(
            torch.where(
                first_now,
                forward,
                torch.where(
                    active,
                    torch.maximum(self.forward_peak, forward),
                    self.forward_peak,
                ),
            )
        )
        positive = PHYSICS_DT * active * (1.6 * supported + 0.55 * weak + 0.45 * pose_ok)
        cost = (
            PHYSICS_DT
            * active
            * (
                1.2 * ~supported
                + pose_gap.square()
                + swing_gap.square()
                + 1.25 * ((front - FRONT_M).clamp_min(0) / 0.20).square()
                + 1.8 * ((REAR_M - rear).clamp_min(0) / 0.08).square()
            )
        )
        self.positive.add_(positive)
        self.cost.add_(cost)
        return positive - cost

    def quality(self):
        seen = self.samples.clamp_min(1)
        front = ((self.front_high - FRONT_M).clamp_min(0) / 0.15).square()
        rear = ((0.08 - self.rear_low).clamp_min(0) / 0.05).square()
        return 0.55 * self.support / seen + 0.25 * self.raised / seen + 0.20 / (1 + front + rear)

    def ended(self, *, done, ready):
        first = done & (self.first >= 0)
        elapsed = done & self.expired
        values = (
            first,
            elapsed,
            elapsed & ~ready,
            *(
                torch.where(done, x, 0)
                for x in (
                    self.samples,
                    self.support,
                    self.raised,
                    self.policy_steps,
                    self.edge_drop,
                    self.positive,
                    self.cost,
                )
            ),
        )
        seen = self.samples.clamp_min(1)
        samples = (
            self.first * PHYSICS_DT,
            self.length,
            self.support / seen,
            self.raised / seen,
            self.air_peak,
            self.front_high,
            self.rear_low,
            self.forward_peak,
        )
        return values, samples, (first, elapsed, first, first, first, first, first, first)


def summary(row):
    started, elapsed, seen = (row[k] for k in ("hold_started", "hold_elapsed", "hold_observed_ms"))
    return {
        **{k: row[k] for k in FIELDS},
        "hold_success_rate": row["stood"] / row["impact"] if row["impact"] else None,
        "hold_raw_support_fraction": row["hold_support_ms"] / seen if seen else None,
        "hold_raised_fraction": row["hold_raised_ms"] / seen if seen else None,
        "policy_transitions_per_started": row["hold_policy_transitions"] / started
        if started
        else None,
        "hold_aborted": started - elapsed,
    }


def validate_counts(row):
    if not (
        0
        <= row["stood"]
        <= row["hold_elapsed"]
        <= row["hold_started"]
        <= row["underbody_load_50ms"]
        and row["hold_elapsed"] == row["stood"] + row["hold_failed"]
        and row["hold_edge_drop_count"] <= row["safety_ended"]
        and all(0 <= row[k] == int(row[k]) for k in FIELDS[:-2])
        and row["hold_elapsed"] * WAIT_MS[0]
        <= row["hold_observed_ms"]
        <= row["hold_started"] * WAIT_MS[1]
        and max(row["hold_support_ms"], row["hold_raised_ms"]) <= row["hold_observed_ms"]
        and row["hold_policy_transitions"] <= row["hold_started"] * (WAIT_MS[1] // 10)
        and min(row["hold_positive_reward_sum"], row["hold_cost_sum"]) >= 0
    ):
        raise ValueError("Stair handoff hold counters differ")
