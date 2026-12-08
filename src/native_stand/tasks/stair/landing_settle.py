"""V2 Stair landing forces, placement shaping, and only-once load milestones."""

import math

import torch

from . import handoff_hold
from .capability_v2 import LOAD_MS, REAR_M
from .spec import ATTITUDE_GUARD_PITCH_RAD, ATTITUDE_GUARD_ROLL_RAD, PHYSICS_DT

WARMUP_UPDATES = 40
SMOKE_UPDATES = 3
CRITIC_ONLY_UPDATES = SMOKE_UPDATES + WARMUP_UPDATES
FRONT_SOFT_M = 0.50
EARLY_TARGET_S = 0.70
AIR_GAP_M = 0.008
CHASSIS_FRACTION = 0.30
PROGRESS_MS = (10, 25, LOAD_MS)
PROGRESS_BONUS = (0.45, 0.65, 1.00)
FORWARD_COST_PER_S = 3.4
ACCELERATION_COST = 1.45
FRONT_COST_PER_M = 12.0
WEAK_WHEEL_PER_S = 2.4
BOUNCE_COST_PER_S = 6.0
HEIGHT_COST_PER_S = 4.0
PITCH_GROWTH_COST_PER_S = 2.5
REAR_COST_PER_S = 1.8
FIELDS = (
    "v2_first_support_count",
    "v2_load10_count",
    "v2_load25_count",
    "v2_chassis_guard_count",
    "v2_ready_within_700ms",
    "v2_front_cost_sum",
    "v2_airborne_cost_sum",
    "v2_pitch_growth_cost_sum",
    "v2_load_milestone_bonus_sum",
)
HISTOGRAMS = (
    ("impact_to_v2_first_support_s", 0.0, 0.01, "v2_first_support_count"),
    ("impact_to_v2_load50_s", 0.0, 0.01, "underbody_load_50ms"),
    ("v2_peak_front_m", -0.5, 0.01, "crossed"),
    ("v2_post_clear_peak_forward_mps", 0.0, 0.015, "crossed"),
    ("v2_longest_true_air_ms", -0.5, 1.0, "crossed"),
    ("v2_ready_rear_m", 0.0, 0.003, "stood"),
)


def reward_fields(*, hold=False):
    result = dict(
        receiver="motion_hold_025_pure_support_v2",
        dwell_ms=LOAD_MS,
        min_each_wheel_N=2.0,
        min_main_weight_fraction=0.60,
        min_main_support_share=0.70,
        wheel_rear_margin_m=REAR_M,
        pitch_barrier_rad=0.60,
        raw_load_window=True,
        load_progress_ms=list(PROGRESS_MS),
        load_milestone_bonus=list(PROGRESS_BONUS),
        ready_time_target_s=EARLY_TARGET_S,
        front_excess_threshold_m=FRONT_SOFT_M,
        front_cost_per_m=FRONT_COST_PER_M,
        forward_cost_per_s=FORWARD_COST_PER_S,
        positive_forward_increment_cost=ACCELERATION_COST,
        weak_wheel_load_reward_per_s=WEAK_WHEEL_PER_S,
        geometric_air_gap_m=AIR_GAP_M,
        geometric_air_cost_per_s=BOUNCE_COST_PER_S,
        height_overshoot_threshold_m=0.265,
        height_overshoot_cost_per_s=HEIGHT_COST_PER_S,
        landing_pitch_growth_cost_per_s=PITCH_GROWTH_COST_PER_S,
        rear_reserve_cost_per_s=REAR_COST_PER_S,
        chassis_guard_weight_fraction=CHASSIS_FRACTION,
        body_drop_height_m=0.11,
        engineering_critic_only_updates=SMOKE_UPDATES,
        post_smoke_critic_warmup_updates=WARMUP_UPDATES,
        end_training_on_support_even_if_not_motion_ready=False,
        tread_transfer_quick_tuck=True,
    )
    return {**result, **handoff_hold.reward_fields()} if hold else result


class Landing:
    def __init__(self, age, *, hold=False):
        self.window = handoff_hold.HoldWindow(age) if hold else None
        self.front_soft_m = handoff_hold.FRONT_M if hold else FRONT_SOFT_M
        f = torch.zeros_like(age, dtype=torch.float32)
        self.chassis_guard = torch.zeros_like(age, dtype=torch.bool)
        self.eligible = self.chassis_guard.clone()
        self.first_loaded = torch.full_like(age, -1)
        self.confirmed_at = self.first_loaded.clone()
        self.peak_dwell = torch.zeros_like(age)
        self.air_dwell = self.peak_dwell.clone()
        self.air_peak = self.peak_dwell.clone()
        self.peak_front = f.clone()
        self.peak_forward = f.clone()
        self.previous_pitch = f.clone()
        self.ready_rear = f.clone()
        self.front_cost = f.clone()
        self.air_cost = f.clone()
        self.tip_cost = f.clone()
        self.milestone_bonus = f.clone()

    def reset(self, ids):
        if self.window is not None:
            self.window.reset(ids)
        for timer in (self.first_loaded, self.confirmed_at):
            timer[ids] = -1
        for value in (
            self.chassis_guard,
            self.eligible,
            self.peak_dwell,
            self.air_dwell,
            self.air_peak,
            self.peak_front,
            self.peak_forward,
            self.previous_pitch,
            self.ready_rear,
            self.front_cost,
            self.air_cost,
            self.tip_cost,
            self.milestone_bonus,
        ):
            value[ids] = 0

    def observe(
        self, sample, *, tick, valid, clear, new_clear, clear_tick, supported, dwell, share
    ):
        from .progress import wide_narrow

        front = sample["whole_front_rel_edge_m"]
        rear = sample["wheel_rear_rel_edge_m"].amin(-1)
        bottom = sample["wheel_bottom_rel_tread_m"]
        height = sample["body_height_rel_tread_m"]
        weight = sample["body_weight_N"]
        loads = sample["wheel_top_N"]
        forward = sample["speed_forward_mps"].clamp_min(0)
        pitch = sample["angles_rad"][:, 0]
        after = valid & clear
        self.first_loaded.copy_(
            torch.where(supported & (self.first_loaded < 0), tick, self.first_loaded)
        )
        chassis = torch.maximum(sample["chassis_top_N"], sample["chassis_up_N"])
        self.chassis_guard |= after & ((chassis >= CHASSIS_FRACTION * weight) | (height < 0.11))
        self.eligible.copy_((dwell >= LOAD_MS) & supported & (rear >= REAR_M))
        self.confirmed_at.copy_(
            torch.where(
                self.eligible, torch.where(self.confirmed_at < 0, tick, self.confirmed_at), -1
            )
        )
        self.ready_rear.copy_(torch.where(self.eligible, rear, self.ready_rear))

        # Pace the same climb from real support, paid only once at each record.
        peak = torch.maximum(self.peak_dwell, dwell)
        time_s = tick * PHYSICS_DT
        from_clear_s = (tick - clear_tick).clamp_min(0) * PHYSICS_DT
        timing = 0.55 * wide_narrow(from_clear_s, 0.32, 0.12) + 0.45 * wide_narrow(
            time_s, 0.80, 0.32
        )
        progress = torch.zeros_like(front)
        for ms, bonus in zip(PROGRESS_MS, PROGRESS_BONUS, strict=True):
            progress += bonus * ((self.peak_dwell < ms) & (peak >= ms))
        progress *= timing
        self.peak_dwell.copy_(peak)
        self.milestone_bonus.add_(progress)

        # First valid load is useful. Scale each term to the reset readback
        # weight, and never let landing impulse peaks alone dominate the score.
        weak = (loads.amin(-1) / (0.24 * weight)).clamp(0, 1) * share * after
        low_speed = wide_narrow(sample["speed_forward_mps"], 0.52, 0.16)
        ready_pose = wide_narrow(height - 0.25, 0.08, 0.03)
        feedback = PHYSICS_DT * weak * (WEAK_WHEEL_PER_S + 1.2 * low_speed + 0.6 * ready_pose)

        # Increasing cost even beyond the virtual placement target. Measure
        # only new front high water; reversing cannot refund the overshoot.
        base_front = torch.where(new_clear, front, self.peak_front)
        peak_front = torch.where(after, torch.maximum(base_front, front), self.peak_front)
        old_excess = (base_front - self.front_soft_m).clamp_min(0)
        new_excess = (peak_front - self.front_soft_m).clamp_min(0)
        if self.window is not None:
            old_excess = torch.where(new_clear, 0, old_excess)
        drift = FRONT_COST_PER_M * (new_excess - old_excess) * (1 + 3 * (new_excess + old_excess))
        self.peak_front.copy_(peak_front)
        self.front_cost.add_(drift)
        self.peak_forward.copy_(torch.maximum(self.peak_forward, forward * after))
        reserve = (
            REAR_COST_PER_S * PHYSICS_DT * after * ((REAR_M - rear).clamp_min(0) / 0.08).square()
        )

        # Only penalize the growing magnitude of signed nose-down tilt, and
        # taper in as the first wheel approaches the top. Do not punish recovery.
        near = ((bottom.amax(-1) + 0.08) / 0.08).clamp(0, 1) * (
            (sample["wheel_front_rel_edge_m"].amax(-1) + 0.12) / 0.12
        ).clamp(0, 1)
        nose_down = (-pitch).clamp_min(0)
        tipping = (nose_down - self.previous_pitch).clamp_min(0) / PHYSICS_DT
        self.previous_pitch.copy_(nose_down)
        tip_cost = (
            PITCH_GROWTH_COST_PER_S
            * PHYSICS_DT
            * valid
            * torch.maximum(near, after.to(near.dtype))
            * (
                (tipping / 3).square()
                + ((nose_down - math.radians(12)).clamp_min(0) / 0.30).square()
            )
        )
        self.tip_cost.add_(tip_cost)

        # Isaac uses its own contact geometry. A small load-only flash still
        # resets the raw success clock but does not earn an air penalty.
        airborne = (
            after
            & (self.first_loaded >= 0)
            & (loads.amax(-1) < 2.0)
            & (bottom.amin(-1) > AIR_GAP_M)
        )
        self.air_dwell.copy_(torch.where(airborne, self.air_dwell + 1, 0))
        self.air_peak.copy_(torch.maximum(self.air_peak, self.air_dwell))
        air_cost = (
            BOUNCE_COST_PER_S * PHYSICS_DT * airborne * (1 + bottom.amin(-1).clamp_min(0) / 0.03)
        )
        self.air_cost.add_(air_cost)
        over_h = (
            HEIGHT_COST_PER_S
            * PHYSICS_DT
            * after
            * ((height - 0.265).clamp_min(0) / 0.035).square()
        )
        chassis_cost = 4.0 * PHYSICS_DT * after * (chassis / weight).clamp(0, 1)
        rising = (sample["vertical_speed_mps"] - 0.28).clamp_min(0)
        rebound_cost = 1.8 * PHYSICS_DT * weak * (rising / 0.38).square()
        waiting = 0
        if self.window is not None:
            pitch_abs, roll_abs = sample["angles_rad"].abs().unbind(-1)
            hold_valid = (
                valid
                & ~self.chassis_guard
                & ((pitch_abs < ATTITUDE_GUARD_PITCH_RAD) & (roll_abs < ATTITUDE_GUARD_ROLL_RAD))
            )
            waiting = self.window.observe(
                sample,
                tick=tick,
                valid=hold_valid,
                eligible=self.eligible,
                supported=supported,
                airborne=airborne,
                weak=weak,
            )
        return (
            progress
            + feedback
            - drift
            - reserve
            - tip_cost
            - air_cost
            - over_h
            - chassis_cost
            - rebound_cost
            + waiting
        )

    def ended(self, *, done, ready, crossed, load50_tick):
        first = done & (self.first_loaded >= 0)
        load50 = done & (load50_tick >= 0)
        mask = (first, load50, crossed, crossed, crossed, ready)
        confirmed_at = (
            self.confirmed_at if self.window is None else self.window.first + self.window.length
        )
        stats = (
            first,
            done & (self.peak_dwell >= PROGRESS_MS[0]),
            done & (self.peak_dwell >= PROGRESS_MS[1]),
            done & self.chassis_guard,
            ready & (confirmed_at * PHYSICS_DT <= EARLY_TARGET_S),
            *(
                torch.where(done, x, 0)
                for x in (
                    self.front_cost,
                    self.air_cost,
                    self.tip_cost,
                    self.milestone_bonus,
                )
            ),
        )
        samples = (
            self.first_loaded * PHYSICS_DT,
            load50_tick * PHYSICS_DT,
            self.peak_front,
            self.peak_forward,
            self.air_peak,
            self.ready_rear,
        )
        if self.window is not None:
            values, observed, included = self.window.ended(done=done, ready=ready)
            return (*stats, *values), (*samples, *observed), (*mask, *included)
        return stats, samples, mask
