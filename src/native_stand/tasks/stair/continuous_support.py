"""Post-edge rise shaping, in the physics clock and using measured wheel support."""

import torch

from .motion_receive import MotionReceive
from .short_tread import (
    FIRST_TREAD_DRIFT_COST_MAX,
    FIRST_TREAD_DRIFT_COST_PER_M,
    FIRST_TREAD_SLACK_M,
)
from .spec import (
    ATOMIC_STAND_HEIGHT,
    ATTITUDE_GUARD_PITCH_RAD,
    ATTITUDE_GUARD_ROLL_RAD,
    CONTACT_MIN_N,
    NEW_STAIR_SECONDS,
    PHYSICS_DT,
    SHORT_TREAD_FRONT_TARGET_M,
    SHORT_TREAD_LENGTH_M,
    SHORT_TREAD_REAR_MARGIN_M,
    STAND_HEIGHT,
    STAND_TICKS,
)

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
IMPACT_TIMING_FIELDS = (
    "whole_clear_count",
    "impact_to_whole_clear_sum_s",
    "supported_clear_count",
    "impact_to_supported_clear_sum_s",
    "impact_to_stand_count",
    "impact_to_stand_sum_s",
    "impact_to_stance_entry_sum_s",
    "impact_to_stand_within_1s",
)
ROLLING_FINISH_FIELDS = ("stood_moving_forward", "stance_forward_speed_sum_mps")
EDGE_CATCH_FIELDS = (
    "impact_to_wheel_clear_count",
    "impact_to_wheel_clear_sum_s",
    "main_tread_load_held",
    "impact_to_main_tread_load_sum_s",
    "aux_tread_load_held",
    "impact_to_aux_tread_load_sum_s",
    "main_tread_load_first",
    "aux_tread_load_first",
    "simultaneous_tread_load",
    "aux_tread_load_after_grace_sum_s",
    "left_main_tread_impulse_sum_Ns",
    "right_main_tread_impulse_sum_Ns",
    "guide_tread_impulse_sum_Ns",
    "chassis_tread_impulse_sum_Ns",
    "other_tread_impulse_sum_Ns",
)
SHORT_TREAD_STOP_FIELDS = (
    "stood_in_050m",
    "attitude_guard_triggered",
    "wheel_clear_to_main_load_count",
    "wheel_clear_to_main_load_sum_s",
    "stand_whole_front_rel_edge_sum_m",
    "post_clear_front_advance_count",
    "post_clear_front_advance_sum_m",
    "handoff_delay_count",
    "handoff_delay_sum_s",
    "stand_forward_speed_sum_mps",
    "speed_12_16_impact",
    "speed_12_16_crossed",
    "speed_12_16_stood",
    "speed_12_16_in_050m",
    "speed_16_19_impact",
    "speed_16_19_crossed",
    "speed_16_19_stood",
    "speed_16_19_in_050m",
    "speed_19_22_impact",
    "speed_19_22_crossed",
    "speed_19_22_stood",
    "speed_19_22_in_050m",
)
WAIT_RATE = 1.25
STALL_RATE = 0.65
BODY_LOAD_FRACTION = 0.60
MAIN_SUPPORT_SHARE = 0.70
BODY_LOAD_TICKS = 60
IMPACT_STAND_TARGET_S = 1.0
AUX_LOAD_FRACTION = 0.20
AUX_LOAD_TICKS = 40
CATCH_WINDOW_TICKS = 750


class EdgeCatch:
    """Measure who supports the robot and move alignment credit up to the edge."""

    def __init__(self, age):
        self.wheel_clear = torch.full_like(age, -1)
        self.near_clear = self.wheel_clear.clone()
        self.main_onset = self.wheel_clear.clone()
        self.aux_onset = self.wheel_clear.clone()
        self.main_dwell = torch.zeros_like(age)
        self.aux_dwell = self.main_dwell.clone()
        self.aux_after_grace = self.main_dwell.clone()
        self.best_pose = torch.zeros_like(age, dtype=torch.float32)
        self.impulse = self.best_pose.new_zeros(len(age), 5)

    def reset(self, ids):
        for value in (self.wheel_clear, self.near_clear, self.main_onset, self.aux_onset):
            value[ids] = -1
        for value in (
            self.main_dwell,
            self.aux_dwell,
            self.aux_after_grace,
            self.best_pose,
            self.impulse,
        ):
            value[ids] = 0

    def observe(self, sample, *, tick, measured, valid, wheel_over, pose, share):
        from .progress import wide_narrow

        force = sample["wheel_top_N"]
        main = force.sum(-1)
        guide, chassis, other = (
            sample["guide_top_N"],
            sample["chassis_top_N"],
            sample["other_tread_top_N"],
        )
        aux = guide + chassis
        weight = sample["body_weight_N"]
        self.impulse.add_(
            PHYSICS_DT
            * torch.where(
                measured[:, None],
                torch.cat((force, torch.stack((guide, chassis, other), -1)), -1),
                0,
            )
        )
        crossed = measured & wheel_over
        self.wheel_clear.copy_(
            torch.where(crossed & (self.wheel_clear < 0), tick, self.wheel_clear)
        )
        carries = (
            crossed
            & (force.amin(-1) >= 2)
            & (main >= BODY_LOAD_FRACTION * weight)
            & (share >= MAIN_SUPPORT_SHARE)
        )
        aux_fraction = aux / weight
        self.main_dwell.copy_(torch.where(carries, self.main_dwell + 1, 0))
        self.aux_dwell.copy_(
            torch.where(measured & (aux_fraction >= AUX_LOAD_FRACTION), self.aux_dwell + 1, 0)
        )
        aux_held = self.aux_dwell >= AUX_LOAD_TICKS
        self.aux_after_grace.add_(aux_held)
        main_held = self.main_dwell >= BODY_LOAD_TICKS
        first_main = main_held & (self.main_onset < 0)
        first_aux = aux_held & (self.aux_onset < 0)
        # Compare the start of each proven stretch, rather than detections
        # with different dwell lengths (60 ms vs 40 ms).
        self.main_onset.copy_(torch.where(first_main, tick - self.main_dwell + 1, self.main_onset))
        self.aux_onset.copy_(torch.where(first_aux, tick - self.aux_dwell + 1, self.aux_onset))

        # Near the edge, both wheels must be high enough to clear it and no
        # longer pushing on the riser. Geometry can permit aligning the body;
        # it cannot stand in for actual load. Farther along the top the same
        # score is available only for a short window from the first opportunity.
        rear = ((sample["wheel_rear_rel_edge_m"] + 0.030) / 0.025).clamp(0, 1)
        bottom = ((sample["wheel_bottom_rel_tread_m"] + 0.010) / 0.010).clamp(0, 1)
        unblocked = sample["wheel_riser_N"].amax(-1) < CONTACT_MIN_N
        ready = (rear * bottom).amin(-1) * (valid & unblocked)
        new_ready = (ready > 0) & (self.near_clear < 0)
        self.near_clear.copy_(torch.where(new_ready, tick, self.near_clear))
        since_ready = (tick - self.near_clear).clamp_min(0)
        time_to_entry = IMPACT_STAND_TARGET_S - STAND_TICKS * PHYSICS_DT
        late = (tick * PHYSICS_DT - time_to_entry).clamp_min(0)
        urgency = wide_narrow(late, 0.65, 0.23)
        support = (self.main_dwell / BODY_LOAD_TICKS).clamp_max(1) * share
        quality = pose * ready * (0.30 + 0.70 * support) * (since_ready <= CATCH_WINDOW_TICKS)
        best = torch.maximum(self.best_pose, quality)
        reward = (
            1.6
            * (best - self.best_pose)
            * urgency
            * wide_narrow(since_ready * PHYSICS_DT, 0.50, 0.18)
        )
        self.best_pose.copy_(best)
        since_clear = (tick - self.wheel_clear).clamp_min(0) * PHYSICS_DT
        aux_first = (self.aux_onset >= 0) & (self.aux_onset <= self.main_onset)
        reward += (
            1.6
            * first_main
            * valid
            * urgency
            * wide_narrow(since_clear, 0.35, 0.12)
            * torch.where(aux_first, 0.5, 1.0)
        )
        excess = ((aux_fraction - AUX_LOAD_FRACTION) / (1.0 - AUX_LOAD_FRACTION)).clamp(0, 1)
        reward -= (2.25 * PHYSICS_DT) * valid * aux_held * excess
        return reward

    def ended_values(self, done):
        clear = done & (self.wheel_clear >= 0)
        main = done & (self.main_onset >= 0)
        aux = done & (self.aux_onset >= 0)
        return (
            clear,
            torch.where(clear, self.wheel_clear * PHYSICS_DT, 0),
            main,
            torch.where(main, self.main_onset * PHYSICS_DT, 0),
            aux,
            torch.where(aux, self.aux_onset * PHYSICS_DT, 0),
            main & (~aux | (self.main_onset < self.aux_onset)),
            aux & (~main | (self.aux_onset < self.main_onset)),
            main & aux & (self.main_onset == self.aux_onset),
            torch.where(done, self.aux_after_grace * PHYSICS_DT, 0),
            *(torch.where(done, x, 0) for x in self.impulse.unbind(-1)),
        )


class ShortTreadStop:
    """Support-gated braking, 0.50 m tread placement, and pitch/roll stability."""

    def __init__(self, age):
        f = torch.zeros(len(age), device=age.device)
        b = torch.zeros(len(age), dtype=torch.bool, device=age.device)
        self.clear_front_m = f.clone()
        self.clear_latched = b.clone()
        self.peak_advance_m = f.clone()
        self.peak_overshoot_m = f.clone()
        self.best_brake = f.clone()
        self.peak_pitch_cost = f.clone()
        self.peak_roll_cost = f.clone()
        self.attitude_guard_hit = b.clone()
        self.stand_forward = f.clone()
        self.handoff_ticks = torch.full_like(age, -1)
        self.last_whole_front_m = f.clone()
        self.last_whole_rear_m = f.clone()
        self.last_wheel_rear_min_m = f.clone()

    def reset(self, ids):
        self.handoff_ticks[ids] = -1
        for value in (
            self.clear_front_m,
            self.clear_latched,
            self.peak_advance_m,
            self.peak_overshoot_m,
            self.best_brake,
            self.peak_pitch_cost,
            self.peak_roll_cost,
            self.attitude_guard_hit,
            self.stand_forward,
            self.last_whole_front_m,
            self.last_whole_rear_m,
            self.last_wheel_rear_min_m,
        ):
            value[ids] = 0

    def observe(self, sample, *, tick, valid, wheel_over, standing, carries, foreground):
        from .progress import wide_narrow

        first_stair = valid & (self.handoff_ticks < 0)
        self.handoff_ticks.copy_(torch.where(first_stair, tick, self.handoff_ticks))

        front = sample["whole_front_rel_edge_m"]
        rear = sample["whole_rear_rel_edge_m"]
        wheel_rear_min = sample["wheel_rear_rel_edge_m"].amin(-1)
        self.last_whole_front_m.copy_(front)
        self.last_whole_rear_m.copy_(rear)
        self.last_wheel_rear_min_m.copy_(wheel_rear_min)

        first_clear = valid & wheel_over & ~self.clear_latched
        self.clear_front_m.copy_(torch.where(first_clear, front, self.clear_front_m))
        self.clear_latched |= first_clear

        forward = sample["speed_forward_mps"]
        lateral = (sample["planar_speed_mps"].square() - forward.square()).clamp_min(0).sqrt()
        self.stand_forward.copy_(torch.where(standing, self.stand_forward + forward, 0.0))

        # Active braking earns positive credit only once both main wheels clear
        # the edge and actually carry the robot under the body.
        supported = valid & wheel_over & carries & (foreground <= 0.14)
        brake_q = wide_narrow(forward.abs(), 0.60, 0.18) * wide_narrow(lateral, 0.28, 0.10)
        next_brake = torch.where(
            supported, torch.maximum(self.best_brake, brake_q), self.best_brake
        )
        reward = 2.0 * (next_brake - self.best_brake)
        self.best_brake.copy_(next_brake)
        reward = reward + (1.4 * PHYSICS_DT) * supported * (
            wide_narrow(forward.abs(), 0.45, 0.15) * wide_narrow(lateral, 0.25, 0.10)
        )

        # Monotonic high-water forward advance cost after wheel-clear.
        advance = (front - self.clear_front_m).clamp_min(0) * self.clear_latched
        next_advance = torch.where(
            valid & self.clear_latched,
            torch.maximum(self.peak_advance_m, advance),
            self.peak_advance_m,
        )
        old_drift = (
            FIRST_TREAD_DRIFT_COST_PER_M * (self.peak_advance_m - FIRST_TREAD_SLACK_M).clamp_min(0)
        ).clamp_max(FIRST_TREAD_DRIFT_COST_MAX)
        new_drift = (
            FIRST_TREAD_DRIFT_COST_PER_M * (next_advance - FIRST_TREAD_SLACK_M).clamp_min(0)
        ).clamp_max(FIRST_TREAD_DRIFT_COST_MAX)
        reward = reward - (new_drift - old_drift)
        self.peak_advance_m.copy_(next_advance)

        # Virtual 0.50 m second-riser boundary overshoot cost (2 cm margin -> 0.48 m).
        overshoot = (front - SHORT_TREAD_FRONT_TARGET_M).clamp_min(0) * self.clear_latched
        next_over = torch.where(
            valid & self.clear_latched,
            torch.maximum(self.peak_overshoot_m, overshoot),
            self.peak_overshoot_m,
        )
        old_over = (5.0 * self.peak_overshoot_m).clamp_max(3.5)
        new_over = (5.0 * next_over).clamp_max(3.5)
        reward = reward - (new_over - old_over)
        self.peak_overshoot_m.copy_(next_over)
        reward = reward - (1.2 * PHYSICS_DT) * valid * self.clear_latched * (
            overshoot / 0.15
        ).clamp(0, 2.0)

        # Stronger pitch/roll stability barrier targeting firmware attitude guard.
        pitch, roll = sample["angles_rad"].abs().unbind(-1)
        pitch_hinge = ((pitch - 0.40).clamp_min(0) / 0.20).square().clamp_max(6.0)
        roll_hinge = ((roll - 0.22).clamp_min(0) / 0.15).square().clamp_max(6.0)
        reward = reward - (3.5 * PHYSICS_DT) * valid * (pitch_hinge + roll_hinge)
        p_cost = torch.where(
            valid, ((pitch - 0.50).clamp_min(0) / 0.35 * 2.5).clamp_max(2.5), self.peak_pitch_cost
        )
        next_p_cost = torch.maximum(self.peak_pitch_cost, p_cost)
        r_cost = torch.where(
            valid, ((roll - 0.30).clamp_min(0) / 0.20 * 2.0).clamp_max(2.0), self.peak_roll_cost
        )
        next_r_cost = torch.maximum(self.peak_roll_cost, r_cost)
        reward = reward - (next_p_cost - self.peak_pitch_cost) - (next_r_cost - self.peak_roll_cost)
        self.peak_pitch_cost.copy_(next_p_cost)
        self.peak_roll_cost.copy_(next_r_cost)
        guard_now = valid & (
            (pitch >= ATTITUDE_GUARD_PITCH_RAD) | (roll >= ATTITUDE_GUARD_ROLL_RAD)
        )
        first_guard = guard_now & ~self.attitude_guard_hit
        self.attitude_guard_hit |= guard_now
        reward = reward - 2.0 * first_guard
        return reward

    def terminal(self, p, *, done, valid_stand, edge_catch):
        from .progress import wide_narrow

        in_050m = (
            valid_stand
            & (self.last_whole_front_m <= SHORT_TREAD_LENGTH_M)
            & (self.last_whole_rear_m >= 0.0)
            & (self.last_wheel_rear_min_m >= SHORT_TREAD_REAR_MARGIN_M)
        )
        mean_forward = self.stand_forward / p.hold.clamp_min(1)
        front_excess = (self.last_whole_front_m - SHORT_TREAD_FRONT_TARGET_M).clamp_min(0)
        rear_deficit = (SHORT_TREAD_REAR_MARGIN_M - self.last_wheel_rear_min_m).clamp_min(0)
        place_quality = wide_narrow(front_excess, 0.20, 0.06) * wide_narrow(
            rear_deficit, 0.05, 0.02
        )
        stop_quiet = wide_narrow(mean_forward.abs(), 0.25, 0.08)
        bonus = (2.0 * place_quality + 2.5 * in_050m + 0.8 * stop_quiet) * valid_stand
        clear_and_load = done & (edge_catch.wheel_clear >= 0) & (edge_catch.main_onset >= 0)
        clear_to_load_s = (edge_catch.main_onset - edge_catch.wheel_clear).clamp_min(0) * PHYSICS_DT
        cleared = done & self.clear_latched
        handed = done & (self.handoff_ticks >= 0)
        v = p.impact_speed
        impacted = done & p.impact
        b1 = impacted & (v >= 1.2) & (v < 1.6)
        b2 = impacted & (v >= 1.6) & (v < 1.9)
        b3 = impacted & (v >= 1.9) & (v <= 2.2)
        stats = (
            in_050m,
            done & self.attitude_guard_hit,
            clear_and_load,
            torch.where(clear_and_load, clear_to_load_s, 0.0),
            torch.where(valid_stand, self.last_whole_front_m, 0.0),
            cleared,
            torch.where(cleared, self.peak_advance_m, 0.0),
            handed,
            torch.where(handed, self.handoff_ticks * PHYSICS_DT, 0.0),
            torch.where(valid_stand, mean_forward, 0.0),
            b1,
            b1 & p.crossed,
            b1 & valid_stand,
            b1 & in_050m,
            b2,
            b2 & p.crossed,
            b2 & valid_stand,
            b2 & in_050m,
            b3,
            b3 & p.crossed,
            b3 & valid_stand,
            b3 & in_050m,
        )
        return bonus, stats


class ContinuousSupport:
    def __init__(
        self,
        age,
        *,
        atomic=False,
        impact_timing=False,
        rolling_finish=False,
        post_clear_timing=False,
        edge_catch=False,
        short_tread_stop=False,
        receive_levels=0,
        receive_dense=False,
        receive_symmetric=False,
        receive_early=False,
        receive_quick_tuck=False,
        receive_settle=False,
        receive_hold=False,
    ):
        if rolling_finish and not (atomic and impact_timing):
            raise ValueError("Stair rolling finish requires atomic body support and impact timing")
        if post_clear_timing and not rolling_finish:
            raise ValueError("Stair post-clear timing requires a rolling finish")
        if edge_catch and (
            not (rolling_finish or short_tread_stop or receive_levels) or post_clear_timing
        ):
            raise ValueError("Stair edge catch replaces the rolling post-clear reward")
        if short_tread_stop and (rolling_finish or not (atomic and impact_timing and edge_catch)):
            raise ValueError(
                "Short-tread stop Stair requires atomic edge-catch without the rolling bonus"
            )
        self.atomic = atomic
        self.impact_timing = impact_timing
        self.rolling_finish = rolling_finish
        self.post_clear_timing = post_clear_timing
        self.edge_catch = EdgeCatch(age) if edge_catch else None
        self.short_tread_stop = ShortTreadStop(age) if short_tread_stop else None
        self.motion_receive = (
            MotionReceive(
                age,
                receive_levels,
                dense=receive_dense,
                symmetric=receive_symmetric,
                early=receive_early,
                quick_tuck=receive_quick_tuck,
                settle=receive_settle,
                hold=receive_hold,
            )
            if receive_levels
            else None
        )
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
        if self.impact_timing:
            self.impact_ticks = torch.zeros_like(age)
            self.whole_clear = self.edge.clone()
            self.supported_clear = self.edge.clone()
        if self.rolling_finish:
            self.stand_forward = torch.zeros_like(age, dtype=torch.float32)
        if self.post_clear_timing:
            self.best_supported_pose = torch.zeros_like(age, dtype=torch.float32)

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
        if self.impact_timing:
            self.impact_ticks[ids] = 0
            self.whole_clear[ids] = -1
            self.supported_clear[ids] = -1
        if self.rolling_finish:
            self.stand_forward[ids] = 0
        if self.post_clear_timing:
            self.best_supported_pose[ids] = 0
        if self.edge_catch is not None:
            self.edge_catch.reset(ids)
        if self.short_tread_stop is not None:
            self.short_tread_stop.reset(ids)
        if self.motion_receive is not None:
            self.motion_receive.reset(ids)

    def observe(self, p, sample, *, valid, wheel_over, standing, touch):
        from .progress import wide_narrow

        crossed = valid & wheel_over
        new_edge = crossed & (self.edge < 0)
        self.edge.copy_(torch.where(new_edge, p.stair_ticks, self.edge))
        active = valid & (self.edge >= 0)
        elapsed = (p.stair_ticks - self.edge).clamp_min(0) * PHYSICS_DT

        force = sample["wheel_top_N"]
        support = (force.amin(-1) / 25).clamp(0, 1) * crossed
        main_load = force.sum(-1)
        non_main = sample["other_up_N"]
        if self.edge_catch is not None:
            # Keep support still on the approach in the share denominator. A
            # net vector must not hide upward tread force offset by other contacts.
            tread = sample["guide_top_N"] + sample["chassis_top_N"] + sample["other_tread_top_N"]
            non_main = torch.maximum(non_main, tread)
        share = (main_load / (main_load + non_main).clamp_min(1)).clamp(0, 1)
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
            if self.edge_catch is None:
                reward += new_load * (0.75 + 1.10 * torch.exp(-elapsed / 0.65))
        if self.impact_timing:
            # Start at the first collision tick, including the transport up
            # to the next policy tick when Stair actually owns the actuator.
            self.impact_ticks.add_(p.impact & ~touch)
            whole = crossed & (sample["whole_rear_rel_edge_m"] >= 0)
            self.whole_clear.copy_(
                torch.where(whole & (self.whole_clear < 0), self.impact_ticks, self.whole_clear)
            )
            supported = whole & (self.body_dwell >= BODY_LOAD_TICKS) & (foreground <= 0.10)
            first_support = supported & (self.supported_clear < 0)
            self.supported_clear.copy_(
                torch.where(first_support, self.impact_ticks, self.supported_clear)
            )
            # Small early signal only for a complete over-edge, supported
            # state. The stronger speed objective pays after the full hold.
            reward += 0.8 * torch.exp(-self.impact_ticks * (PHYSICS_DT / 0.85)) * first_support
            if self.post_clear_timing:
                # The whole-clear clock cannot restart. The impact clock also
                # discounts a late clearance, even if reloading is then fast.
                age = (self.impact_ticks - self.whole_clear) * PHYSICS_DT
                entry_target = IMPACT_STAND_TARGET_S - STAND_TICKS * PHYSICS_DT
                late = (self.impact_ticks * PHYSICS_DT - entry_target).clamp_min(0)
                urgency = wide_narrow(late, 0.90, 0.35)
                reward += 0.8 * urgency * wide_narrow(age, 0.35, 0.12) * first_support
                # Only a new supported pose pays. Standing motion and load
                # transfer can overlap, but a wheel tap or another rock cycle
                # cannot buy an earlier credit or reset the best pose.
                alignment = lifted * level * wide_narrow(sample["tilt_speed_rad_s"], 0.85, 0.25)
                best = torch.maximum(self.best_supported_pose, alignment * supported)
                reward += (
                    1.6 * urgency * wide_narrow(age, 0.55, 0.18) * (best - self.best_supported_pose)
                )
                self.best_supported_pose.copy_(best)
            if self.edge_catch is not None:
                smooth = wide_narrow(sample["tilt_speed_rad_s"], 0.85, 0.25)
                pose = (0.45 * lifted + 0.30 * level * smooth + 0.25 * central) * (
                    (pitch < 0.85) & (roll < 0.55)
                )
                reward += self.edge_catch.observe(
                    sample,
                    tick=self.impact_ticks,
                    measured=p.impact & ~p.contact_fault,
                    valid=valid,
                    wheel_over=wheel_over,
                    pose=pose,
                    share=share,
                )
            if self.short_tread_stop is not None:
                reward += self.short_tread_stop.observe(
                    sample,
                    tick=self.impact_ticks,
                    valid=valid,
                    wheel_over=wheel_over,
                    standing=standing,
                    carries=carries,
                    foreground=foreground,
                )
            if self.motion_receive is not None:
                reward += self.motion_receive.observe(
                    sample,
                    tick=self.impact_ticks,
                    level=p.course_level,
                    valid=valid,
                    wheel_over=wheel_over,
                    carries=carries,
                    foreground=foreground,
                    touch=touch,
                    anchor_length=p.anchor_length,
                    share=share,
                )
                standing = self.motion_receive.present
        if self.rolling_finish:
            self.stand_forward.copy_(
                torch.where(standing, self.stand_forward + sample["speed_forward_mps"], 0.0)
            )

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
        # v12 pays the larger clearance bonus only as genuine load accumulates.
        edge_bonus = (
            0.20
            if self.motion_receive is not None and self.motion_receive.landing is not None
            else 0.90
        )
        reward += edge_bonus * torch.exp(-(p.stair_ticks * PHYSICS_DT) / 0.9) * new_edge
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

    def terminal(self, p, *, done, stood, trained, safety_end, controlled):
        time = p.stair_ticks * PHYSICS_DT
        delay = (p.stair_ticks - self.edge).clamp_min(0) * PHYSICS_DT
        failed = done & controlled & ~(stood | trained)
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
        if self.impact_timing:
            from .progress import wide_narrow

            impact_s = self.impact_ticks * PHYSICS_DT
            late = (impact_s - IMPACT_STAND_TARGET_S).clamp_min(0)
            bonus += (
                2 * wide_narrow(late, 1.40, 0.45) + 0.75 * torch.exp(-impact_s / 2)
            ) * valid_stand
            whole = done & (self.whole_clear >= 0)
            supported = done & (self.supported_clear >= 0)
            stance_entry = (self.impact_ticks - p.hold + 1).clamp_min(0) * PHYSICS_DT
            confirm_tick = (
                self.motion_receive.confirmation_tick(self.impact_ticks)
                if self.motion_receive is not None
                else self.impact_ticks
            )
            result += (
                whole,
                torch.where(whole, self.whole_clear * PHYSICS_DT, 0.0),
                supported,
                torch.where(supported, self.supported_clear * PHYSICS_DT, 0.0),
                valid_stand,
                torch.where(valid_stand, confirm_tick * PHYSICS_DT, 0.0),
                torch.where(valid_stand, stance_entry, 0.0),
                valid_stand & (confirm_tick <= round(IMPACT_STAND_TARGET_S / PHYSICS_DT)),
            )
        if self.rolling_finish:
            # Choice is evaluated only after the supported dwell. A stable
            # stop may pass, but retaining useful forward speed wins a small
            # bonus which saturates instead of pushing a departing robot faster.
            forward = self.stand_forward / p.hold.clamp_min(1)
            preferred = (0.80 - forward).clamp_min(0)
            bonus += 0.65 * wide_narrow(preferred, 0.65, 0.25) * valid_stand
            result += (valid_stand & (forward >= 0.35), torch.where(valid_stand, forward, 0.0))
        if self.edge_catch is not None:
            result += self.edge_catch.ended_values(done)
        if self.short_tread_stop is not None:
            stop_bonus, stop_stats = self.short_tread_stop.terminal(
                p, done=done, valid_stand=valid_stand, edge_catch=self.edge_catch
            )
            bonus = bonus + stop_bonus
            result += stop_stats
        if self.motion_receive is not None:
            receive_bonus, receive_stats = self.motion_receive.terminal(
                p, tick=self.impact_ticks, done=done, ready=valid_stand, trained=trained
            )
            bonus = bonus + receive_bonus
            result += receive_stats
        return bonus - tail * failed, result
