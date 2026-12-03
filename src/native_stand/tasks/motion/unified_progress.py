"""Causal v3 outcomes and ordinary PPO window reducers."""

from __future__ import annotations

import torch

from . import unified_level as u

METRICS = (
    "brake_n",
    "brake_s",
    "brake_forward_travel_m",
    "total_brake_travel_m",
    "tail_vx_abs_mps",
    "rise_n",
    "rise_s",
    "released_n",
    "no_body_hit",
    "touch_n",
    "drop_time_s",
    "drop_time_n",
    "drop_within_1s",
    "drop_within_1p2s",
    "drop_within_1p7s",
    "compression_min_leg_m",
    "peak_main_wheel_load_n",
    "freefall_mode",
    "injected_mode",
    "drop_freefall_1s",
    "drop_injected_1s",
    "fall_equivalent_m",
    "threshold_12_n",
    "threshold_15_n",
    "threshold_20_n",
    "hit_12_n",
    "hit_15_n",
    "hit_20_n",
    "launch_12_s",
    "launch_15_s",
    "launch_20_s",
    "launch_12_m",
    "launch_15_m",
    "launch_20_m",
    "entry_12_s",
    "entry_15_s",
    "entry_20_s",
    "entry_12_m",
    "entry_15_m",
    "entry_20_m",
)
POSE_COLUMNS = (
    "pitch_rms_rad",
    "roll_rms_rad",
    "pitch_peak_rad",
    "roll_peak_rad",
    "hip_mirror_rms_rad",
    "active_mirror_rms_rad",
    "actual_yaw_gain",
    "world_drift_peak_mps",
)
OUTCOME_METRICS = ("tail_brake_ready_fraction", "last_100ms_vx_mae_mps")
TURN_COLUMNS = ("seen_episodes", "pitch_peak_rad", "roll_peak_rad")


class Progress:
    def __init__(
        self,
        count,
        *,
        device,
        progressive=False,
        outcome=False,
        complete_matrix=False,
        zero_speed=False,
        maneuver=False,
    ):
        def f(*cols):
            return torch.zeros((count, *cols), device=device)

        self.progressive = progressive
        self.outcome = outcome
        self.complete_matrix = complete_matrix
        self.zero_speed = zero_speed
        self.maneuver = maneuver
        self.brake_tick = torch.full((count,), -1, device=device, dtype=torch.long)
        self.rise_tick = self.brake_tick.clone()
        self.launch_tick = self.brake_tick.clone()
        self.height_tick = self.brake_tick.clone()
        self.touch_ms = self.brake_tick.clone()
        self.start_tick = self.brake_tick.clone()
        self.settle_ms = self.brake_tick.clone()
        self.brake_streak = self.brake_tick.clone().zero_()
        self.rise_streak = self.brake_streak.clone()
        self.drop_streak = self.brake_streak.clone()
        self.tail_good = self.brake_streak.clone()
        self.tail_count = self.brake_streak.clone()
        self.speed_streak = f(3).long()
        self.hit_tick = self.speed_streak.clone().fill_(-1)
        self.hit_x = f(3)
        self.speed_thresholds = f().new_tensor([1.2, 1.5, 2.0])
        self.launch_x = f()
        self.brake_x = f()
        self.travel = f()
        self.last_x = f()
        self.body_hit = f().bool()
        self.impact_max = f()
        self.leg_min = f().fill_(float("inf"))
        self.load = f(2)
        self.peak_pose = f(2)
        self.pose_sum = f(4)
        self.yaw_signal = f(2)
        self.drift_peak = f()
        self.tail_vx_sum = f()
        self.tail_last_vx_sum = f() if outcome else None
        if zero_speed:
            self.scored_drift_peak = f()
            self.brake_tail_peak = f()
        if maneuver:
            self.drift_limit = f(2).new_tensor([u.ZERO_SPEED_MPS, u.matrix.DR_STAND_PEAK_MPS])
            self.drift_over = f(2)
            self.drift_run = f(2)
            self.drift_longest = f(2)
        if outcome:
            self.turn_counts = f(2)
            self.turn_peaks = f(2, 2)
        self.release_height = f()
        self.injected = f().bool()

    def reset(self, ids, tick, position):
        for x in (
            self.brake_tick,
            self.rise_tick,
            self.launch_tick,
            self.height_tick,
            self.touch_ms,
            self.settle_ms,
            self.hit_tick,
        ):
            x[ids] = -1
        for x in (
            self.brake_streak,
            self.rise_streak,
            self.drop_streak,
            self.tail_good,
            self.tail_count,
            self.speed_streak,
            self.hit_x,
            self.launch_x,
            self.brake_x,
            self.travel,
            self.body_hit,
            self.impact_max,
            self.load,
            self.peak_pose,
            self.pose_sum,
            self.yaw_signal,
            self.drift_peak,
            self.tail_vx_sum,
            self.release_height,
            self.injected,
        ):
            x[ids] = 0
        self.leg_min[ids] = float("inf")
        self.start_tick[ids] = tick
        self.last_x[ids] = position
        if self.zero_speed:
            self.scored_drift_peak[ids] = 0
            self.brake_tail_peak[ids] = 0
        if self.maneuver:
            self.drift_over[ids] = 0
            self.drift_run[ids] = 0
            self.drift_longest[ids] = 0
        if self.outcome:
            self.tail_last_vx_sum[ids] = 0
            self.turn_counts[ids] = 0
            self.turn_peaks[ids] = 0

    def native(self, ids, tick, load, body_hit):
        fresh = tick > self.start_tick[ids]
        self.load[ids] = torch.where(fresh[:, None], load, 0)
        touched = (self.touch_ms[ids] < 0) & (load > 2).any(-1) & fresh
        self.touch_ms[ids] = torch.where(touched, tick, self.touch_ms[ids])
        self.body_hit[ids] |= body_hit & fresh
        self.impact_max[ids] = torch.maximum(
            self.impact_max[ids], torch.where(fresh, load.sum(-1), 0)
        )

    def asymmetric(self, axis, tick):
        air, buffer = u.cushion_window(self.touch_ms, tick)
        brakes = ((axis == u.BRAKE) | (axis == u.LAUNCH)) & (self.brake_tick < 0)
        asymmetric = brakes | ((axis == u.DROP) & (air | buffer))
        if self.complete_matrix:
            asymmetric |= (axis == u.DROP) & (self.settle_ms < 0)
        if self.outcome:
            age_ms = tick - self.start_tick
            asymmetric |= (
                (axis == u.TURN)
                & (age_ms < 1000 * u.TURN_RECOVERED_S)
                & (age_ms >= 1000 * u.TURN_ENTER_S)
            )
        return asymmetric

    def observe(
        self,
        *,
        tick,
        step,
        axis,
        command,
        target,
        goals,
        valid,
        ended_bad,
        score_window,
        posture,
        height,
        clearance,
        linear,
        yaw_rate,
        position,
        weight,
        load,
    ):
        brake, launch, drop = axis == u.BRAKE, axis == u.LAUNCH, axis == u.DROP
        short = brake | launch | drop
        good = valid & ~ended_bad
        vx, vy = linear[:, 0], linear[:, 1]
        self.travel.add_(torch.where(short & valid, (position - self.last_x).clamp_min(0), 0))
        self.last_x.copy_(position)
        support = (load >= 2).all(-1) & (load.sum(-1) >= 0.60 * weight) & (clearance > 0)
        pose = (posture[:, :2].abs() <= u.ANGLE_PEAK).all(-1)
        brake_ready = (
            good
            & (brake | launch)
            & support
            & pose
            & ((height - 0.25).abs() <= 0.025)
            & (vx.abs() <= torch.where(brake, 0.08, 0.10))
            & (vy.abs() <= 0.15)
            & (posture[:, 9] <= torch.where(brake, 0.35, 0.40))
        )
        if self.zero_speed:
            # Relay brake acceptance and the launch controller's interlock are distinct.
            brake_ready = torch.where(
                brake,
                good
                & support
                & pose
                & ((height - 0.25).abs() <= 0.025)
                & (vx.abs() <= u.ZERO_SPEED_MPS)
                & (vy.abs() <= 0.15)
                & (posture[:, 9] <= 0.35),
                brake_ready,
            )
        self.brake_streak.copy_(torch.where(brake_ready, self.brake_streak + 1, 0))
        stopped = (self.brake_tick < 0) & (self.brake_streak >= torch.where(brake, 15, 10))
        self.brake_x.copy_(torch.where(stopped, self.travel, self.brake_x))
        self.brake_tick.copy_(torch.where(stopped, step, self.brake_tick))
        self.rise_tick.copy_(torch.where(stopped & launch, step, self.rise_tick))
        high_ready = (
            good
            & launch
            & (self.rise_tick >= 0)
            & support
            & pose
            & ((height - 0.40).abs() <= 0.015)
            & (vx.abs() <= 0.10)
            & (vy.abs() <= 0.15)
            & (posture[:, 9] <= 0.55)
        )
        self.rise_streak.copy_(torch.where(high_ready, self.rise_streak + 1, 0))
        is_high = (self.rise_streak >= 6) & (self.height_tick < 0)
        self.height_tick.copy_(torch.where(is_high, step, self.height_tick))
        release = (self.launch_tick < 0) & (self.rise_tick >= 0) & (self.rise_streak >= 6)
        release &= step - self.rise_tick >= 40
        self.launch_tick.copy_(torch.where(release, step, self.launch_tick))
        self.launch_x.copy_(torch.where(release, self.travel, self.launch_x))
        speed_hit = (
            good
            & launch
            & (self.launch_tick >= 0)
            & (step > self.launch_tick)
            & support
            & pose
            & ((height - 0.40).abs() <= 0.015)
        )
        speed_hit = speed_hit[:, None] & (vx[:, None] >= self.speed_thresholds)
        speed_hit &= target[:, :1] + 1e-5 >= self.speed_thresholds
        self.speed_streak.copy_(torch.where(speed_hit, self.speed_streak + 1, 0))
        new_hit = (self.hit_tick < 0) & (self.speed_streak >= 5)
        self.hit_tick.copy_(torch.where(new_hit, step[:, None], self.hit_tick))
        self.hit_x.copy_(torch.where(new_hit, self.travel[:, None], self.hit_x))
        tail = valid & brake & (step > u.SHORT_STEPS - 50)
        self.tail_count.add_(tail)
        tail_ready = brake_ready if self.outcome else brake_ready & (vx.abs() <= 0.05)
        self.tail_good.add_(tail & tail_ready)
        if self.zero_speed:
            self.brake_tail_peak.copy_(
                torch.maximum(self.brake_tail_peak, torch.where(tail, vx.abs(), 0))
            )
        self.tail_vx_sum.add_(torch.where(tail, vx.abs(), 0))
        if self.outcome:
            self.tail_last_vx_sum.add_(torch.where(tail & (step > u.SHORT_STEPS - 10), vx.abs(), 0))

        contact_age = tick - self.touch_ms
        contacted = drop & valid & (self.touch_ms >= 0)
        self.leg_min.copy_(
            torch.where(
                contacted, torch.minimum(self.leg_min, posture[:, 2:4].amin(-1)), self.leg_min
            )
        )
        drop_ready = (
            contacted
            & good
            & (contact_age >= u.BUFFER_MS)
            & support
            & pose
            & ~self.body_hit
            & ((height - goals).abs() <= 0.02)
            & (
                (vx - command[:, 0]).abs()
                <= torch.where(
                    command[:, 0] == 0, u.ZERO_SPEED_MPS if self.zero_speed else u.DEADBAND, 0.30
                )
            )
            & (posture[:, 9] <= 0.55)
            & (vy.abs() <= 0.15)
        )
        if not self.complete_matrix:
            drop_ready &= posture[:, 4:6].abs().amax(-1) <= 0.12
        self.drop_streak.copy_(torch.where(drop_ready, self.drop_streak + 1, 0))
        settled = (self.drop_streak >= 6) & (self.settle_ms < 0)
        self.settle_ms.copy_(torch.where(settled, contact_age, self.settle_ms))

        scoring = score_window & valid
        self.pose_sum.add_(torch.where(scoring[:, None], posture[:, [0, 1, 4, 5]].square(), 0))
        self.peak_pose.copy_(
            torch.maximum(self.peak_pose, torch.where(scoring[:, None], posture[:, :2].abs(), 0))
        )
        yaw = command[:, 1]
        self.yaw_signal.add_(
            torch.where(scoring[:, None], torch.stack((yaw * yaw_rate, yaw.square()), -1), 0)
        )
        self.drift_peak.copy_(
            torch.maximum(self.drift_peak, torch.where(valid, linear.norm(dim=-1), 0))
        )
        if self.zero_speed:
            self.scored_drift_peak.copy_(
                torch.maximum(self.scored_drift_peak, torch.where(scoring, linear.norm(dim=-1), 0))
            )
        if self.maneuver:
            zero_stand = (
                scoring & (target == 0).all(-1) & (axis != u.DYNAMIC) & (axis != u.SLOPE) & ~short
            )
            over = zero_stand[:, None] & (linear.norm(dim=-1)[:, None] > self.drift_limit)
            self.drift_over.add_(over)
            self.drift_run.copy_(torch.where(over, self.drift_run + 1, 0))
            self.drift_longest.copy_(torch.maximum(self.drift_longest, self.drift_run))
        if self.outcome:
            age = step - 1  # The command in this physical sample was sent before increment.
            entry_age = age
            if self.maneuver:
                # For turns only, shift relative to the .34 m linear ramp starting at .5 s.
                delay = u.maneuver_height_delay(goals)
                entry_age = age - torch.where(delay > 0, delay - 50, 0)
            enter = (entry_age >= round(100 * u.TURN_ENTER_S)) & (
                entry_age < round(100 * u.TURN_STEADY_S)
            )
            leave = (age >= round(100 * u.TURN_EXIT_S)) & (age < round(100 * u.TURN_RECOVERED_S))
            observed = torch.stack((enter, leave), -1) & (valid & (axis == u.TURN))[:, None]
            self.turn_counts.add_(observed)
            angles = torch.where(observed[..., None], posture[:, None, :2].abs(), 0.0)
            self.turn_peaks.copy_(torch.maximum(self.turn_peaks, angles))

    def standing_peak_ok(self, ids, standing, relaxed):
        peak_ok = self.scored_drift_peak[ids] <= u.ZERO_SPEED_MPS
        if self.maneuver:
            peak_ok = torch.where(
                relaxed, self.drift_longest[ids, 1] < u.matrix.DR_STAND_PEAK_STEPS, peak_ok
            )
        return ~standing | peak_ok

    def turn_outcomes(self, ids):
        counts = self.turn_counts[ids]
        peak = self.turn_peaks[ids]
        expected = (
            counts.new_tensor(
                [u.TURN_STEADY_S - u.TURN_ENTER_S, u.TURN_RECOVERED_S - u.TURN_EXIT_S]
            )
            * 100
        )
        covered = (counts >= (0.9 * expected).ceil()).all(-1)
        passed = (peak <= u.TURN_TRANSITION_PEAK).all(dim=(-1, -2))
        pack = torch.cat(((counts > 0)[..., None], peak), -1)
        return covered, passed, pack

    def summary(self, ids, axis, count, target, terminated, *, is_dr=None):
        brake, launch, drop = axis == u.BRAKE, axis == u.LAUNCH, axis == u.DROP
        short = brake | launch | drop
        brake_limit = torch.where(is_dr, 100, 80) if self.progressive else 80
        low_qualified = (self.brake_tick[ids] >= 0) & (self.brake_tick[ids] <= brake_limit)
        braked = self.brake_tick[ids] >= 0
        rise_ok = self.height_tick[ids] >= 0
        touched = self.touch_ms[ids] >= 0
        never_bottomed = ~self.body_hit[ids]
        drop_time = self.settle_ms[ids]
        hit = self.hit_tick[ids] >= 0
        kept = (drop_time >= 0) & never_bottomed & ~terminated
        within_1s = kept & (drop_time <= 1000)
        drop_qualified = within_1s
        if self.progressive:
            drop_qualified = kept & (drop_time <= torch.where(target[:, 0] == 0, 1400, 1000))
        launched = self.launch_tick[ids] >= 0
        hit_end = torch.where(
            target[:, 0] >= 2.0, hit[:, 2], torch.where(target[:, 0] >= 1.5, hit[:, 1], hit[:, 0])
        )
        tail_complete = self.tail_count[ids] == 50
        if self.outcome:
            tail_ok = (
                tail_complete
                & (self.tail_good[ids] >= 50 * u.BRAKE_TAIL_GOOD_FRACTION)
                & (
                    self.tail_vx_sum[ids]
                    <= 50 * (u.ZERO_SPEED_MPS if self.zero_speed else u.BRAKE_TAIL_MAE_MPS)
                )
                & (
                    self.tail_last_vx_sum[ids]
                    <= 10 * (u.ZERO_SPEED_MPS if self.zero_speed else u.BRAKE_LAST_100MS_MAE_MPS)
                )
            )
        else:
            tail_ok = tail_complete & (self.tail_good[ids] == 50)
        if self.zero_speed:
            tail_ok &= self.brake_tail_peak[ids] <= u.ZERO_SPEED_MPS
        passed = ~terminated & torch.where(
            brake,
            low_qualified & tail_ok & (self.travel[ids] <= 0.15),
            torch.where(launch, low_qualified & launched & hit_end, drop_qualified),
        )
        nominal_denoms = launch[:, None] & (target[:, :1] + 1e-5 >= self.speed_thresholds)
        gap_ok = torch.isfinite(self.leg_min[ids])
        free = ~self.injected[ids]
        packed = (
            torch.cat(
                (
                    torch.stack(
                        (
                            (braked & (brake | launch)).float(),
                            torch.where(braked, self.brake_tick[ids] * 0.01, 0),
                            torch.where(braked, self.brake_x[ids], self.travel[ids]),
                            self.travel[ids] * (brake | launch),
                            self.tail_vx_sum[ids] / self.tail_count[ids].clamp_min(1),
                            rise_ok.float(),
                            torch.where(
                                rise_ok, (self.height_tick[ids] - self.rise_tick[ids]) * 0.01, 0
                            ),
                            launched.float(),
                            (drop & never_bottomed).float(),
                            touched.float(),
                            torch.where(kept, drop_time * 0.001, 0),
                            kept.float(),
                            within_1s.float(),
                            (kept & (drop_time <= 1200)).float(),
                            (kept & (drop_time <= 1700)).float(),
                            torch.where(gap_ok, self.leg_min[ids], 0),
                            self.impact_max[ids],
                            (drop & free).float(),
                            (drop & ~free).float(),
                            (within_1s & free).float(),
                            (within_1s & ~free).float(),
                            self.release_height[ids],
                        ),
                        -1,
                    ),
                    nominal_denoms.float(),
                    hit.float(),
                    torch.where(hit, (self.hit_tick[ids] - self.launch_tick[ids, None]) * 0.01, 0),
                    torch.where(hit, self.hit_x[ids] - self.launch_x[ids, None], 0),
                    torch.where(hit, self.hit_tick[ids] * 0.01, 0),
                    torch.where(hit, self.hit_x[ids], 0),
                ),
                -1,
            )
            * short[:, None]
        )
        if self.outcome:
            tail_stats = torch.stack(
                (
                    self.tail_good[ids] / self.tail_count[ids].clamp_min(1),
                    self.tail_last_vx_sum[ids] / 10,
                ),
                -1,
            )
            packed = torch.cat((packed, tail_stats * (brake & tail_complete)[:, None]), -1)
        pose_rms = (self.pose_sum[ids] / count.clamp_min(1)[:, None]).sqrt()
        gain = self.yaw_signal[ids, 0] / self.yaw_signal[ids, 1].clamp_min(1e-6)
        pose_stats = torch.cat(
            (
                pose_rms[:, :2],
                self.peak_pose[ids],
                pose_rms[:, 2:4],
                gain[:, None],
                self.drift_peak[ids, None],
            ),
            -1,
        )
        return passed, packed, pose_stats


def report(n, values, axis, *, outcome=False):
    fields = (*METRICS, *OUTCOME_METRICS) if outcome else METRICS
    v = dict(zip(fields, values, strict=True))

    def mean(name, count=n):
        return v[name] / count if count else None

    if axis == "drop_catch":
        return dict(
            offered_episodes=n,
            contacted_episodes=int(v["touch_n"]),
            no_body_contact_fraction=mean("no_body_hit"),
            settled_within_1s_fraction=mean("drop_within_1s"),
            settled_within_1p2s_fraction=mean("drop_within_1p2s"),
            settled_within_1p7s_fraction=mean("drop_within_1p7s"),
            actual_settle_time_s=mean("drop_time_s", v["drop_time_n"]),
            mean_episode_minimum_leg_length_m=mean("compression_min_leg_m", v["touch_n"]),
            mean_episode_main_wheel_peak_load_n=mean("peak_main_wheel_load_n"),
            mean_equivalent_fall_m=mean("fall_equivalent_m"),
            freefall_episodes=int(v["freefall_mode"]),
            injected_episodes=int(v["injected_mode"]),
            freefall_within_1s_fraction=mean("drop_freefall_1s", v["freefall_mode"]),
            injected_within_1s_fraction=mean("drop_injected_1s", v["injected_mode"]),
        )
    result = dict(
        offered_episodes=n,
        brake_acquired_episodes=int(v["brake_n"]),
        brake_time_s=mean("brake_s", v["brake_n"]),
        brake_forward_travel_m=mean("brake_forward_travel_m"),
        tail_vx_mps=mean("tail_vx_abs_mps") if axis == "relay_brake025" else None,
        raised_episodes=int(v["rise_n"]),
        raise_025_to_040_time_s=mean("rise_s", v["rise_n"]),
        release_episodes=int(v["released_n"]),
        speed_thresholds=[
            dict(
                threshold_mps=speed,
                offered_episodes=int(v[f"threshold_{key}_n"]),
                reached_episodes=int(v[f"hit_{key}_n"]),
                reach_fraction=mean(f"hit_{key}_n", v[f"threshold_{key}_n"]),
                from_launch_s=mean(f"launch_{key}_s", v[f"hit_{key}_n"]),
                launch_travel_m=mean(f"launch_{key}_m", v[f"hit_{key}_n"]),
                from_handoff_s=mean(f"entry_{key}_s", v[f"hit_{key}_n"]),
                handoff_travel_m=mean(f"entry_{key}_m", v[f"hit_{key}_n"]),
            )
            for key, speed in (("12", 1.2), ("15", 1.5), ("20", 2.0))
        ],
    )
    if outcome and axis == "relay_brake025":
        result.update(
            tail_brake_ready_fraction=mean("tail_brake_ready_fraction"),
            last_100ms_vx_MAE_mps=mean("last_100ms_vx_mae_mps"),
        )
    return result
