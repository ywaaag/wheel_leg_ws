"""Causal v3/v4 outcomes and ordinary PPO window reducers."""

from __future__ import annotations

import torch

from . import unified_level as u
from . import unified_v4 as v4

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
V4_EXTRA_METRICS = (
    "dyn_mae_mps",
    "dyn_stop_mae_mps",
    "dyn_trans_peak_rad",
    "stair_down_max_step",
    "stair_down_all10",
    "stair_down_settled",
    "stair_down_no_body_hit",
    "stair_down_done_s",
    "stair_down_done_n",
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


class Progress:
    def __init__(self, count, *, device, is_v4=False):
        self.is_v4 = is_v4

        def f(*cols):
            return torch.zeros((count, *cols), device=device)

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
        self.release_height = f()
        self.injected = f().bool()
        # v4 dynamic tracking & 10-step descending stairs state
        self.stair_max_step = self.brake_streak.clone()
        self.stair_done_tick = self.brake_tick.clone()
        self.stair_settle_streak = self.brake_streak.clone()
        self.stair_settled = f().bool()
        self.stair_was_air = f().bool()
        self.stair_touch_ms = self.brake_tick.clone()
        self.dyn_err_sum = f()
        self.dyn_count = f()
        self.dyn_stop_err_sum = f()
        self.dyn_stop_count = f()
        self.dyn_steady_pose_sum = f(4)
        self.dyn_steady_count = f()
        self.dyn_steady_peak = f(2)
        self.dyn_trans_peak = f(2)

    def reset(self, ids, tick, position):
        for x in (
            self.brake_tick,
            self.rise_tick,
            self.launch_tick,
            self.height_tick,
            self.touch_ms,
            self.settle_ms,
            self.hit_tick,
            self.stair_done_tick,
            self.stair_touch_ms,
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
            self.stair_max_step,
            self.stair_settle_streak,
            self.stair_settled,
            self.stair_was_air,
            self.dyn_err_sum,
            self.dyn_count,
            self.dyn_stop_err_sum,
            self.dyn_stop_count,
            self.dyn_steady_pose_sum,
            self.dyn_steady_count,
            self.dyn_steady_peak,
            self.dyn_trans_peak,
        ):
            x[ids] = 0
        self.leg_min[ids] = float("inf")
        self.start_tick[ids] = tick
        self.last_x[ids] = position

    def native(self, ids, tick, load, body_hit, *, stair_down=None):
        fresh = tick > self.start_tick[ids]
        self.load[ids] = torch.where(fresh[:, None], load, 0)
        self.body_hit[ids] |= body_hit & fresh
        self.impact_max[ids] = torch.maximum(
            self.impact_max[ids], torch.where(fresh, load.sum(-1), 0)
        )
        if stair_down is None:
            touched = (self.touch_ms[ids] < 0) & (load > 2).any(-1) & fresh
            self.touch_ms[ids] = torch.where(touched, tick, self.touch_ms[ids])
        else:
            drop_only = ~stair_down
            touched = drop_only & (self.touch_ms[ids] < 0) & (load > 2).any(-1) & fresh
            self.touch_ms[ids] = torch.where(touched, tick, self.touch_ms[ids])
            # Per-step airborne -> touchdown cushion tracking for 10-step descending stairs.
            air_now = stair_down & (load < 2.0).all(-1) & fresh
            landed = stair_down & self.stair_was_air[ids] & (load > 2.0).any(-1) & fresh
            self.stair_touch_ms[ids] = torch.where(landed, tick, self.stair_touch_ms[ids])
            self.stair_was_air[ids] = torch.where(
                air_now,
                torch.ones_like(air_now),
                torch.where(landed, torch.zeros_like(air_now), self.stair_was_air[ids]),
            )

    def asymmetric(self, axis, tick):
        air, buffer = u.cushion_window(self.touch_ms, tick)
        brakes = ((axis == u.BRAKE) | (axis == u.LAUNCH)) & (self.brake_tick < 0)
        out = brakes | ((axis == u.DROP) & (air | buffer))
        if self.is_v4:
            out = out | (axis == v4.STAIR_DOWN) | (axis == v4.ROUGH)
        return out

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
        stair_step=None,
        stair_end_y=None,
        dynamic_transient=None,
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
        self.tail_good.add_(tail & brake_ready & (vx.abs() <= 0.05))
        self.tail_vx_sum.add_(torch.where(tail, vx.abs(), 0))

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
            & ((vx - command[:, 0]).abs() <= torch.where(command[:, 0] == 0, u.DEADBAND, 0.30))
            & (posture[:, 9] <= 0.55)
            & (vy.abs() <= 0.15)
            & (posture[:, 4:6].abs().amax(-1) <= 0.12)
        )
        self.drop_streak.copy_(torch.where(drop_ready, self.drop_streak + 1, 0))
        settled = (self.drop_streak >= 6) & (self.settle_ms < 0)
        self.settle_ms.copy_(torch.where(settled, contact_age, self.settle_ms))

        if self.is_v4:
            stair = axis == v4.STAIR_DOWN
            if stair_step is not None:
                self.stair_max_step.copy_(
                    torch.where(
                        stair & valid,
                        torch.maximum(self.stair_max_step, stair_step),
                        self.stair_max_step,
                    )
                )
            if stair_end_y is not None:
                reached_lower = (
                    stair
                    & valid
                    & (self.stair_done_tick < 0)
                    & (self.stair_max_step >= v4.STAIR_DOWN_COUNT)
                    & (position >= stair_end_y + 1.5)
                )
                self.stair_done_tick.copy_(torch.where(reached_lower, step, self.stair_done_tick))
            stair_ok = (
                stair
                & good
                & (self.stair_max_step >= v4.STAIR_DOWN_COUNT)
                & (self.stair_done_tick >= 0)
                & support
                & ~self.body_hit
                & (vx.abs() <= 0.25)
                & (posture[:, :2].abs() <= v4.ROUGH_ANGLE_PEAK).all(-1)
            )
            self.stair_settle_streak.copy_(torch.where(stair_ok, self.stair_settle_streak + 1, 0))
            self.stair_settled |= self.stair_settle_streak >= 25

            dyn = axis == v4.DYNAMIC
            dyn_win = dyn & score_window & valid
            self.dyn_err_sum.add_(torch.where(dyn_win, (vx - command[:, 0]).abs(), 0))
            self.dyn_count.add_(dyn_win.float())
            trans = (
                dynamic_transient if dynamic_transient is not None else torch.zeros_like(dyn_win)
            )
            dyn_steady = dyn_win & ~trans
            dyn_stop = dyn_steady & (command[:, 0].abs() < 1e-5)
            self.dyn_stop_err_sum.add_(torch.where(dyn_stop, vx.abs(), 0))
            self.dyn_stop_count.add_(dyn_stop.float())
            self.dyn_steady_pose_sum.add_(
                torch.where(dyn_steady[:, None], posture[:, [0, 1, 4, 5]].square(), 0)
            )
            self.dyn_steady_count.add_(dyn_steady.float())
            self.dyn_steady_peak.copy_(
                torch.maximum(
                    self.dyn_steady_peak,
                    torch.where(dyn_steady[:, None], posture[:, :2].abs(), 0),
                )
            )
            self.dyn_trans_peak.copy_(
                torch.maximum(
                    self.dyn_trans_peak,
                    torch.where((dyn_win & trans)[:, None], posture[:, :2].abs(), 0),
                )
            )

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

    def summary(self, ids, axis, count, target, terminated, *, is_dr=None):
        brake, launch, drop = axis == u.BRAKE, axis == u.LAUNCH, axis == u.DROP
        short = brake | launch | drop
        brake_limit = (
            torch.where(is_dr, 100, 80)
            if (self.is_v4 and is_dr is not None)
            else torch.full_like(axis, 80)
        )
        low_qualified = (self.brake_tick[ids] >= 0) & (self.brake_tick[ids] <= brake_limit)
        braked = self.brake_tick[ids] >= 0
        rise_ok = self.height_tick[ids] >= 0
        touched = self.touch_ms[ids] >= 0
        never_bottomed = ~self.body_hit[ids]
        drop_time = self.settle_ms[ids]
        hit = self.hit_tick[ids] >= 0
        kept = (drop_time >= 0) & never_bottomed & ~terminated
        drop_limit = (
            torch.where(target[:, 0].abs() < 1e-5, 1400, 1000)
            if self.is_v4
            else torch.full_like(drop_time, 1000)
        )
        within_deadline = kept & (drop_time <= drop_limit)
        within_1s = kept & (drop_time <= 1000)
        launched = self.launch_tick[ids] >= 0
        hit_end = torch.where(
            target[:, 0] >= 2.0, hit[:, 2], torch.where(target[:, 0] >= 1.5, hit[:, 1], hit[:, 0])
        )
        tail_ok = (self.tail_count[ids] == 50) & (self.tail_good[ids] == 50)
        passed = ~terminated & torch.where(
            brake,
            low_qualified & tail_ok & (self.travel[ids] <= 0.15),
            torch.where(launch, low_qualified & launched & hit_end, within_deadline),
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
        if not self.is_v4:
            return passed, packed, pose_stats

        stair = axis == v4.STAIR_DOWN
        dyn = axis == v4.DYNAMIC
        stair_all10 = self.stair_max_step[ids] >= v4.STAIR_DOWN_COUNT
        stair_done = self.stair_done_tick[ids] >= 0
        stair_pass = ~terminated & never_bottomed & stair_all10 & self.stair_settled[ids]

        dyn_mae = self.dyn_err_sum[ids] / self.dyn_count[ids].clamp_min(1)
        dyn_stop_mae = self.dyn_stop_err_sum[ids] / self.dyn_stop_count[ids].clamp_min(1)
        dyn_steady_rms = (
            self.dyn_steady_pose_sum[ids] / self.dyn_steady_count[ids].clamp_min(1)[:, None]
        ).sqrt()
        dyn_tol = torch.maximum(target[:, 0].abs() * 0.22, target.new_tensor(0.28))
        dyn_pose_ok = (
            (dyn_steady_rms[:, :2] <= v4.ANGLE_RMS).all(-1)
            & (self.dyn_steady_peak[ids] <= v4.ANGLE_PEAK).all(-1)
            & (self.dyn_trans_peak[ids] <= v4.DYNAMIC_TRANSIENT_PEAK).all(-1)
            & (dyn_steady_rms[:, 2:4] <= v4.MIRROR_RMS).all(-1)
        )
        dyn_pass = (
            ~terminated
            & (self.dyn_count[ids] >= 1200)
            & (dyn_mae <= dyn_tol)
            & (dyn_stop_mae <= 0.15)
            & dyn_pose_ok
        )
        passed = torch.where(stair, stair_pass, torch.where(dyn, dyn_pass, passed))
        extra = torch.stack(
            (
                dyn_mae * dyn,
                dyn_stop_mae * dyn,
                self.dyn_trans_peak[ids].amax(-1) * dyn,
                self.stair_max_step[ids].float() * stair,
                (stair & stair_all10).float(),
                (stair & self.stair_settled[ids]).float(),
                (stair & never_bottomed).float(),
                torch.where(stair & stair_done, self.stair_done_tick[ids] * 0.01, 0),
                (stair & stair_done).float(),
            ),
            -1,
        )
        return passed, torch.cat((packed, extra), -1), pose_stats


def report(n, values, axis, *, is_v4=False):
    names = METRICS + V4_EXTRA_METRICS if is_v4 else METRICS
    v = dict(zip(names, values, strict=True))

    def mean(name, count=n):
        return v[name] / count if count else None

    if axis == "stair_down_10":
        return dict(
            offered_episodes=n,
            mean_max_step_reached=mean("stair_down_max_step"),
            all_10_steps_fraction=mean("stair_down_all10"),
            settled_on_lower_platform_fraction=mean("stair_down_settled"),
            no_body_contact_fraction=mean("stair_down_no_body_hit"),
            mean_descent_time_s=mean("stair_down_done_s", v["stair_down_done_n"]),
        )
    if axis == "dynamic_speed":
        return dict(
            offered_episodes=n,
            dynamic_vx_MAE_mps=mean("dyn_mae_mps"),
            emergency_stop_vx_MAE_mps=mean("dyn_stop_mae_mps"),
            mean_transient_attitude_peak_rad=mean("dyn_trans_peak_rad"),
        )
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
    return dict(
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
