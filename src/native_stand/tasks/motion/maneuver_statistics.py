"""Per-episode actual support, posture, response and HF; no extra simulation."""

from __future__ import annotations

import copy
import math

import torch

from . import complete_matrix as matrix
from . import downhill, dynamic_response
from . import unified_level as unified
from .maneuver_program import (
    RELAY_RAISE_VERSION,
    RELAY_RECEIVE_VERSION,
    RELAY_SPEED_RAMP_MS,
    relay_times,
)
from .maneuver_targets import MINIMUM_SIGNED_YAW_GAIN, mode_masks
from .sample_accounting import SampleAccounting

VERSION = "motion48_complete_episode_physical_statistics_v1"
RESPONSE_VERSION = "motion48_response_checked_physical_statistics_v2"
LOW_STAND_NOMINAL = "anchor_low_stand025_-1"
LOW_STAND_WINDOW_COLUMNS = (
    "ended",
    "failed_full",
    "failed_leveled",
    "failed_mirror",
    "failed_support",
    "failed_height_mae",
    "failed_hf_rms",
    "failed_final_score",
)


def episode_class(base_class, *, version=VERSION):
    if version not in (VERSION, RESPONSE_VERSION):
        raise ValueError("Explicit maneuver statistics version required")
    response_checked = version == RESPONSE_VERSION

    class Episodes(base_class):
        def __init__(self, env):
            self.env = env
            self.movement_statistics_version = version
            self.observed_policy_steps = 0
            n = env.num_envs
            k = len(env.stage_spec["commands"])
            device = env.device
            self.n = torch.zeros(n, device=device)
            self.hold = self.n.clone()
            self.sums = torch.zeros(n, 13, device=device)
            self.bad = torch.zeros(n, 6, device=device)
            self.longest_loss = self.n.clone()
            self.loss_run = self.n.clone()
            self.count = torch.zeros(k, device=device)
            self.complete = self.count.clone()
            self.passed = self.count.clone()
            self.quality = self.count.clone()
            self.group_sums = torch.zeros(k, 15, device=device)
            self.pending = None
            self.sample_accounting = SampleAccounting(k, device)
            self.valid_total = self.sample_accounting.total[0]
            self.samples_by_cohort = self.sample_accounting.cohort[0]
            self._last_export_identity = self._last_export_report = None
            self.fast_relay = env.stage_spec.get("command_program_version") == RELAY_RAISE_VERSION
            self.relay_receive = (
                env.stage_spec.get("command_program_version") == RELAY_RECEIVE_VERSION
            )
            program = env.stage_spec.get("command_program_version")
            self.unified = program in unified.PROGRAMS
            self.downhill = program in unified.DOWNHILL_PROGRAMS
            self.progressive_descent = program in unified.PROGRESSIVE_PROGRAMS
            self.outcome = program in unified.OUTCOME_PROGRAMS
            self.matrix = program in matrix.PROGRAMS
            self.zero_speed = program in matrix.ZERO_SPEED_PROGRAMS
            self.maneuver = program == matrix.MANEUVER_PROGRAM
            from . import drop_receive

            scoring = env.stage_spec.get("outcome_scoring_version")
            self.audited = scoring in unified.AUDITED_OUTCOME_VERSIONS
            self.receiver = scoring == drop_receive.SCORING
            if self.receiver:
                self.receiver_groups = torch.zeros(k, len(drop_receive.METRICS), device=device)
            if self.audited:
                self.parking_count = self.n.clone()
                self.parking_peak = self.n.clone()
                self.parking_groups = torch.zeros(k, 4, device=device)
            if self.zero_speed:
                keys = env.stage_spec["cohort_keys"]
                self.low_stand_cohort = next(
                    (i for i, key in enumerate(keys) if key[-1] == LOW_STAND_NOMINAL), -1
                )
                self.low_stand_window = torch.zeros(n, len(LOW_STAND_WINDOW_COLUMNS), device=device)
            if self.maneuver:
                self.stand_drift_groups = torch.zeros(k, 7, device=device)
                self.stand_drift_peak = torch.zeros(k, device=device)
            if self.matrix:
                self.matrix_groups = torch.zeros(k, 4, device=device)
            if self.outcome:
                from .unified_progress import TURN_COLUMNS

                self.dynamic_response = dynamic_response.DynamicResponse(
                    n, device=device, zero_speed=self.zero_speed
                )
                self.dynamic_groups = torch.zeros(
                    k, len(dynamic_response.PHASES), len(dynamic_response.FIELDS), device=device
                )
                self.turn_groups = torch.zeros(k, 2, len(TURN_COLUMNS), device=device)
            if self.downhill:
                width = len(downhill.METRICS)
                if self.progressive_descent:
                    width += len(downhill.PROGRESSIVE_METRICS)
                if self.outcome:
                    width += len(downhill.OUTCOME_METRICS)
                self.downhill_groups = torch.zeros(k, width, device=device)
            if self.unified:
                from .unified_progress import METRICS, OUTCOME_METRICS, POSE_COLUMNS

                width = len(METRICS) + (len(OUTCOME_METRICS) if self.outcome else 0)
                self.unified_groups = torch.zeros(k, width, device=device)
                self.unified_pose = torch.zeros(k, len(POSE_COLUMNS), device=device)
                self.unified_pose_count = torch.zeros(k, device=device)
            if self.fast_relay:
                # Raise samples/error, speed-ramp samples/error, offered and
                # physically eligible launches, transient passes.
                self.fast_response = torch.zeros(n, 7, device=device)
                self.fast_groups = torch.zeros(k, 7, device=device)
            if self.relay_receive:
                from .relay_receive import WINDOW_COLUMNS

                self.receive_groups = torch.zeros(k, WINDOW_COLUMNS, device=device)
            if response_checked:
                self.response_sums = torch.zeros(n, 4, device=device)
                self.response_groups = torch.zeros(k, 6, device=device)

        def completed_state(self):
            names = [
                "count",
                "complete",
                "passed",
                "quality",
                "group_sums",
                "valid_total",
                "samples_by_cohort",
            ]
            if response_checked:
                names.append("response_groups")
            if self.fast_relay:
                names.append("fast_groups")
            if self.relay_receive:
                names.append("receive_groups")
            if self.unified:
                names.extend(("unified_groups", "unified_pose", "unified_pose_count"))
            if self.downhill:
                names.append("downhill_groups")
            if self.outcome:
                names.extend(("dynamic_groups", "turn_groups"))
            if self.matrix:
                names.append("matrix_groups")
            if self.maneuver:
                names.extend(("stand_drift_groups", "stand_drift_peak"))
            if self.zero_speed:
                names.append("low_stand_window")
            if self.audited:
                names.append("parking_groups")
            if self.receiver:
                names.append("receiver_groups")
            result = dict(
                keys=self.env.stage_spec["cohort_keys"],
                version=version,
                tensors={name: getattr(self, name).detach().cpu().clone() for name in names},
                sample_accounting=self.sample_accounting.state_dict(),
                last_export_identity=copy.deepcopy(self._last_export_identity),
                last_export_report=copy.deepcopy(self._last_export_report),
            )
            runtime = getattr(self.env, "stair_runtime", None)
            if runtime is not None:
                result["stair_statistics"] = dict(
                    count=runtime.extra_count.detach().cpu().clone(),
                    sums=runtime.extra_sums.detach().cpu().clone(),
                )
            return result

        def restore_completed(self, record):
            current = self.completed_state()
            if (
                record.get("version") != version
                or record["keys"] != current["keys"]
                or record["tensors"].keys() != current["tensors"].keys()
            ):
                raise ValueError("Maneuver completed statistics contract differs")
            for name, value in record["tensors"].items():
                target = getattr(self, name)
                if value.shape != target.shape or not torch.isfinite(value).all():
                    raise ValueError("Maneuver completed statistics damaged")
                target.copy_(value.to(target.device))
            accounting = record.get("sample_accounting")
            if accounting is None:
                self.sample_accounting.restore_legacy(self.valid_total, self.samples_by_cohort)
            else:
                self.sample_accounting.restore(accounting)
            self.observed_policy_steps = self.sample_accounting.policy_steps
            self._last_export_identity = copy.deepcopy(record.get("last_export_identity"))
            self._last_export_report = copy.deepcopy(record.get("last_export_report"))
            runtime = getattr(self.env, "stair_runtime", None)
            if runtime is not None:
                values = record.get("stair_statistics")
                if values is None:
                    raise ValueError("Stair same-run restore missing completed statistics")
                for name, target in (("count", runtime.extra_count), ("sums", runtime.extra_sums)):
                    if values[name].shape != target.shape or not torch.isfinite(values[name]).all():
                        raise ValueError("Stair completed statistics damaged")
                    target.copy_(values[name].to(target.device))

        def bind_sample_window(self, window):
            self.sample_accounting.bind(window)

        def inherit_sample_totals(self, record):
            self.sample_accounting.restore(record, totals_only=True)
            self.observed_policy_steps = self.sample_accounting.policy_steps

        def reset(self, ids):
            self.n[ids] = 0
            self.hold[ids] = 0
            self.sums[ids] = 0
            self.bad[ids] = 0
            self.longest_loss[ids] = 0
            self.loss_run[ids] = 0
            if self.fast_relay:
                self.fast_response[ids] = 0
            if response_checked:
                self.response_sums[ids] = 0
            if self.outcome:
                self.dynamic_response.reset(ids)
            if self.audited:
                self.parking_count[ids] = 0
                self.parking_peak[ids] = 0

        def observe(self, result):
            # Called by the frozen layer before the final mode-aware reward.
            self.pending = result

        def observe_final(self, result):
            e = self.env
            valid = e.student_actor_valid
            self.sample_accounting.observe(e.command_index, valid)
            self.observed_policy_steps = self.sample_accounting.policy_steps
            age = e.rise_hold.episode.steps.float() * 0.01
            c = e.motion_action_command
            s = e.recovery_snapshot
            p = e.standing_snapshot
            u = e.motion_unified if self.unified else None
            mode = (
                u.modes(c)
                if u is not None
                else mode_masks(c, is_flat=getattr(e, "motion_flat_terrain", None))
            )
            changing = (e.maneuver_goal_height - 0.34).abs() > 1e-6
            start = torch.where(
                changing,
                torch.where(mode["travel_turn"], 13.0, 10.0),
                torch.where(mode["travel_turn"], 7.0, 5.0),
            )
            if (
                e.stage_spec.get("command_program_version")
                == "motion48_height020_rate_limited_schedule_v3"
            ):
                from .maneuver_program import extended_scored_start

                start = extended_scored_start(e.target_xy, e.maneuver_goal_height)
            if hasattr(e, "maneuver_relay_cohort"):
                from .maneuver_program import relay_scored_start

                start = relay_scored_start(
                    e.target_xy, e.maneuver_goal_height, e.maneuver_relay_cohort[e.command_index]
                )
            if u is not None:
                start = unified.scoring_start(e.target_xy, e.maneuver_goal_height, u.axis)
            end = 31.0 if u is None else unified.scoring_end(u.axis, outcome=self.outcome)
            if self.maneuver:
                start, end = u.scoring_bounds()
            elif self.matrix:
                start[u.matrix.push_ids] = 8.10
            window = valid & (age >= start) & (age <= end)
            if self.outcome:
                window &= (u.axis != unified.TURN) | (age < end)
                ticks = (e.rise_hold.episode.steps - 1).clamp_min(0)
                dynamic_rows = u.axis == unified.DYNAMIC
                if self.maneuver:
                    ticks = u.dynamic_clock(ticks, e.maneuver_goal_height)
                    dynamic_rows = u.dynamic_rows()
                self.dynamic_response.observe(
                    ticks=ticks,
                    kind=u.dynamic_kind[e.command_index],
                    target=e.target_xy[:, 0],
                    command=c[:, 0],
                    actual=s[:, 7],
                    posture=p,
                    valid=valid & dynamic_rows,
                )
                if self.audited:
                    planar_speed = s[:, 7:9].norm(dim=-1)
                    parking = (
                        valid
                        & (u.axis == unified.SLOPE)
                        & (ticks >= unified.SLOPE_PARK_START_STEP)
                        & (ticks < unified.SLOPE_PARK_END_STEP)
                        & (c[:, :2].abs() <= 1e-6).all(-1)
                        & torch.isfinite(planar_speed)
                    )
                    self.parking_count.add_(parking)
                    self.parking_peak.copy_(
                        torch.maximum(self.parking_peak, torch.where(parking, planar_speed, 0))
                    )
            self.n.add_(valid.float())
            self.hold.add_(window.float())
            support = (s[:, 10:12] > 2).all(-1)
            if self.fast_relay:
                self.observe_fast(age, valid, support, c, s, p)
            self.loss_run.copy_(torch.where(window & ~support, self.loss_run + 1, 0))
            self.longest_loss.copy_(torch.maximum(self.longest_loss, self.loss_run))
            hf = e.antiosc_physical_stats_post[:, 4:8].square().mean(-1)
            sym = mode["symmetry_required"]
            roll_limit = torch.where(mode["travel_turn"], s.new_tensor(0.35), s.new_tensor(0.05))
            rolling = e.motion_spin_measurement_post["rolling_speed_forward_mps"]
            values = torch.stack(
                (
                    support.float(),
                    s[:, 7],
                    s[:, 9],
                    (s[:, 6] - c[:, 2]).abs(),
                    (s[:, 7] - c[:, 0]).abs(),
                    (s[:, 9] - c[:, 1]).abs(),
                    p[:, 0].abs(),
                    p[:, 1].abs(),
                    hf,
                    s[:, 8].abs(),
                    rolling[:, 0],
                    rolling[:, 1],
                    (rolling[:, 0] * rolling[:, 1] < 0).float(),
                ),
                -1,
            )
            self.sums.add_(values * window[:, None])
            if response_checked:
                from .maneuver_targets import roll_target

                command_bank = roll_target(c) if u is None else unified.roll_target(c)
                # Signed physical roll and measured-motion reference are diagnostics,
                # not a new reward or a claim of centripetal-force identification.
                actual_bank = (
                    torch.where(
                        mode["travel_turn"],
                        -torch.atan(s[:, 7] * s[:, 9] / 9.81).clamp(-0.30, 0.30),
                        torch.zeros_like(s[:, 7]),
                    )
                    if u is None
                    else command_bank
                )
                diagnostic = torch.stack(
                    (p[:, 1], command_bank, actual_bank, (p[:, 1] - actual_bank).abs()), -1
                )
                self.response_sums.add_(diagnostic * window[:, None])
            violations = torch.stack(
                (
                    p[:, 0].abs() > 0.1,
                    p[:, 1].abs() > roll_limit,
                    ((p[:, 2] - p[:, 3]).abs() > 0.02) & sym,
                    (p[:, 4:6].abs().amax(-1) > 0.10) & sym,
                    (e.rise_hold.offset.abs() > 0.04) & sym,
                    (e.maneuver_swing_difference.abs() > 0.05) & sym,
                ),
                -1,
            )
            self.bad.add_(violations * window[:, None])
            ended = (result[0] | result[1]) & valid
            ids = ended.nonzero(as_tuple=True)[0]
            if not ids.numel():
                return
            index = e.command_index[ids]
            count = self.hold[ids]
            mean = self.sums[ids] / count.clamp_min(1)[:, None]
            full = (self.n[ids] >= 3000) & (count >= 1500) & ~result[0][ids]
            pose = (self.bad[ids] / count.clamp_min(1)[:, None] <= 0.05).all(-1)
            support_ok = (mean[:, 0] >= 0.95) & (self.longest_loss[ids] <= 20)
            # No precision parking requirement; coarse standing drift is independent.
            vx_tol = torch.where(
                mode["standing"][ids],
                s.new_tensor(0.4),
                torch.maximum(c[ids, 0].abs() * 0.20, s.new_tensor(0.30)),
            )
            yaw_tol = torch.maximum(c[ids, 1].abs() * 0.20, s.new_tensor(0.30))
            quality = full & pose & support_ok & (mean[:, 3] <= 0.02) & (mean[:, 8].sqrt() <= 0.30)
            common = (mean[:, 10] + mean[:, 11]).abs() * 0.5
            differential = (mean[:, 10] - mean[:, 11]).abs() * 0.5
            spin_ok = ~mode["spin"][ids] | (
                (common <= torch.maximum(common.new_tensor(0.03), differential * 0.20))
                & (mean[:, 12] >= 0.95)
            )
            passed = (
                quality
                & (mean[:, 4] <= vx_tol)
                & (mean[:, 5] <= yaw_tol)
                & (mean[:, 9] <= 0.30)
                & spin_ok
            )
            if response_checked:
                required = c[ids, 1].abs() > 0.05
                gain = mean[:, 2] * c[ids, 1].sign() / c[ids, 1].abs().clamp_min(0.05)
                minimum_gain = torch.where(
                    mode["travel_turn"][ids],
                    s.new_tensor(
                        e.stage_spec.get("minimum_signed_yaw_gain", MINIMUM_SIGNED_YAW_GAIN)
                    ),
                    s.new_tensor(MINIMUM_SIGNED_YAW_GAIN),
                )
                if u is not None:
                    signal = u.progress.yaw_signal[ids]
                    gain = signal[:, 0] / signal[:, 1].clamp_min(1e-6)
                    required = signal[:, 1] > 0.01
                    minimum_gain = torch.where(u.axis[ids] == unified.MICRO, 0.35, minimum_gain)
                response_ok = ~required | (gain >= minimum_gain)
                passed &= response_ok
                extra = torch.cat(
                    (
                        self.response_sums[ids] / count.clamp_min(1)[:, None],
                        torch.where(required, gain, torch.zeros_like(gain))[:, None],
                        response_ok.float()[:, None],
                    ),
                    -1,
                )
                self.response_groups.index_add_(0, index, extra)
            stair_runtime = getattr(e, "stair_runtime", None)
            if stair_runtime is not None:
                full, quality, passed = stair_runtime.outcomes(
                    ids, full, quality, passed, terminated=result[0][ids], modes=mode
                )
            if self.fast_relay:
                data = self.fast_response[ids]
                ramp_tol = c[ids, 0].abs().mul(0.15).clamp_min(0.20)
                response_ok = (
                    (data[:, 5] > 0) & (data[:, 2] >= 28) & (data[:, 3] <= data[:, 2] * ramp_tol)
                )
                data[:, 6] = response_ok.float()
                self.fast_groups.index_add_(0, index, data)
                passed &= (e.maneuver_relay_cohort[index] == 0) | response_ok
            if self.relay_receive:
                cohort = e.maneuver_relay_cohort[index]
                response_ok, values = e.motion_relay_receive.response.end(
                    ids, cohort, e.target_xy[ids, 0]
                )
                self.receive_groups.index_add_(0, index, values * (cohort > 0)[:, None])
                passed &= (cohort == 0) | response_ok
            if u is not None:
                axis = u.axis[ids]
                transient = (axis >= unified.BRAKE) & (axis <= unified.DROP)
                dynamic = (u.dynamic_rows() if self.maneuver else u.axis == unified.DYNAMIC)[ids]
                rough = (axis == unified.ROUGH) | (axis == unified.SLOPE)
                actual_steps = e.rise_hold.episode.steps[ids]
                dynamic_steps = (
                    u.dynamic_clock(actual_steps, e.maneuver_goal_height[ids])
                    if self.maneuver
                    else actual_steps
                )
                full = torch.where(
                    dynamic,
                    (dynamic_steps >= unified.DYNAMIC_STEPS) & (count >= 1150) & ~result[0][ids],
                    full,
                )
                if self.outcome:
                    # Preserve the published height-first ramp and score the
                    # actual remaining tail on the shorter focus cohorts.
                    planned = unified.SHORT_FOCUS_STEPS - (100 * start[ids]).ceil()
                    short_full = (
                        (actual_steps >= unified.SHORT_FOCUS_STEPS)
                        & (count >= (0.90 * planned).ceil())
                        & ~result[0][ids]
                    )
                    # Dynamic rows, including v10 slopes, have their own bounded coverage window.
                    full = torch.where(unified.short_focus(axis) & ~dynamic, short_full, full)
                    if self.maneuver:
                        turn_planned = ((end[ids] - start[ids]) * 100).round()
                        turn_full = (self.n[ids] >= 3000) & (count >= (0.90 * turn_planned).ceil())
                        full = torch.where(axis == unified.TURN, turn_full & ~result[0][ids], full)
                qualified, stats, posture = u.progress.summary(
                    ids,
                    axis,
                    count,
                    e.target_xy[ids],
                    result[0][ids],
                    **(
                        {"is_dr": e.motion_timing.dr.profiles[ids] >= 0}
                        if self.progressive_descent
                        else {}
                    ),
                )
                self.unified_groups.index_add_(0, index, stats)
                observed = count > 0
                self.unified_pose.index_add_(0, index, posture * observed[:, None])
                self.unified_pose_count.index_add_(0, index, observed.float())
                rms_cap = torch.where(rough, math.radians(5), unified.ANGLE_RMS)
                peak_cap = torch.where(rough, math.radians(10), unified.ANGLE_PEAK)
                peak_cap = torch.where(dynamic, math.radians(8), peak_cap)
                leveled = (posture[:, :2] <= rms_cap[:, None]).all(-1) & (
                    posture[:, 2:4] <= peak_cap[:, None]
                ).all(-1)
                mirror = ~mode["symmetry_required"][ids] | (
                    posture[:, 4:6] <= unified.MIRROR_RMS
                ).all(-1)
                if self.outcome:
                    mirror |= axis == unified.TURN
                # The v3 P0 flat gates use precise physical thresholds, not
                # the old 5%-violations proxy used by banked turn curricula.
                height_ok = mean[:, 3] <= 0.02
                hf_ok = mean[:, 8].sqrt() <= 0.30
                stable = full & leveled & mirror & support_ok & height_ok & hf_ok
                velocity_tol = torch.maximum(c[ids, 0].abs() * 0.15, s.new_tensor(0.20))
                standing = mode["standing"][ids] & ~dynamic
                velocity_tol = torch.where(
                    standing, unified.ZERO_SPEED_MPS if self.zero_speed else 0.08, velocity_tol
                )
                zero_peak_ok = (
                    u.progress.standing_peak_ok(
                        ids,
                        standing,
                        u.relaxed_retention[index] & getattr(e, "curriculum_training", False)
                        if self.maneuver
                        else None,
                    )
                    if self.zero_speed
                    else torch.ones_like(standing)
                )
                yaw_ok = (
                    response_ok & (mean[:, 5] <= yaw_tol)
                    if response_checked
                    else mean[:, 5] <= yaw_tol
                )
                stable_pass = (
                    stable
                    & (mean[:, 4] <= velocity_tol)
                    & zero_peak_ok
                    & yaw_ok
                    & (mean[:, 9] <= 0.30)
                    & spin_ok
                    & (~mode["spin"][ids] | (posture[:, 7] <= 1.0))
                )
                if self.outcome:
                    # Rough terrain still needs a complete, level run. One
                    # wheel lifting and genuine terrain relief do not fail it.
                    rough_quality = full & leveled
                    stable = torch.where(rough, rough_quality, stable)
                    stable_pass = torch.where(
                        rough,
                        rough_quality
                        & (mean[:, 4] <= e.target_xy[ids, 0].abs().mul(0.15).clamp_min(0.20)),
                        stable_pass,
                    )
                    covered, posed, tracked, dyn_stats = self.dynamic_response.summary(
                        ids,
                        kind=u.dynamic_kind[index],
                        target=e.target_xy[ids, 0],
                        slope=(axis == unified.SLOPE) if self.maneuver else None,
                    )
                    self.dynamic_groups.index_add_(0, index, dyn_stats * dynamic[:, None, None])
                    turn = axis == unified.TURN
                    turn_covered, turn_safe, turn_stats = u.progress.turn_outcomes(ids)
                    self.turn_groups.index_add_(0, index, turn_stats * turn[:, None, None])
                    full &= ~dynamic | covered
                    full &= ~turn | turn_covered
                    stable &= ~turn | (full & turn_safe)
                    stable_pass &= ~turn | stable
                    flat_dynamic_quality = support_ok & height_ok & hf_ok
                    if self.maneuver:
                        # Keep the slope support/height exemption; still require its posture,
                        # full speed wave, HF and contact safety. No flat symmetry gate.
                        flat_dynamic_quality |= (
                            (axis == unified.SLOPE) & hf_ok & ~u.matrix.native_hit[ids]
                        )
                    dyn_quality = full & posed & flat_dynamic_quality
                    stable = torch.where(dynamic, dyn_quality, stable)
                    stable_pass = torch.where(
                        dynamic,
                        stable & tracked & yaw_ok & (mean[:, 9] <= 0.30),
                        stable_pass,
                    )
                    if self.audited:
                        slope = axis == unified.SLOPE
                        tested = self.parking_count[ids]
                        peak = self.parking_peak[ids]
                        parked = tested == (
                            unified.SLOPE_PARK_END_STEP - unified.SLOPE_PARK_START_STEP
                        )
                        stopped = parked & (peak <= unified.ZERO_SPEED_MPS)
                        self.parking_groups.index_add_(
                            0,
                            index,
                            torch.stack((tested, peak * parked, parked, stopped), -1)
                            * slope[:, None],
                        )
                        full &= ~slope | parked
                        stable &= ~slope | (full & ~u.matrix.native_hit[ids])
                        stable_pass &= ~slope | (stable & stopped)
                        road = axis == unified.ROUGH
                        road_clear = ~(
                            u.matrix.road_body_hit[ids] | u.matrix.road_contact_invalid[ids]
                        )
                        stable &= ~road | road_clear
                        stable_pass &= ~road | road_clear
                real_finish = (self.n[ids] >= unified.SHORT_STEPS) & ~result[0][ids]
                full = torch.where(transient, real_finish, full)
                quality = torch.where(transient, real_finish & qualified, stable)
                passed = torch.where(transient, real_finish & qualified, stable_pass)
                if self.receiver:
                    selected = u.receiver_rows[ids]
                    accepted, stats = u.receiver_window.outcomes(ids, early_pass=passed)
                    self.receiver_groups.index_add_(0, index, (stats & selected[:, None]).float())
                    quality &= ~selected | accepted
                    passed &= ~selected | accepted
                if self.downhill:
                    descending = axis == unified.DOWNHILL
                    finished, descended, down_stats = u.downhill.outcomes(
                        ids, e.rise_hold.episode.steps, result[0][ids]
                    )
                    self.downhill_groups.index_add_(0, index, down_stats * descending[:, None])
                    full = torch.where(descending, finished, full)
                    quality = torch.where(descending, descended, quality)
                    passed = torch.where(descending, descended, passed)
                if self.matrix:
                    rt = u.matrix
                    curb = axis == unified.CURB
                    curb_done = (actual_steps >= matrix.CURB_STEPS) & ~result[0][ids]
                    curb_pass = curb_done & rt.curb_pass[ids] & ~rt.native_hit[ids]
                    full = torch.where(curb, curb_done, full)
                    quality = torch.where(curb, curb_pass, quality)
                    passed = torch.where(curb, curb_pass, passed)
                    push = (
                        rt.push_mask[ids]
                        if self.maneuver
                        else e.motion_timing.dr.profiles[ids] == 8
                    )
                    push_ok = rt.push_time[ids] >= 0
                    quality &= ~push | push_ok
                    passed &= ~push | push_ok
                    self.matrix_groups.index_add_(
                        0,
                        index,
                        torch.stack(
                            (
                                push_ok & push,
                                rt.push_time[ids].clamp_min(0).float() * 0.01 * push,
                                curb_pass & curb,
                                rt.native_hit[ids]
                                | (rt.road_body_hit[ids] if self.audited else False),
                            ),
                            -1,
                        ).to(self.matrix_groups),
                    )
            if self.maneuver:
                zero_stand = (e.target_xy[ids] == 0).all(-1) & standing & ~transient
                progress = u.progress
                drift = torch.cat(
                    (
                        (zero_stand & (count > 0))[:, None],
                        progress.scored_drift_peak[ids, None],
                        progress.drift_over[ids] * 0.01,
                        progress.drift_longest[ids] * 0.01,
                        (~zero_peak_ok)[:, None],
                    ),
                    -1,
                )
                self.stand_drift_peak.scatter_reduce_(
                    0,
                    index,
                    torch.where(zero_stand & (count > 0), progress.scored_drift_peak[ids], 0),
                    reduce="amax",
                )
                self.stand_drift_groups.index_add_(
                    0,
                    index,
                    torch.where(
                        (zero_stand & (count > 0))[:, None],
                        drift,
                        0,
                    ),
                )
            if self.zero_speed:
                # Keep per-slot failure counts, even with simultaneous subgate failures.
                nominal = index == self.low_stand_cohort
                gates = torch.stack(
                    (full, leveled, mirror, support_ok, height_ok, hf_ok, passed), -1
                )
                self.low_stand_window.index_add_(
                    0, ids, torch.cat((nominal[:, None], nominal[:, None] & ~gates), -1).float()
                )
            self.count.index_add_(0, index, torch.ones_like(count))
            self.complete.index_add_(0, index, full.float())
            self.quality.index_add_(0, index, quality.float())
            self.passed.index_add_(0, index, passed.float())
            metrics = torch.cat(
                (mean, self.longest_loss[ids, None] * 0.01, full.float()[:, None]), -1
            )
            self.group_sums.index_add_(0, index, metrics)

        def observe_fast(self, age, valid, support, command, state, posture):
            cohort = self.env.maneuver_relay_cohort[self.env.command_index]
            _, start, _, accel = relay_times(cohort, age)
            active = valid & (cohort > 0)
            eps = 1e-5  # age is a float32 view of the integer 10 ms clock.
            rise = active & (cohort != 3) & (age >= start - eps) & (age < accel - eps)
            launch = (
                active & (age >= accel - eps) & (age < accel + RELAY_SPEED_RAMP_MS / 1000 - eps)
            )
            column = self.fast_response.unbind(-1)
            offered = launch & (column[4] == 0)
            ready = (
                ((state[:, 6] - 0.40).abs() <= 0.015)
                & support
                & (posture[:, :2].abs().amax(-1) <= 0.0872664626)
                & (state[:, 7].abs() <= 0.15)
            )
            column[0].add_(rise)
            column[1].add_(torch.where(rise, (state[:, 6] - command[:, 2]).abs(), 0.0))
            column[2].add_(launch)
            column[3].add_(torch.where(launch, (state[:, 7] - command[:, 0]).abs(), 0.0))
            column[4].add_(offered)
            column[5].add_(offered & ready)

        def export(self, update, *, window=None):
            stage = self.env.stage_spec
            identity = (
                copy.deepcopy(window)
                if window is not None
                else dict(through_update=update, stage_revision=stage["id"])
            )
            if identity == self._last_export_identity:
                if self._last_export_report["through_update"] != update:
                    raise ValueError("Repeated Motion window has conflicting model update")
                return copy.deepcopy(self._last_export_report)
            if window is not None:
                if (
                    type(window["start_update"]) is not int
                    or type(window["end_update"]) is not int
                    or window["start_update"] < 1
                    or window["end_update"] < window["start_update"]
                    or window["stage_revision"] != stage["id"]
                ):
                    raise ValueError("Motion sample window update/revision differs")
                self.bind_sample_window(window)
            all_values = (
                torch.cat(
                    (
                        self.count[:, None],
                        self.complete[:, None],
                        self.passed[:, None],
                        self.quality[:, None],
                        self.group_sums,
                    ),
                    -1,
                )
                .cpu()
                .tolist()
            )
            samples = self.sample_accounting.summary()
            student_rows = samples["student_samples_by_cohort"]
            all_rows = samples["all_transitions_by_cohort"]
            rows = []
            responses = self.response_groups.cpu().tolist() if response_checked else None
            fast = self.fast_groups.cpu().tolist() if self.fast_relay else None
            downhill_values = self.downhill_groups.cpu().tolist() if self.downhill else None
            dynamic_values = self.dynamic_groups.cpu().tolist() if self.outcome else None
            turn_values = self.turn_groups.cpu().tolist() if self.outcome else None
            matrix_values = self.matrix_groups.cpu().tolist() if self.matrix else None
            drift_values = self.stand_drift_groups.cpu().tolist() if self.maneuver else None
            drift_peak = self.stand_drift_peak.cpu().tolist() if self.maneuver else None
            parking_values = self.parking_groups.cpu().tolist() if self.audited else None
            receiver_values = self.receiver_groups.cpu().tolist() if self.receiver else None
            if self.relay_receive:
                from .relay_receive import report as relay_report

                receive = self.receive_groups.cpu().tolist()
            if self.unified:
                from .unified_progress import POSE_COLUMNS
                from .unified_progress import report as unified_report

                unified_values = self.unified_groups.cpu().tolist()
                unified_pose = self.unified_pose.cpu().tolist()
                unified_count = self.unified_pose_count.cpu().tolist()
            for i, a in enumerate(all_values):
                n = a[0]
                v = [x / n if n else None for x in a[4:]]
                rows.append(
                    dict(
                        key=stage["cohort_keys"][i],
                        command=stage["commands"][i],
                        height=stage["goal_heights_m"][i],
                        purpose=stage["cohort_purposes"][i],
                        profile=stage["identified_profiles"][i],
                        axis=stage["maneuver_tasks"][i],
                        endpoint=True,
                        slot_count=stage["slot_counts"][i],
                        actual_student_policy_samples=student_rows[i] if student_rows else None,
                        actual_all_transitions=all_rows[i] if all_rows else None,
                        sample_count_status=samples["window_status"],
                        ended_episodes=int(n),
                        completed_episodes=int(a[1]),
                        pass_fraction=a[2] / n if n else None,
                        quality_pass_fraction=a[3] / n if n else None,
                        progression_pass_fraction=a[2] / n if n else None,
                        mean_dual_support_fraction=v[0],
                        mean_physical_vx=v[1],
                        mean_physical_yaw=v[2],
                        height_MAE_m=v[3],
                        vx_MAE_mps=v[4],
                        yaw_MAE_rad_s=v[5],
                        pitch_abs_mean_rad=v[6],
                        roll_abs_mean_rad=v[7],
                        physical_HF_RMS_rad_s=v[8] ** 0.5 if n else None,
                        mean_uncommanded_lateral_mps=v[9],
                        hold_mean_rolling_forward_mps=v[10:12],
                        opposite_rolling_fraction=v[12],
                        mean_longest_double_support_loss_s=v[13],
                        evidence="completed stochastic training episodes, multiple policy versions",
                        independent_certificate=False,
                    )
                )
                if drift_values is not None and drift_values[i][0]:
                    observed, peak, over30, over45, longest30, longest45, failed_peak = (
                        drift_values[i]
                    )
                    rows[-1]["standing_drift"] = dict(
                        scored_episodes=int(observed),
                        mean_scored_peak_mps=peak / observed,
                        max_scored_peak_mps=drift_peak[i],
                        mean_time_above_030_s=over30 / observed,
                        mean_time_above_045_s=over45 / observed,
                        mean_longest_above_030_s=longest30 / observed,
                        mean_longest_above_045_s=longest45 / observed,
                        peak_failed_episodes=int(failed_peak),
                    )
                if response_checked:
                    extra = [x / n if n else None for x in responses[i]]
                    required = abs(stage["commands"][i][1]) > 0.05
                    minimum_gain = (
                        0.35
                        if self.unified and stage["maneuver_tasks"][i] == "straight_micro_yaw"
                        else (
                            stage.get("minimum_signed_yaw_gain", MINIMUM_SIGNED_YAW_GAIN)
                            if abs(stage["commands"][i][0]) > 0.05
                            else MINIMUM_SIGNED_YAW_GAIN
                        )
                    )
                    rows[-1].update(
                        yaw_response_required=required,
                        minimum_signed_yaw_gain=minimum_gain if required else None,
                        mean_signed_yaw_gain=extra[4] if required else None,
                        yaw_response_pass_fraction=extra[5] if required else None,
                        signed_roll_mean_rad=extra[0],
                        command_bank_mean_rad=extra[1],
                        measured_motion_bank_mean_rad=extra[2],
                        measured_motion_bank_MAE_rad=extra[3],
                        bank_diagnostic="measured vx*yaw projection; not independent force/curve certification",
                    )
                axis = stage["maneuver_tasks"][i]
                if self.matrix:
                    push_n, push_s, curb_n, hits = matrix_values[i]
                    if matrix.is_push_purpose(stage["cohort_purposes"][i]):
                        rows[-1].update(
                            push_recovered_within_5s_episodes=int(push_n),
                            push_mean_recover_s=push_s / push_n if push_n else None,
                        )
                    if axis in (matrix.SLOPE, matrix.CURB):
                        rows[-1]["nonwheel_contact_episodes"] = int(hits)
                    if axis == matrix.CURB:
                        rows[-1]["curb_native_runout_episodes"] = int(curb_n)
                if fast is not None and axis.startswith("relay_"):
                    nh, eh, nv, ev, offered, ready, transient_pass = fast[i]
                    rows[-1].update(
                        raise_command_MAE_m=eh / nh if nh else None,
                        ramp_speed_MAE_mps=ev / nv if nv else None,
                        launch_samples=int(offered),
                        true_support_launch_fraction=ready / n if n else None,
                        timed_response_pass_fraction=transient_pass / n if n else None,
                    )
                if self.relay_receive and axis.startswith("relay_"):
                    rows[-1]["relay_response"] = relay_report(
                        n, receive[i], receive=axis == "relay_receive"
                    )
                if self.unified:
                    rows[-1]["level_motion"] = {
                        key: value / unified_count[i] if unified_count[i] else None
                        for key, value in zip(POSE_COLUMNS, unified_pose[i], strict=True)
                    }
                    if axis in unified.AXES[:3]:
                        rows[-1]["unified_response"] = unified_report(
                            int(n), unified_values[i], axis, outcome=self.outcome
                        )
                        rows[-1]["unified_level"] = stage["unified_levels"][i]
                    if axis == "drop_catch":
                        release = stage["receiver_drop_cases"][i] if self.receiver else None
                        if release is None:
                            rows[-1]["equivalent_drop_range_m"] = list(
                                unified.DROP_LEVELS[stage["unified_levels"][i]][:2]
                            )
                        else:
                            from . import drop_receive

                            depth, attitude = release
                            rows[-1].update(
                                equivalent_drop_range_m=[depth * 0.01] * 2,
                                receiver_initial_pitch_roll_deg=(
                                    list(drop_receive.ATTITUDES[attitude])
                                    if attitude >= 0
                                    else "mixed"
                                ),
                                receiver=dict(
                                    zip(
                                        drop_receive.METRICS,
                                        map(int, receiver_values[i]),
                                        strict=True,
                                    )
                                ),
                            )
                        rows[-1]["drop_forward_speed_mps"] = stage["commands"][i][0]
                    if self.downhill and axis == downhill.AXIS:
                        rows[-1]["unified_level"] = stage["unified_levels"][i]
                        rows[-1]["downhill_response"] = downhill.report(
                            int(n),
                            downhill_values[i],
                            stage["downhill_risers"][i],
                            **(
                                dict(
                                    speed=stage["commands"][i][0],
                                    start_tread=stage["downhill_start_treads"][i],
                                    outcome=self.outcome,
                                )
                                if self.progressive_descent
                                else {}
                            ),
                        )
                    if self.outcome and (
                        axis == "dynamic_speed" or (self.maneuver and axis == matrix.SLOPE)
                    ):
                        purpose = stage["cohort_purposes"][i]
                        kind = (
                            ("ramp" if "_ramp_" in purpose else "step")
                            if self.maneuver
                            else purpose.split("_")[-2]
                        )
                        rows[-1]["dynamic_tracking"] = dynamic_response.report(
                            int(n),
                            dynamic_values[i],
                            kind,
                            abs(stage["commands"][i][0]),
                            zero_speed=self.zero_speed,
                        )
                    if self.audited and axis == matrix.SLOPE:
                        sampled, peaks, covered, stopped = parking_values[i]
                        rows[-1]["slope_parking"] = dict(
                            samples=int(sampled),
                            complete_episodes=int(covered),
                            stopped_episodes=int(stopped),
                            mean_complete_episode_peak_planar_speed_mps=(
                                peaks / covered if covered else None
                            ),
                        )
                    if self.outcome and axis == "level_turn":
                        rows[-1]["turn_transition"] = {
                            phase: {
                                "episodes_with_samples": int(episodes),
                                "mean_pitch_peak_rad": pitch / episodes if episodes else None,
                                "mean_roll_peak_rad": roll / episodes if episodes else None,
                            }
                            for phase, (episodes, pitch, roll) in zip(
                                ("entry", "exit"), turn_values[i], strict=True
                            )
                        }
                stair_runtime = getattr(self.env, "stair_runtime", None)
                if stair_runtime is not None and stage["terrain_families"][i] == "stair020":
                    rows[-1].update(
                        stair_rise_m=stage["stair_rise_m"],
                        stair_target_speed_mps=2.0,
                        full20cm=stage.get("stair_full_target", stage["stair_rise_m"] == 0.2),
                        **stair_runtime.row_statistics(i),
                    )
                    if "stair_support_phase" in stage:
                        rows[-1]["stair_support_phase"] = stage["stair_support_phase"]["name"]
            stair_runtime = getattr(self.env, "stair_runtime", None)
            if stair_runtime is not None:
                stair_runtime.extra_count.zero_()
                stair_runtime.extra_sums.zero_()
            self.count.zero_()
            self.complete.zero_()
            self.passed.zero_()
            self.quality.zero_()
            self.group_sums.zero_()
            if response_checked:
                self.response_groups.zero_()
            if self.fast_relay:
                self.fast_groups.zero_()
            if self.relay_receive:
                self.receive_groups.zero_()
            if self.unified:
                self.unified_groups.zero_()
                self.unified_pose.zero_()
                self.unified_pose_count.zero_()
            if self.downhill:
                self.downhill_groups.zero_()
            if self.outcome:
                self.dynamic_groups.zero_()
                self.turn_groups.zero_()
            if self.matrix:
                self.matrix_groups.zero_()
            if self.audited:
                self.parking_groups.zero_()
            if self.receiver:
                self.receiver_groups.zero_()
            if self.maneuver:
                self.stand_drift_groups.zero_()
                self.stand_drift_peak.zero_()
            result = dict(
                version=version,
                stage_revision=stage["id"],
                through_update=update,
                rows=rows,
                valid_student_steps=samples["student_policy_samples"],
                all_transitions=samples["all_transitions"],
                observed_policy_steps=samples["observed_policy_steps"],
                sample_accounting=samples,
                denominator="all ended student episodes; absent samples UNKNOWN; early failures included",
            )
            if self.zero_speed and self.low_stand_cohort >= 0:
                values = self.low_stand_window.cpu().tolist()
                result["low_stand_nominal_slots"] = [
                    dict(
                        slot=slot,
                        **dict(zip(LOW_STAND_WINDOW_COLUMNS, map(int, values[slot]), strict=True)),
                    )
                    for slot, cohort in enumerate(stage["sampling_slots"])
                    if cohort == self.low_stand_cohort
                ]
                self.low_stand_window.zero_()
            self._last_export_identity = identity
            self._last_export_report = copy.deepcopy(result)
            if window is not None:
                self.sample_accounting.advance(window)
            else:
                # Unnumbered legacy consumers cannot manufacture an update origin.
                self.sample_accounting.window.zero_()
                self.sample_accounting.window_policy_steps = 0
                self.sample_accounting.anchor = None
            return result

    return Episodes
