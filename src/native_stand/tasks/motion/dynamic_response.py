"""Causal tracking of the existing Motion step, burst and ramp commands."""

from __future__ import annotations

import math

import torch

from . import unified_level as u

PHASES = ("forward", "brake_forward", "reverse", "brake_reverse")
FIELDS = (
    "samples",
    "absolute_error",
    "response_count",
    "response_time_s",
    "peak_overshoot",
    "brake_travel_m",
    "transition_samples",
    "transition_pitch_peak",
    "transition_roll_peak",
    "steady_pitch_peak",
    "steady_roll_peak",
    "steady_pitch_squares",
    "steady_roll_squares",
    "steady_hip_mirror_squares",
    "steady_active_mirror_squares",
    "ramp_band_samples",
    "ramp_band_relative_error",
)
RAMP_BANDS = ("under_1_mps", "1_to_2_mps", "at_least_2_mps")
START, END = 100, 1300
GRACE = round(u.DYNAMIC_RESPONSE_GRACE_S * 100)
BURST_RAMP = round(u.DYNAMIC_BURST_RAMP_S * 100)


class DynamicResponse:
    def __init__(self, count, *, device, zero_speed=False):
        self.zero_speed = zero_speed
        self.stop_speed = u.ZERO_SPEED_MPS if zero_speed else u.DYNAMIC_STOP_SPEED_MPS
        self.count = torch.zeros(count, len(PHASES), device=device)
        self.errors = self.count.clone()
        self.brake_peak = self.count.clone() if zero_speed else None
        self.overshoot = self.count.clone()
        self.brake_travel = self.count.clone()
        self.transient_count = self.count.clone()
        self.transient_peak = self.count.new_zeros((*self.count.shape, 2))
        self.steady_peak = self.transient_peak.clone()
        self.steady_squares = self.count.new_zeros((*self.count.shape, 4))
        self.ramp_count = self.count.clone()
        self.ramp_relative = self.count.clone()
        self.streak = self.count.long()
        self.response = self.streak.clone().fill_(-1)
        self.directions = self.count.new_tensor([1, -1, -1, 1])
        self.endpoints = self.count.new_tensor([1, 0, -1, 0])
        self.braking = self.endpoints == 0
        self.transient_limit = self.count.new_tensor([u.DYNAMIC_TRANSITION_PITCH, u.ANGLE_PEAK])
        self.steady_rms_limits_sq = self.count.new_tensor(
            [u.ANGLE_RMS, u.ANGLE_RMS, u.MIRROR_RMS, u.MIRROR_RMS]
        ).square()
        self.ramp_column = torch.arange(len(PHASES), device=device) == 0
        self.step_edges = self.streak.new_tensor([round(x * 100) for x in u.DYNAMIC_STEP_EDGES])
        self.burst_edges = self.streak.new_tensor([round(x * 100) for x in u.DYNAMIC_BURST_EDGES])

    def _edges_and_ends(self, kind):
        edges = torch.where((kind == 2)[:, None], self.burst_edges, self.step_edges)
        return edges, torch.cat((edges[:, 1:], torch.full_like(edges[:, :1], END)), -1)

    def reset(self, ids):
        for field in (
            self.count,
            self.errors,
            self.overshoot,
            self.streak,
            self.brake_travel,
            self.transient_count,
            self.transient_peak,
            self.steady_peak,
            self.steady_squares,
            self.ramp_count,
            self.ramp_relative,
        ):
            field[ids] = 0
        self.response[ids] = -1
        if self.zero_speed:
            self.brake_peak[ids] = 0

    def observe(self, *, ticks, kind, target, command, actual, posture, valid):
        age = ticks[:, None]
        tolerance = (0.15 * target.abs()[:, None]).clamp_min(0.20)
        edges, ends = self._edges_and_ends(kind)
        elapsed = age - edges
        physical_ramp = torch.where(kind[:, None] == 2, BURST_RAMP, 0)
        live = valid[:, None] & (kind != 1)[:, None] & (elapsed >= 0) & (age < ends)
        ramp = valid[:, None] & (kind == 1)[:, None] & self.ramp_column
        ramp &= (age >= START) & (age < END)
        # The grace starts after the actual command reaches the plateau.
        scored = (live & (elapsed >= physical_ramp + GRACE)) | ramp
        self.count.add_(scored)
        transition = live & (elapsed < physical_ramp + GRACE)
        self.transient_count.add_(transition)
        angles = posture[:, None, :2].abs()
        self.transient_peak.copy_(
            torch.maximum(self.transient_peak, torch.where(transition[..., None], angles, 0))
        )
        self.steady_peak.copy_(
            torch.maximum(self.steady_peak, torch.where(scored[..., None], angles, 0))
        )
        squares = posture[:, [0, 1, 4, 5]].square()[:, None, :]
        self.steady_squares.add_(torch.where(scored[..., None], squares, 0))
        error = (actual - command).abs()[:, None]
        self.errors.add_(torch.where(scored, error, 0))
        if self.zero_speed:
            self.brake_peak.copy_(
                torch.maximum(
                    self.brake_peak, torch.where(scored & self.braking, actual.abs()[:, None], 0)
                )
            )
        speed = command.abs()
        bands = torch.stack((speed < 1.0, (speed >= 1.0) & (speed < 2.0), speed >= 2.0), -1)
        measured_ramp = bands & ramp[:, :1]
        self.ramp_count[:, :3].add_(measured_ramp)
        relative = error / (0.15 * speed[:, None]).clamp_min(0.20)
        self.ramp_relative[:, :3].add_(torch.where(measured_ramp, relative, 0))
        response_tolerance = torch.where(self.braking, self.stop_speed, tolerance)
        stable = live & (elapsed >= physical_ramp) & (error <= response_tolerance)
        # Body longitudinal speed is measured before reset. Integrate
        # travel toward the old target until the first sustained near-stop.
        direction = self.directions * torch.where(target[:, None] < 0, -1, 1)
        approach_speed = (-actual[:, None] * direction).clamp_min(0)
        self.brake_travel.add_(
            torch.where(live & self.braking & (self.response < 0), 0.01 * approach_speed, 0)
        )
        self.streak.copy_(torch.where(stable, self.streak + 1, 0))
        hit = (self.streak >= u.DYNAMIC_RESPONSE_DWELL_STEPS) & (self.response < 0)
        self.response.copy_(torch.where(hit, elapsed, self.response))
        # During braking, overshoot means crossing zero in the opposite
        # direction; still travelling in the original direction is lag.
        overshoot = ((actual[:, None] - target[:, None] * self.endpoints) * direction).clamp_min(0)
        self.overshoot.copy_(torch.maximum(self.overshoot, torch.where(live, overshoot, 0)))

    def summary(self, ids, *, kind, target, slope=None):
        c = self.count[ids]
        error = self.errors[ids]
        accepted = self.response[ids] >= 0
        tolerance = (0.15 * target.abs()).clamp_min(0.20)
        edges, ends = self._edges_and_ends(kind)
        expected = ends - edges - GRACE - torch.where(kind[:, None] == 2, BURST_RAMP, 0)
        step_covered = (c >= (0.90 * expected).ceil()).all(-1)
        grace_samples = (0.90 * (ends - edges - expected)).ceil()
        transition_count = self.transient_count[ids]
        step_covered &= (transition_count >= grace_samples).all(-1)
        limit = tolerance[:, None]
        if self.zero_speed:
            limit = torch.where(self.braking, self.stop_speed, limit)
        step_pass = step_covered & (error <= c * limit).all(-1) & accepted.all(-1)
        if self.zero_speed:
            step_pass &= (self.brake_peak[ids] <= self.stop_speed).all(-1)
        ramp_covered = c[:, 0] >= 1150
        ramp_samples = self.ramp_count[ids]
        ramp_relative = self.ramp_relative[ids]
        ramp_pass = ramp_covered & (ramp_relative <= ramp_samples).all(-1)
        ramp = kind == 1
        steady_sq = self.steady_squares[ids]
        steady_peak = self.steady_peak[ids]
        transient_peak = self.transient_peak[ids]
        steady_ok = (steady_peak <= u.ANGLE_PEAK).all(-1) & (
            steady_sq <= c[..., None] * self.steady_rms_limits_sq
        ).all(-1)
        if slope is not None:
            terrain_steady_ok = (steady_peak <= math.radians(u.ROUGH_PEAK_DEG)).all(-1) & (
                steady_sq[..., :2] <= c[..., None] * math.radians(u.ROUGH_RMS_DEG) ** 2
            ).all(-1)
            steady_ok = torch.where(slope[:, None], terrain_steady_ok, steady_ok)
        transition_ok = (transient_peak <= self.transient_limit).all(dim=(-1, -2))
        packed = torch.cat(
            (
                torch.stack(
                    (
                        c,
                        error,
                        accepted,
                        self.response[ids].clamp_min(0) * 0.01,
                        self.overshoot[ids],
                        self.brake_travel[ids],
                        transition_count,
                    ),
                    -1,
                ),
                transient_peak,
                steady_peak,
                steady_sq,
                ramp_samples[..., None],
                ramp_relative[..., None],
            ),
            -1,
        )
        return (
            torch.where(ramp, ramp_covered, step_covered),
            torch.where(ramp, steady_ok[:, 0], steady_ok.all(-1) & transition_ok),
            torch.where(ramp, ramp_pass, step_pass),
            packed,
        )


def report(sample_count, rows, kind, target, *, zero_speed=False):
    result = []
    for name, values in zip(
        ("continuous_ramp",) if kind == "ramp" else PHASES,
        rows,
        strict=kind != "ramp",
    ):
        v = dict(zip(FIELDS, values, strict=True))
        n, hits = v["samples"], v["response_count"]
        result.append(
            dict(
                phase=name,
                speed_samples=int(n),
                speed_MAE_mps=v["absolute_error"] / n if n else None,
                response_episodes=int(hits) if kind != "ramp" else None,
                mean_response_s=v["response_time_s"] / hits if hits else None,
                mean_peak_overshoot_mps=v["peak_overshoot"] / sample_count
                if sample_count and kind != "ramp"
                else None,
                mean_brake_travel_m=v["brake_travel_m"] / sample_count
                if sample_count and name.startswith("brake_")
                else None,
                transition_samples=int(v["transition_samples"]),
                **{
                    f"mean_{p}_peak_rad": v[p + "_peak"] / sample_count if sample_count else None
                    for p in ("transition_pitch", "transition_roll", "steady_pitch", "steady_roll")
                },
                **{
                    f"steady_{p}_RMS_rad": (v[f"steady_{p}_squares"] / n) ** 0.5 if n else None
                    for p in ("pitch", "roll", "hip_mirror", "active_mirror")
                },
            )
        )
    bands = []
    if kind == "ramp":
        index = FIELDS.index("ramp_band_samples")
        for band, row in zip(RAMP_BANDS, rows[:3], strict=True):
            n = row[index]
            bands.append(
                dict(
                    band=band,
                    samples=int(n),
                    mean_error_over_tolerance=row[index + 1] / n if n else None,
                )
            )
    return dict(
        waveform=kind,
        target_amplitude_mps=target,
        steady_mae_tolerance_mps=max(0.20, 0.15 * target),
        transition_grace_s=None if kind == "ramp" else u.DYNAMIC_RESPONSE_GRACE_S,
        brake_response_speed_mps=(
            None if kind == "ramp" else u.ZERO_SPEED_MPS if zero_speed else u.DYNAMIC_STOP_SPEED_MPS
        ),
        phases=result,
        ramp_speed_bands=bands,
    )
