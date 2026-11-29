"""Causal tracking of the existing Motion step, burst and ramp commands."""

from __future__ import annotations

import torch

from . import unified_level as u

PHASES = ("forward", "brake_forward", "reverse", "brake_reverse")
FIELDS = ("samples", "absolute_error", "response_count", "response_time_s", "peak_overshoot")
START, END = 100, 1300
GRACE = round(u.DYNAMIC_RESPONSE_GRACE_S * 100)
BURST_RAMP = round(u.DYNAMIC_BURST_RAMP_S * 100)


class DynamicResponse:
    def __init__(self, count, *, device):
        self.count = torch.zeros(count, len(PHASES), device=device)
        self.errors = self.count.clone()
        self.overshoot = self.count.clone()
        self.streak = self.count.long()
        self.response = self.streak.clone().fill_(-1)
        self.directions = self.count.new_tensor([1, -1, -1, 1])
        self.endpoints = self.count.new_tensor([1, 0, -1, 0])
        self.ramp_column = torch.arange(len(PHASES), device=device) == 0
        self.step_edges = self.streak.new_tensor([round(x * 100) for x in u.DYNAMIC_STEP_EDGES])
        self.burst_edges = self.streak.new_tensor([round(x * 100) for x in u.DYNAMIC_BURST_EDGES])

    def _edges_and_ends(self, kind):
        edges = torch.where((kind == 2)[:, None], self.burst_edges, self.step_edges)
        return edges, torch.cat((edges[:, 1:], torch.full_like(edges[:, :1], END)), -1)

    def reset(self, ids):
        for field in (self.count, self.errors, self.overshoot, self.streak):
            field[ids] = 0
        self.response[ids] = -1

    def observe(self, *, ticks, kind, target, command, actual, valid):
        age = ticks[:, None]
        amp = target.abs()[:, None]
        tolerance = (0.15 * amp).clamp_min(0.20)
        edges, ends = self._edges_and_ends(kind)
        elapsed = age - edges
        physical_ramp = torch.where(kind[:, None] == 2, BURST_RAMP, 0)
        live = valid[:, None] & (kind != 1)[:, None] & (elapsed >= 0) & (age < ends)
        ramp = valid[:, None] & (kind == 1)[:, None] & self.ramp_column
        ramp &= (age >= START) & (age < END)
        # The grace starts after the actual command reaches the plateau.
        scored = (live & (elapsed >= physical_ramp + GRACE)) | ramp
        self.count.add_(scored)
        error = (actual - command).abs()[:, None]
        self.errors.add_(torch.where(scored, error, 0))
        stable = live & (elapsed >= physical_ramp) & (error <= tolerance)
        self.streak.copy_(torch.where(stable, self.streak + 1, 0))
        hit = (self.streak >= u.DYNAMIC_RESPONSE_DWELL_STEPS) & (self.response < 0)
        self.response.copy_(torch.where(hit, elapsed, self.response))
        # During braking, overshoot means crossing zero in the opposite
        # direction; still travelling in the original direction is lag.
        overshoot = ((actual[:, None] - amp * self.endpoints) * self.directions).clamp_min(0)
        self.overshoot.copy_(torch.maximum(self.overshoot, torch.where(live, overshoot, 0)))

    def summary(self, ids, *, kind, target):
        c = self.count[ids]
        error = self.errors[ids]
        accepted = self.response[ids] >= 0
        tolerance = (0.15 * target.abs()).clamp_min(0.20)
        edges, ends = self._edges_and_ends(kind)
        expected = ends - edges - GRACE - torch.where(kind[:, None] == 2, BURST_RAMP, 0)
        step_covered = (c >= (0.90 * expected).ceil()).all(-1)
        step_pass = step_covered & (error <= c * tolerance[:, None]).all(-1) & accepted.all(-1)
        ramp_covered = c[:, 0] >= 1150
        ramp_pass = ramp_covered & (error[:, 0] <= c[:, 0] * tolerance)
        ramp = kind == 1
        packed = torch.stack(
            (c, error, accepted, self.response[ids].clamp_min(0) * 0.01, self.overshoot[ids]), -1
        )
        return (
            torch.where(ramp, ramp_covered, step_covered),
            torch.where(ramp, ramp_pass, step_pass),
            packed,
        )


def report(sample_count, rows, kind, target):
    result = []
    for name, (n, error, hits, time_s, overshoot) in zip(
        ("continuous_ramp",) if kind == "ramp" else PHASES,
        rows,
        strict=kind != "ramp",
    ):
        result.append(
            dict(
                phase=name,
                speed_samples=int(n),
                speed_MAE_mps=error / n if n else None,
                response_episodes=int(hits) if kind != "ramp" else None,
                mean_response_s=time_s / hits if hits else None,
                mean_peak_overshoot_mps=overshoot / sample_count
                if sample_count and kind != "ramp"
                else None,
            )
        )
    return dict(
        waveform=kind,
        target_amplitude_mps=target,
        steady_mae_tolerance_mps=max(0.20, 0.15 * target),
        transition_grace_s=None if kind == "ramp" else u.DYNAMIC_RESPONSE_GRACE_S,
        phases=result,
    )
