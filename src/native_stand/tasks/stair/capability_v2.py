"""Physical scoring for the v2 Stair matrix; contains no policy or C routing."""

import math
from dataclasses import dataclass

import numpy as np

VERSION = "stair_capability_matrix_v2"
LOAD_MS = 50
REAR_M = 0.05
IMPACT_N = 5.0
PITCH_GUARD, ROLL_GUARD = 0.85, 0.50
SPEED_BUCKETS = ("1.2–1.6", "1.6–1.9", "1.9–2.2")


def speed_bucket(v):
    if v is None:
        return "no_impact"
    if not 1.2 <= v <= 2.2:
        return "outside"
    return SPEED_BUCKETS[int(v >= 1.6) + int(v >= 1.9)]


def clear_and_supported(rear, bottom, edge, top, loads, up, weight):
    clear = bool(rear.min() >= edge - 0.005 and bottom.min() >= top - 0.010)
    return clear, bool(
        clear and loads.min() >= 2.0 and loads.sum() >= 0.60 * weight and loads.sum() >= 0.70 * up
    )


@dataclass
class LoadWindow:
    held_ms: int = 0
    first: int | None = None
    first50: int | None = None
    peak_ms: int = 0

    def observe(self, tick, supported):
        self.held_ms = self.held_ms + 1 if supported else 0
        self.peak_ms = max(self.peak_ms, self.held_ms)
        if supported and self.first is None:
            self.first = tick
        if self.held_ms == LOAD_MS and self.first50 is None:
            self.first50 = tick

    def eligible(self, rear_margin):
        return self.held_ms >= LOAD_MS and rear_margin + 1e-12 >= REAR_M

    def violations(self, rear_margin):
        return [
            reason
            for status, reason in (
                (self.held_ms == 0, "no_true_support_at_adoption"),
                (0 < self.held_ms < LOAD_MS, "support_window_short_at_adoption"),
                (rear_margin + 1e-12 < REAR_M, "rear_margin_below_5cm_at_adoption"),
            )
            if status
        ]


@dataclass
class StandWindow:
    held_ms: int = 0
    origin: tuple | None = None

    def observe(self, s, *, top, supported, high=False):
        target, tolerance, dwell = (0.40, 0.015, 150) if high else (0.25, 0.025, 500)
        if not (
            supported
            and abs(s.z - top - target) <= tolerance
            and max(abs(s.vx), abs(s.vy)) <= 0.05
            and max(abs(s.pitch), abs(s.roll)) <= math.radians(5)
            and s.omega <= 0.35
        ):
            self.held_ms = 0
            self.origin = None
            return False
        if self.origin is None or (
            not high and math.hypot(s.x - self.origin[0], s.y - self.origin[1]) > 0.02
        ):
            self.held_ms = 0
            self.origin = (s.x, s.y)
        self.held_ms += 1
        return self.held_ms >= dwell


def contact_side(left, right):
    if left is None and right is None:
        return "none"
    if left is None:
        return "right_only"
    if right is None:
        return "left_only"
    if abs(left - right) <= 5:
        return "near_simultaneous"
    return "left_first" if left < right else "right_first"


def summary(rows, *, two_step):
    """Keep all attempts, and distinguish a real C adoption from a v2 pass."""
    from collections import Counter

    keys = [
        (0, "impact"),
        (0, "stair_adopt"),
        (0, "clear"),
        (0, "motion_adopt"),
        (0, "qualified_adopt"),
    ]
    if two_step:
        keys += [
            (0, "stand_high"),
            (1, "impact"),
            (1, "stair_adopt"),
            (1, "clear"),
            (1, "motion_adopt"),
            (1, "qualified_adopt"),
            (1, "stand_low"),
        ]
    return dict(
        attempts=len(rows),
        funnel={
            f"{i + 1}_{key}": sum(key in row["stages"][i]["events"] for row in rows)
            for i, key in keys
        },
        complete=sum(row["complete"] for row in rows),
        physical_terminal_success=sum(row["terminal"] == "complete" for row in rows),
        first_failure=dict(Counter(row["first_failure"] or "none" for row in rows)),
        terminal=dict(Counter(row["terminal"] for row in rows)),
        unsafe_return=sum(row["unsafe_return"] for row in rows),
        approach_side=dict(Counter(row["stages"][0]["contact_side"] for row in rows)),
        approach_speed=dict(Counter(row["stages"][0]["speed_bucket"] for row in rows)),
        entry=dict(Counter(row["stages"][0]["entry"] for row in rows)),
    )


def stats(values):
    x = [v for v in values if v is not None]
    if not x:
        return {"n": 0}
    return dict(
        n=len(x), min=min(x), p50=float(np.median(x)), p90=float(np.quantile(x, 0.9)), max=max(x)
    )


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def reject_solver_flashes(supported, excess_gap_mm, step):
    """Offline sensitivity: only bridge short, bounded gaps between true loads."""
    raw = np.asarray(supported, dtype=bool)
    filtered = raw.copy()
    for a, b in runs(~raw):
        if (
            0 < a < b < len(raw)
            and b - a <= 2
            and np.all(step[a - 1 : b + 1] == step[a])
            and np.max(excess_gap_mm[a:b]) <= 0.5
        ):
            filtered[a:b] = True
    return filtered
