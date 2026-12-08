"""C false-entry negatives on the frozen Motion plane, without a Stair surface."""

import numpy as np

from native_stand.tasks.stair.capability_v2 import PITCH_GUARD, ROLL_GUARD

from .stair_probe_firmware import C_FIELDS

FLAT_VERSION = "stair_c_flat_negative_v1"
FLAT_CASES = ("cruise", "accel_brake", "small_yaw", "body_push")
END_MS = 8000
PULSE_START_MS, PULSE_MS = 5300, 120
PULSE_WORLD_N = (21.0, -33.0, 0.0)


class FlatNegative:
    def __init__(self, case):
        self.kind = case["flat_case"]
        self.speed = case["requested_mps"]
        self.max_forward_mps = 0.0
        self.pulse_ticks = 0

    def command(self, tick):
        h = 0.34 + 0.06 * np.clip((tick - 200) / 500, 0, 1)
        throttle = np.clip((tick - 1300) / 1200, 0, 1)
        yaw = 0.0
        if self.kind == "accel_brake":
            throttle *= 1 - np.clip((tick - 4700) / 1000, 0, 1)
            throttle = max(throttle, np.clip((tick - 6000) / 1000, 0, 1))
        elif self.kind == "small_yaw":
            yaw = 0.18 * (np.cos((tick - 3800) * np.pi / 1800) - 1) if tick >= 3800 else 0.0
        return float(self.speed * throttle), float(yaw), float(h)

    def disturb(self, player, tick):
        force = player.data.xfrc_applied[player.robot_body]
        force[:] = 0
        if self.kind == "body_push" and PULSE_START_MS <= tick < PULSE_START_MS + PULSE_MS:
            force[:3] = PULSE_WORLD_N
            self.pulse_ticks += 1

    def observe(self, sample, weight, events):
        self.max_forward_mps = max(self.max_forward_mps, sample.vx)
        if abs(sample.pitch) >= PITCH_GUARD or abs(sample.roll) >= ROLL_GUARD:
            return "flat_attitude_guard"
        if sample.z < 0.11 or sample.chassis_up >= 0.30 * weight:
            return "flat_chassis_guard"
        if "stair_adopt" in events:
            return "flat_false_stair_adopt"
        if sample.tick >= END_MS:
            return "flat_false_detect" if "c_detect" in events else "flat_exposure_complete"
        return None

    def result(self, last, c_samples, events):
        ticks = np.asarray(c_samples)
        col = C_FIELDS.index
        permitted = ticks[:, col("can_enter")] > 0
        high = ticks[:, col("adopted_height_m")] >= 0.40 - 1e-6
        return dict(
            version=FLAT_VERSION,
            kind=self.kind,
            planned_ms=END_MS,
            observed_ms=last.tick,
            c_eligible_high_samples=int((permitted & high).sum()),
            max_forward_mps=self.max_forward_mps,
            disturbance_ticks=self.pulse_ticks,
            false_detect="c_detect" in events,
            false_stair_adopt="stair_adopt" in events,
        )


def flat_summary(rows):
    from collections import Counter

    evidence = [row["flat_negative"] for row in rows]
    return dict(
        attempts=len(rows),
        fully_exposed=sum(r["terminal"] == "flat_exposure_complete" for r in rows),
        with_c_eligible_high_samples=sum(r["c_eligible_high_samples"] > 0 for r in evidence),
        minimum_pulse_ticks=min(
            (r["disturbance_ticks"] for r in evidence if r["kind"] == "body_push"), default=None
        ),
        false_detect=sum(r["false_detect"] for r in evidence),
        false_stair_adopt=sum(r["false_stair_adopt"] for r in evidence),
        terminal=dict(Counter(row["terminal"] for row in rows)),
    )
