"""Explicit scene-specific Motion acceptance, shared by probes and selection.

This module only computes from observed physical samples. Teacher identity,
future scenario names and deployment control do not enter its decisions.
"""

from __future__ import annotations

import numpy as np

from .unified_level import ZERO_SPEED_MPS

VERSION = "motion_capability_acceptance_v3"
ZERO_SPEED_VERSION = "motion_capability_acceptance_v4"
LEGACY_VERSION = "motion_capability_acceptance_v2"
MODES = ("stand", "straight", "spin", "turn", "terrain", "height")
LIMITS = {
    "roll_rms_rad",
    "roll_peak_rad",
    "roll_std_rad",
    "pitch_rms_rad",
    "pitch_peak_rad",
    "mirror_rms_rad",
    "mirror_peak_rad",
    "vx_mae_mps",
    "vx_fraction",
    "yaw_mae_rad_s",
    "speed_rms_mps",
    "speed_peak_mps",
    "speed_std_mps",
    "dq_hf_rad_s",
    "dq_rms_rad_s",
    "height_mae_m",
    "wheel_differential_fraction",
    "ramp_mae_mps",
    "ramp_peak_error_mps",
    "recovery_deadline_s",
    "terrain_fraction",
}


def validate(config):
    if set(config) != {"version", "ability", "mode", "limits"} or config["version"] not in (
        VERSION,
        LEGACY_VERSION,
        ZERO_SPEED_VERSION,
    ):
        raise ValueError("Explicit Motion capability acceptance required")
    if config["mode"] not in MODES or config["ability"] not in {f"M0{i}" for i in range(1, 9)}:
        raise ValueError("Unknown Motion capability or mode")
    limits = config["limits"]
    if (
        not limits
        or not set(limits) <= LIMITS
        or any(
            not isinstance(v, int | float) or not np.isfinite(v) or v < 0 for v in limits.values()
        )
    ):
        raise ValueError("Finite explicit capability limits required")
    if (
        config["version"] == ZERO_SPEED_VERSION
        and config["mode"] == "stand"
        and any(limits.get(key) != ZERO_SPEED_MPS for key in ("vx_mae_mps", "speed_peak_mps"))
    ):
        raise ValueError("Motion v4 standing requires explicit 0.30 m/s MAE and planar peak")
    if config["mode"] in ("spin", "turn", "terrain") and set(limits) & {
        "mirror_rms_rad",
        "mirror_peak_rad",
    }:
        raise ValueError("Spin/turn/terrain must not force mirror symmetry")
    if config["mode"] == "turn" and set(limits) & {"roll_rms_rad", "roll_peak_rad"}:
        raise ValueError("Banked turns must allow inward roll")


def metrics(trace, case, summary):
    config = case["capability"]
    limits = config["limits"]
    current = config["version"] in (VERSION, ZERO_SPEED_VERSION)
    time = np.asarray(trace["time"])
    selected = (time >= case["score_window_s"][0]) & (time < case["score_window_s"][1])
    if selected.sum() < 1000:
        return dict(
            version=config["version"],
            ability=config["ability"],
            passed=False,
            checks={"coverage": False},
        )

    def take(k):
        return np.asarray(trace[k])[selected]

    roll, pitch, vx, yaw, command = (take(k) for k in ("roll", "pitch", "vx", "yaw", "command"))
    q, dq = take("q")[:, [0, 1, 3, 4]], take("dq")[:, [0, 1, 3, 4]]
    mirror = q[:, :2] - q[:, 2:] * [-1, 1]
    velocity = np.hypot(vx, take("vy"))
    world_evidence = True
    zero_stand = config["version"] == ZERO_SPEED_VERSION and config["mode"] == "stand"
    if (current and config["mode"] == "spin") or zero_stand:
        world_evidence = all(k in trace for k in ("vx_world", "vy_world"))
        if world_evidence:
            velocity = (
                np.hypot(take("vx_world"), take("vy_world"))
                if zero_stand
                else np.hypot(np.asarray(trace["vx_world"]), np.asarray(trace["vy_world"]))
            )
    mirror_rms = np.sqrt(np.mean(mirror**2, axis=0))
    wheel = take("dq")[:, [2, 5]]
    target_yaw = command[:, 1]
    differential = (wheel[:, 1] - wheel[:, 0]) * target_yaw > 0
    values = dict(
        roll_rms_rad=float(np.sqrt(np.mean(roll**2))),
        roll_peak_rad=float(np.abs(roll).max()),
        roll_std_rad=float(roll.std()),
        pitch_rms_rad=float(np.sqrt(np.mean(pitch**2))),
        pitch_peak_rad=float(np.abs(pitch).max()),
        mirror_rms_rad=float(mirror_rms.max() if current else np.sqrt(np.mean(mirror**2))),
        mirror_hip_rms_rad=float(mirror_rms[0]),
        mirror_active_rms_rad=float(mirror_rms[1]),
        mirror_peak_rad=float(np.abs(mirror).max()),
        vx_mae_mps=float(np.abs(vx - command[:, 0]).mean()),
        yaw_mae_rad_s=float(np.abs(yaw - target_yaw).mean()),
        speed_rms_mps=float(np.sqrt(np.mean(velocity**2))),
        speed_peak_mps=float(velocity.max()),
        speed_std_mps=float(velocity.std() if current and config["mode"] == "spin" else vx.std()),
        dq_hf_rad_s=float(max(summary.get("dq_band10_40_RMS_rad_s") or [float("inf")])),
        dq_rms_rad_s=float(np.sqrt(np.mean(dq**2, axis=0)).max()),
        height_mae_m=float(np.abs(take("height") - command[:, 2]).mean()),
        wheel_differential_fraction=float(differential.mean()),
    )
    checks = {
        "complete": bool(summary.get("completed")),
        "support": summary.get("dual_support_fraction", 0) > 0.6
        and summary.get("full_episode_dual_support_fraction", 0) > 0.6,
    }
    if current and config["mode"] == "spin":
        checks["world_velocity_evidence"] = world_evidence
    if zero_stand:
        checks["world_velocity_evidence"] = world_evidence
        checks["zero_velocity_command"] = bool((command[:, :2] == 0).all())
    for k, threshold in limits.items():
        if k in {
            "vx_fraction",
            "ramp_mae_mps",
            "ramp_peak_error_mps",
            "recovery_deadline_s",
            "terrain_fraction",
        }:
            continue
        if k == "vx_mae_mps":
            threshold = max(
                threshold, limits.get("vx_fraction", 0) * float(np.abs(command[:, 0]).mean())
            )
        checks[k] = (
            values[k] >= threshold if k == "wheel_differential_fraction" else values[k] <= threshold
        )
    if "ramp_mae_mps" in limits:
        full_command = np.asarray(trace["command"])[:, 0]
        changing = np.r_[False, np.abs(np.diff(full_command)) > 1e-7]
        # Expand staircase knots to their actual command periods. This scores
        # the full physical ramp, not just one integration sample per knot.
        ramp = np.convolve(changing.astype(int), np.ones(10, int), "full")[: len(time)] > 0
        if ramp.sum() < 100:
            checks["ramp_coverage"] = False
        else:
            error = np.abs(np.asarray(trace["vx"])[ramp] - full_command[ramp])
            values.update(ramp_mae_mps=float(error.mean()), ramp_peak_error_mps=float(error.max()))
            checks["ramp_mae_mps"] = values["ramp_mae_mps"] <= limits["ramp_mae_mps"]
            checks["ramp_peak_error_mps"] = (
                values["ramp_peak_error_mps"] <= limits["ramp_peak_error_mps"]
            )
    if current and "ramp_mae_mps" in limits and ramp.sum() >= 100:
        # Every signed speed band has its own tolerance. A high-speed command
        # must not loosen tracking around zero or in the reverse direction.
        actual = np.asarray(trace["vx"])
        bands = []
        for sign in (-1, 1):
            for low, high in zip(
                (0.0, 0.5, 1.0, 2.0, 3.0), (0.5, 1.0, 2.0, 3.0, 3.600001), strict=True
            ):
                rows = ramp & (sign * full_command > low) & (sign * full_command <= high)
                if rows.sum() < 100:
                    continue
                mae = float(np.abs(actual[rows] - full_command[rows]).mean())
                tolerance = max(
                    limits["vx_mae_mps"],
                    limits.get("vx_fraction", 0) * float(np.abs(full_command[rows]).mean()),
                )
                bands.append(
                    dict(
                        sign=sign,
                        speed_interval_mps=[low, high],
                        samples=int(rows.sum()),
                        mae_mps=mae,
                        tolerance_mps=tolerance,
                        passed=mae <= tolerance,
                    )
                )
        values["ramp_speed_bands"] = bands
        checks["ramp_speed_bands"] = bool(bands) and all(row["passed"] for row in bands)
    if "recovery_deadline_s" in limits:
        checks["recovery_deadline_s"] = bool(summary.get("events")) and all(
            e.get("quiet_1s_recovery_s") is not None
            and e["quiet_1s_recovery_s"] <= limits["recovery_deadline_s"]
            for e in summary["events"]
        )
    if "terrain_fraction" in limits:
        values["terrain_fraction"] = (
            float((take("terrain") == case["terrain"]).mean()) if "terrain" in trace else 0.0
        )
        checks["terrain_fraction"] = values["terrain_fraction"] >= limits["terrain_fraction"]
    return dict(
        version=config["version"],
        ability=config["ability"],
        mode=config["mode"],
        values=values,
        checks=checks,
        passed=all(checks.values()),
    )
