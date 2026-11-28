"""Versioned Motion050 v4 contract: dynamic tracking, multi-height, H1 rough, and 10-step stair descent."""

from __future__ import annotations

import math

import torch

from . import unified_level as v3

COURSE = "motion040_unified_dynamic_terrain_stairdown_v4"
PROGRAM = "motion040_unified_dynamic_terrain_stairdown_schedule_v4"
REWARD = "motion_flat_dynamic_terrain_stairdown_v4"
ASSET_KEY = "motion_unified_v4"

AXES = (
    "relay_brake025",
    "relay_brake_rise_launch",
    "drop_catch",
    "level_turn",
    "straight_micro_yaw",
    "dynamic_speed",
    "stair_down_10",
    "rough_h1",
    "multi_height",
)
BRAKE, LAUNCH, DROP, TURN, MICRO, DYNAMIC, STAIR_DOWN, ROUGH, MULTI_HEIGHT = range(1, 10)

SHORT_STEPS = v3.SHORT_STEPS
DYNAMIC_STEPS = 1500
STAIR_DOWN_STEPS_MAX = 1400
ROUGH_STEPS = 1500
TURN_STEPS = 2200

BUFFER_MS = v3.BUFFER_MS
STAIR_DOWN_BUFFER_MS = 200
ANGLE_PEAK = v3.ANGLE_PEAK
ANGLE_RMS = v3.ANGLE_RMS
DYNAMIC_TRANSIENT_PEAK = math.radians(8)
ROUGH_ANGLE_RMS = math.radians(5)
ROUGH_ANGLE_PEAK = math.radians(10)
MIRROR_RMS = v3.MIRROR_RMS
DEADBAND = v3.DEADBAND

STAIR_DOWN_COUNT = 10
STAIR_DOWN_TREAD_M = 0.55
STAIR_DOWN_EDGE_M = 2.0
STAIR_DOWN_WIDTH_M = 6.0
STAIR_DOWN_LOWER_LEN_M = 14.0
STAIR_DOWN_DROPS = (0.12, 0.16, 0.20)

ROUGH_FAMILIES = {
    "waves": "steep_waves_H1",
    "cobbles": "cobblestones_H1",
    "rubble": "broken_rubble_H1",
    "pitted": "pitted_road_H1",
}

DYNAMIC_KIND_STEP = 0
DYNAMIC_KIND_RAMP = 1
DYNAMIC_KIND_BURST = 2

DR_AMPLITUDES = [0.25, 0.5]
FRACTIONS = dict(clean=0.06, combined=0.06, anchors=0.18, focus=0.70)
WEIGHTS = dict(
    zip(
        AXES,
        (0.08, 0.08, 0.12, 0.06, 0.04, 0.18, 0.18, 0.14, 0.12),
        strict=True,
    )
)
TARGETS = dict(
    zip(
        AXES,
        (
            [[0, 0, 0.25]] * 3,
            [[1.4, 0, 0.40], [1.7, 0, 0.40], [2.0, 0, 0.40]],
            [[2.0, 0, 0.34]] * 3,
            [[1.5, 0.40, 0.34], [2.2, 0.60, 0.34], [3.0, 0.80, 0.34], [3.0, 1.0, 0.34]],
            [[1.0, 0.0, 0.34], [2.0, 0.0, 0.34], [3.0, 0.0, 0.34]],
            [[1.5, 0.0, 0.34], [2.2, 0.0, 0.34], [3.0, 0.0, 0.34], [3.6, 0.0, 0.34]],
            [[1.0, 0.0, 0.34], [1.2, 0.0, 0.34], [1.5, 0.0, 0.34]],
            [[0.8, 0.0, 0.34], [1.4, 0.0, 0.34], [2.0, 0.0, 0.34], [2.6, 0.0, 0.34]],
            [[0.8, 0.35, 0.25], [1.2, 0.50, 0.25], [1.8, 0.65, 0.25]],
        ),
        strict=True,
    )
)
ANCHORS = dict(v3.ANCHORS)


def validate_course(config):
    if (
        config["command_program_version"] != PROGRAM
        or config["targets"] != TARGETS
        or config["fractions"] != FRACTIONS
        or config["focus_weights"] != WEIGHTS
        or config["anchors"] != ANCHORS
        or config["minimum_signed_yaw_gain"] != 0.75
        or config["DR_amplitudes"] != DR_AMPLITUDES
        or config.get("terrain_by_axis") != {"stair_down_10": "stair_down_10"}
    ):
        raise ValueError(
            "Unified Motion v4 must use its nine explicit axes, moderate DR [0.25, 0.50], and stair_down_10"
        )


def axis_id(name):
    return AXES.index(name) + 1 if name in AXES else 0


def variants(axis, target):
    """Fixed cohort keys for both DR profiles; total rows across 9 axes stay well under 128."""
    vx, yaw, height = target
    if axis == "level_turn":
        return [(f"{i}_{j}", (i * vx, j * yaw, height), 0.25) for i in (-1, 1) for j in (-1, 1)]
    if axis == "straight_micro_yaw":
        return [(f"{i}_0.34", (i * vx, 0.25, 0.34), 0.5) for i in (-1, 1)]
    if axis == "drop_catch":
        return [
            ("0.0_0.34", (0.0, 0.0, 0.34), 0.20),
            ("1.0_0.34", (1.0, 0.0, 0.34), 0.25),
            ("2.0_0.34", (2.0, 0.0, 0.34), 0.35),
            ("2.5_0.40", (2.5, 0.0, 0.40), 0.20),
        ]
    if axis == "dynamic_speed":
        return [
            ("step_034", (vx, 0.0, 0.34), 0.26),
            ("ramp_034", (vx, 0.0, 0.34), 0.24),
            ("burst_034", (vx, 0.0, 0.34), 0.22),
            ("step_025", (min(vx, 2.0), 0.0, 0.25), 0.14),
            ("step_040", (min(vx, 2.5), 0.0, 0.40), 0.14),
        ]
    if axis == "stair_down_10":
        return [
            ("h034", (vx, 0.0, 0.34), 0.75),
            ("h028", (vx, 0.0, 0.28), 0.25),
        ]
    if axis == "rough_h1":
        return [(tag, (vx, 0.0, 0.34), 0.25) for tag in ROUGH_FAMILIES]
    if axis == "multi_height":
        return [
            ("stand_020", (0.0, 0.0, 0.20), 0.16),
            ("straight_020", (min(vx, 1.0), 0.0, 0.20), 0.16),
            ("straight_025", (vx, 0.0, 0.25), 0.18),
            ("straight_030", (vx, 0.0, 0.30), 0.18),
            ("turn_025", (min(vx, 1.4), yaw, 0.25), 0.16),
            ("turn_040", (min(vx, 1.8), -yaw, 0.40), 0.16),
        ]
    return [("base", target, 1.0)]


def terrain_family(axis, tag):
    if axis == "rough_h1" and tag in ROUGH_FAMILIES:
        return ROUGH_FAMILIES[tag]
    if axis == "stair_down_10":
        return "stair_down_10"
    return "flat"


def dynamic_kind_from_purpose(purpose):
    if "_ramp_" in purpose:
        return DYNAMIC_KIND_RAMP
    if "_burst_" in purpose:
        return DYNAMIC_KIND_BURST
    return DYNAMIC_KIND_STEP


def roll_target(command):
    return torch.zeros_like(command[:, 1])


def modes(command, axis, *, asymmetric, is_flat):
    moving = command[:, 0].abs() > 0.05
    turning = command[:, 1].abs() > 0.05
    micro = (axis == MICRO) | (
        (axis != TURN) & (axis != MULTI_HEIGHT) & (command[:, 1].abs() <= 0.25) & moving
    )
    travel = moving & turning & ~micro
    spin = ~moving & turning & (axis != MICRO)
    straight = moving & ~travel
    standing = ~moving & ~spin
    # Symmetry required ONLY on flat standing and flat straight (including dynamic_speed and micro_yaw).
    # In-place spin, traveling turns (0.34m or multi-height), rough H1 terrains, and descending stairs
    # do NOT require bilateral leg symmetry.
    symmetry = (straight | standing) & ~asymmetric
    symmetry &= (axis != STAIR_DOWN) & (axis != ROUGH)
    if is_flat is not None:
        symmetry &= is_flat
    return dict(
        standing=standing,
        straight=straight,
        spin=spin,
        travel_turn=travel,
        straight_micro_yaw=(axis == MICRO) & moving,
        symmetry_required=symmetry,
    )


def dynamic_profile(age, target, goals, kind):
    """Deterministic step, ramp-reversal, and burst-brake command waveforms (15 s episode)."""
    vx = target[:, 0]
    changing = (goals - 0.34).abs() > 1e-6
    h_frac = (age / 0.80).clamp(0, 1)
    h = torch.where(changing, 0.34 + (goals - 0.34) * h_frac, goals)
    rate = torch.where(changing & (age < 0.80), (goals - 0.34) / 0.80, torch.zeros_like(goals))

    # Step response: 0 -> +vx -> 0 (brake) -> -vx -> 0 (brake) -> +0.5*vx
    v_step = torch.zeros_like(vx)
    v_step = torch.where((age >= 1.5) & (age < 4.5), vx, v_step)
    v_step = torch.where((age >= 7.0) & (age < 10.0), -vx, v_step)
    v_step = torch.where(age >= 12.5, 0.5 * vx, v_step)
    step_transient = (
        ((age >= 1.5) & (age < 2.5))
        | ((age >= 4.5) & (age < 5.5))
        | ((age >= 7.0) & (age < 8.0))
        | ((age >= 10.0) & (age < 11.0))
        | ((age >= 12.5) & (age < 13.3))
    )

    # Ramp & zero-crossing reversal: 0 -> +vx -> hold -> -vx -> hold -> 0
    v_ramp = torch.zeros_like(vx)
    v_ramp = torch.where((age >= 1.0) & (age < 3.5), vx * (age - 1.0) / 2.5, v_ramp)
    v_ramp = torch.where((age >= 3.5) & (age < 5.0), vx, v_ramp)
    v_ramp = torch.where((age >= 5.0) & (age < 9.0), vx * (1.0 - 2.0 * (age - 5.0) / 4.0), v_ramp)
    v_ramp = torch.where((age >= 9.0) & (age < 10.5), -vx, v_ramp)
    v_ramp = torch.where((age >= 10.5) & (age < 13.0), -vx * (1.0 - (age - 10.5) / 2.5), v_ramp)
    ramp_transient = (
        ((age >= 1.0) & (age < 3.5)) | ((age >= 5.0) & (age < 9.0)) | ((age >= 10.5) & (age < 13.0))
    )

    # Burst-start & emergency brake: 0.2 s fast burst -> hold -> instant 0 stop (x3)
    v_burst = torch.zeros_like(vx)
    v_burst = torch.where((age >= 1.2) & (age < 1.4), vx * (age - 1.2) / 0.2, v_burst)
    v_burst = torch.where((age >= 1.4) & (age < 3.6), vx, v_burst)
    v_burst = torch.where((age >= 6.0) & (age < 6.2), -vx * (age - 6.0) / 0.2, v_burst)
    v_burst = torch.where((age >= 6.2) & (age < 8.4), -vx, v_burst)
    v_burst = torch.where((age >= 10.8) & (age < 11.0), vx * (age - 10.8) / 0.2, v_burst)
    v_burst = torch.where((age >= 11.0) & (age < 12.8), vx, v_burst)
    burst_transient = (
        ((age >= 1.2) & (age < 2.2))
        | ((age >= 3.6) & (age < 4.6))
        | ((age >= 6.0) & (age < 7.0))
        | ((age >= 8.4) & (age < 9.4))
        | ((age >= 10.8) & (age < 11.8))
        | ((age >= 12.8) & (age < 13.8))
    )

    is_ramp = kind == DYNAMIC_KIND_RAMP
    is_burst = kind == DYNAMIC_KIND_BURST
    v_cmd = torch.where(is_ramp, v_ramp, torch.where(is_burst, v_burst, v_step))
    transient = torch.where(
        is_ramp, ramp_transient, torch.where(is_burst, burst_transient, step_transient)
    )
    cmd = torch.stack((v_cmd, torch.zeros_like(v_cmd), h), -1)
    return cmd, rate, transient


def schedule(age, target, goals, axis, rise, launch, wave, dynamic_kind, stair_done_s):
    cmd, rate = v3.schedule(age, target, goals, axis, rise, launch, wave)
    dyn = axis == DYNAMIC
    if bool(dyn.any()):
        dyn_cmd, dyn_rate, _ = dynamic_profile(age, target, goals, dynamic_kind)
        cmd = torch.where(dyn[:, None], dyn_cmd, cmd)
        rate = torch.where(dyn, dyn_rate, rate)
    stair = axis == STAIR_DOWN
    if bool(stair.any()):
        # Smooth height transition on upper platform, then descend 10 steps, then brake on lower floor.
        h_frac = (age / 0.50).clamp(0, 1)
        h_stair = 0.34 + (goals - 0.34) * h_frac
        r_stair = torch.where(age < 0.50, (goals - 0.34) / 0.50, torch.zeros_like(goals))
        ramp_up = ((age - 0.50) / 0.50).clamp(0, 1)
        v_stair = target[:, 0] * ramp_up
        braking = (stair_done_s >= 0) & (age >= stair_done_s)
        brake_frac = (1.0 - (age - stair_done_s) / 0.30).clamp(0, 1)
        v_stair = torch.where(braking, target[:, 0] * brake_frac, v_stair)
        stair_cmd = torch.stack((v_stair, torch.zeros_like(v_stair), h_stair), -1)
        cmd = torch.where(stair[:, None], stair_cmd, cmd)
        rate = torch.where(stair, r_stair, rate)
    rough = axis == ROUGH
    if bool(rough.any()):
        ramp_up = ((age - 0.50) / 1.00).clamp(0, 1)
        rough_cmd = torch.stack((target[:, 0] * ramp_up, torch.zeros_like(age), goals), -1)
        cmd = torch.where(rough[:, None], rough_cmd, cmd)
        rate = torch.where(rough, torch.zeros_like(rate), rate)
    return cmd, rate


def phase_flags(age, goals, axis, launch, special_settled, stair_done_s):
    quiet, ramp = v3.phase_flags(age, goals, axis, launch, special_settled)
    dyn = axis == DYNAMIC
    stair = axis == STAIR_DOWN
    rough = axis == ROUGH
    quiet = torch.where(dyn, age < 1.0, quiet)
    ramp = torch.where(dyn, age >= 1.0, ramp)
    quiet = torch.where(stair, (age < 0.50) | (stair_done_s >= 0), quiet)
    ramp = torch.where(stair, (age >= 0.50) & (age < 1.00), ramp)
    quiet = torch.where(rough, age < 0.50, quiet)
    ramp = torch.where(rough, (age >= 0.50) & (age < 1.50), ramp)
    return quiet, ramp


def scoring_start(target, goals, axis):
    start = v3.scoring_start(target, goals, axis)
    start = torch.where(axis == DYNAMIC, torch.full_like(goals, 1.0), start)
    start = torch.where(axis == STAIR_DOWN, torch.full_like(goals, 1.0), start)
    start = torch.where(axis == ROUGH, torch.full_like(goals, 2.0), start)
    return start


def episode_step_limit(axis):
    limit = torch.full_like(axis, 3000)
    limit = torch.where((axis >= BRAKE) & (axis <= DROP), SHORT_STEPS, limit)
    limit = torch.where((axis == TURN) | (axis == MICRO), TURN_STEPS, limit)
    limit = torch.where(axis == DYNAMIC, DYNAMIC_STEPS, limit)
    limit = torch.where(axis == STAIR_DOWN, STAIR_DOWN_STEPS_MAX, limit)
    limit = torch.where(axis == ROUGH, ROUGH_STEPS, limit)
    return limit
