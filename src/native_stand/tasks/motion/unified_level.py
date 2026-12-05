"""Versioned Motion050 levels, measured phase semantics, and visible commands."""

from __future__ import annotations

import math

import torch

from . import complete_matrix as matrix
from . import drop_receive
from .downhill import AXIS as DOWNHILL_AXIS
from .downhill import HEIGHT_M, OUTCOME_STAGES, PROGRESSIVE_STAGES, RISERS, SPEED_MPS
from .maneuver_program import extended_phase_flags, extended_scored_start, extended_tensor_program

COURSE = "motion040_relay_brake_drop_level_branch_v3"
PROGRAM = "motion040_relay_brake_drop_level_schedule_v3"
REWARD = "motion_flat_relay_brake_drop_level_v3"
ASSET_KEY = "motion_unified_level"
DOWNHILL_COURSE = "motion040_relay_brake_drop_level_downhill_branch_v4"
DOWNHILL_PROGRAM = "motion040_relay_brake_drop_level_downhill_schedule_v4"
DOWNHILL_REWARD = "motion_flat_relay_brake_drop_level_downhill_v4"
MIXED_COURSE = "motion050_contact_downhill_matrix_branch_v5"
MIXED_PROGRAM = "motion050_contact_downhill_matrix_schedule_v5"
MIXED_REWARD = "motion050_contact_downhill_matrix_reward_v5"
PROGRESSIVE_COURSE = "motion050_progressive_downhill_matrix_branch_v6"
PROGRESSIVE_PROGRAM = "motion050_progressive_downhill_matrix_schedule_v6"
PROGRESSIVE_REWARD = "motion050_progressive_downhill_matrix_reward_v6"
OUTCOME_COURSE = "motion050_runout_downhill_matrix_branch_v7"
OUTCOME_PROGRAM = "motion050_runout_downhill_matrix_schedule_v7"
OUTCOME_REWARD = "motion050_runout_downhill_matrix_reward_v7"
OUTCOME_COURSES = (OUTCOME_COURSE, *matrix.COURSES)
OUTCOME_PROGRAMS = (OUTCOME_PROGRAM, *matrix.PROGRAMS)
DOWNHILL_COURSES = (
    DOWNHILL_COURSE,
    MIXED_COURSE,
    PROGRESSIVE_COURSE,
    OUTCOME_COURSE,
    *matrix.DESCENT_COURSES,
)
DOWNHILL_PROGRAMS = (
    DOWNHILL_PROGRAM,
    MIXED_PROGRAM,
    PROGRESSIVE_PROGRAM,
    OUTCOME_PROGRAM,
    *matrix.DESCENT_PROGRAMS,
)
MIXED_COURSES = (MIXED_COURSE, PROGRESSIVE_COURSE, *OUTCOME_COURSES)
MIXED_PROGRAMS = (MIXED_PROGRAM, PROGRESSIVE_PROGRAM, *OUTCOME_PROGRAMS)
PROGRESSIVE_COURSES = (PROGRESSIVE_COURSE, *OUTCOME_COURSES)
PROGRESSIVE_PROGRAMS = (PROGRESSIVE_PROGRAM, *OUTCOME_PROGRAMS)
COURSE_REWARDS = dict(
    zip(
        (COURSE, *DOWNHILL_COURSES, matrix.MANEUVER_COURSE),
        (
            REWARD,
            DOWNHILL_REWARD,
            MIXED_REWARD,
            PROGRESSIVE_REWARD,
            OUTCOME_REWARD,
            matrix.REWARD,
            matrix.ZERO_REWARD,
            matrix.MANEUVER_REWARD,
        ),
        strict=True,
    )
)
PROGRAM_REWARDS = dict(
    zip(
        (PROGRAM, *DOWNHILL_PROGRAMS, matrix.MANEUVER_PROGRAM), COURSE_REWARDS.values(), strict=True
    )
)
COURSE_REWARDS[drop_receive.COURSE] = matrix.MANEUVER_REWARD
PROGRAMS = tuple(PROGRAM_REWARDS)

AXES = (
    "relay_brake025",
    "relay_brake_rise_launch",
    "drop_catch",
    "level_turn",
    "straight_micro_yaw",
)
BRAKE, LAUNCH, DROP, TURN, MICRO = range(1, 6)
DOWNHILL = 6
DYNAMIC, ROUGH, MULTI_HEIGHT = range(7, 10)
SLOPE, CURB, HIGH_SPIN, DISTURBANCE = range(10, 14)
ROUGH_FAMILIES = {
    "waves": "steep_waves_H1",
    "cobbles": "cobblestones_H1",
    "rubble": "broken_rubble_H1",
    "pitted": "pitted_road_H1",
}
SHORT_STEPS = 300
DYNAMIC_STEPS = 1500
SHORT_FOCUS_STEPS = 1500
DYNAMIC_STEP_EDGES = (1.5, 4.5, 7.0, 10.0)
DYNAMIC_BURST_EDGES = (1.5, 3.0, 7.0, 8.5)
DYNAMIC_BURST_RAMP_S = 0.30
DYNAMIC_RESPONSE_GRACE_S = 0.75
DYNAMIC_RESPONSE_DWELL_STEPS = 5
DYNAMIC_STOP_SPEED_MPS = 0.10
DYNAMIC_TRANSITION_PITCH = math.radians(10)
TURN_ENTER_S, TURN_STEADY_S, TURN_EXIT_S, TURN_RECOVERED_S = 4.5, 7.5, 23.0, 26.0
TURN_TRANSITION_PEAK = math.radians(8)
ROUGH_RMS_DEG = 5
ROUGH_PEAK_DEG = 10
BRAKE_TAIL_GOOD_FRACTION = 0.90
BRAKE_TAIL_MAE_MPS = 0.05
BRAKE_LAST_100MS_MAE_MPS = 0.08
BUFFER_MS = 350
ANGLE_PEAK = math.radians(5)
ANGLE_RMS = math.radians(3)
MIRROR_RMS = 0.06
DEADBAND = 0.03
ZERO_SPEED_MPS = 0.30
AUDITED_OUTCOME_VERSION = "motion050_segmented_outcomes_v5"
AUDITED_OUTCOME_VERSIONS = (AUDITED_OUTCOME_VERSION, drop_receive.SCORING)
SLOPE_PARK_START_STEP, SLOPE_PARK_END_STEP = 1300, SHORT_FOCUS_STEPS
ROUGH_BODY_CONTACT_N = 2.0
RECEIVE_HEIGHTS = (0.20, 0.22, 0.24, 0.25, 0.26, 0.28)
DROP_LENGTHS = (0.24, 0.275, 0.30, 0.325, 0.35)
# roll, pitch, forward wheel offset, angular speed, vertical speed, speed interval
RECEIVE_LEVELS = (
    (0.07, 0.12, 0.05, 0.8, 0.12, -0.20, 0.55),
    (0.12, 0.19, 0.08, 1.5, 0.20, -0.25, 0.75),
    (0.175, 0.26, 0.10, 2.2, 0.28, -0.25, 0.90),
)
# total energy fall height, roll, pitch, angular velocity max
DROP_LEVELS = (
    (0.05, 0.15, math.radians(3), math.radians(3), 0.25),
    (0.15, 0.25, math.radians(6), math.radians(6), 0.50),
    (0.25, 0.35, math.radians(8), math.radians(10), 0.80),
)
FRACTIONS = dict(clean=0.08, combined=0.07, anchors=0.20, focus=0.65)
WEIGHTS = dict(zip(AXES, (0.26, 0.18, 0.26, 0.16, 0.14), strict=True))
TARGETS = dict(
    zip(
        AXES,
        (
            [[0, 0, 0.25]] * 3,
            [[1.4, 0, 0.40], [1.7, 0, 0.40], [2.0, 0, 0.40]],
            [[2.0, 0, 0.34]] * 3,  # the named speed/height strata expand this endpoint
            [[1.5, 0.40, 0.34], [2.2, 0.60, 0.34], [3.0, 0.80, 0.34], [3.0, 1.0, 0.34]],
            [[1.0, 0.0, 0.34], [2.0, 0.0, 0.34], [3.0, 0.0, 0.34]],
        ),
        strict=True,
    )
)
ANCHORS = dict(
    forward=[3.6, 0, 0.34],
    backward=[-3.6, 0, 0.34],
    yaw_positive=[0, 2, 0.34],
    yaw_negative=[0, -2, 0.34],
    approach040=[2, 0, 0.40],
    low_stand025=[0, 0, 0.25],
)
DOWNHILL_TARGETS = {**TARGETS, DOWNHILL_AXIS: [[1.0, 0.0, 0.34]] * len(RISERS)}
MIXED_TARGETS = {
    **DOWNHILL_TARGETS,
    "dynamic_speed": [[v, 0.0, 0.34] for v in (1.5, 2.2, 3.0, 3.6)],
    "rough_h1": [[v, 0.0, 0.34] for v in (0.8, 1.4, 2.0, 2.6)],
    "multi_height": [[0.8, 0.35, 0.25], [1.2, 0.50, 0.25], [1.8, 0.65, 0.25]],
}
# Fractions are conditional on the .65 focus pool: .2015 relay, .117 downhill.
MIXED_WEIGHTS = dict(
    zip(MIXED_TARGETS, (0.16, 0.15, 0.12, 0.08, 0.06, 0.18, 0.10, 0.08, 0.07), strict=True)
)
PROGRESSIVE_TARGETS = {
    **MIXED_TARGETS,
    DOWNHILL_AXIS: [[speed, 0.0, HEIGHT_M] for _, speed in PROGRESSIVE_STAGES],
}
OUTCOME_TARGETS = {
    **MIXED_TARGETS,
    DOWNHILL_AXIS: [[speed, 0.0, HEIGHT_M] for _, speed in OUTCOME_STAGES],
}
MODERATE_DR = (0.25, 0.50)
MANEUVER_ANCHORS = {**ANCHORS, "high_stand040": [0, 0, 0.40]}
MANEUVER_TARGETS = matrix.maneuver_targets(MIXED_TARGETS)


def descent_stage(course, level):
    if course in OUTCOME_COURSES:
        return OUTCOME_STAGES[level]
    if course == PROGRESSIVE_COURSE:
        return PROGRESSIVE_STAGES[level]
    return RISERS[level], SPEED_MPS


def short_focus(axis):
    return (
        (axis == MICRO)
        | (axis == MULTI_HEIGHT)
        | (axis == ROUGH)
        | (axis == SLOPE)
        | (axis == HIGH_SPIN)
        | (axis == DISTURBANCE)
    )


def outcome_scoring_configuration(*, zero_speed=False, maneuver=False, audited=False, m09=False):
    config = {
        "version": "motion050_segmented_outcomes_v2",
        "short_focus_steps": SHORT_FOCUS_STEPS,
        "dynamic_transition_grace_s": DYNAMIC_RESPONSE_GRACE_S,
        "dynamic_minimum_stable_response_steps": DYNAMIC_RESPONSE_DWELL_STEPS,
        "dynamic_stop_speed_mps": DYNAMIC_STOP_SPEED_MPS,
        "dynamic_speed_tolerance": {"relative": 0.15, "floor_mps": 0.20},
        "dynamic_transition_roll_pitch_peak_deg": [5, 10],
        "dynamic_steady_rms_peak_deg": [3, 5],
        "dynamic_steady_mirror_rms_rad": MIRROR_RMS,
        "turn_transition_peak_deg": 8,
        "turn_phase_edges_s": [TURN_ENTER_S, TURN_STEADY_S, TURN_EXIT_S, TURN_RECOVERED_S],
        "rough_directions": [-1, 1],
        "rough_roll_pitch_rms_deg": ROUGH_RMS_DEG,
        "rough_roll_pitch_peak_deg": ROUGH_PEAK_DEG,
        "rough_flat_support_and_height_scoring": False,
        "brake_tail_s": 0.50,
        "brake_tail_ready_fraction": BRAKE_TAIL_GOOD_FRACTION,
        "brake_tail_vx_mae_mps": BRAKE_TAIL_MAE_MPS,
        "brake_final_100ms_vx_mae_mps": BRAKE_LAST_100MS_MAE_MPS,
    }
    if zero_speed:
        config.update(
            version="motion050_segmented_outcomes_v3",
            standing_vx_mae_mps=ZERO_SPEED_MPS,
            standing_scored_planar_speed_peak_mps=ZERO_SPEED_MPS,
            dynamic_stop_speed_mps=ZERO_SPEED_MPS,
            dynamic_brake_scored_vx_peak_mps=ZERO_SPEED_MPS,
            brake_tail_vx_mae_mps=ZERO_SPEED_MPS,
            brake_final_100ms_vx_mae_mps=ZERO_SPEED_MPS,
            brake_tail_vx_peak_mps=ZERO_SPEED_MPS,
            drop_zero_vx_mps=ZERO_SPEED_MPS,
        )
    if maneuver:
        config.update(
            version="motion050_segmented_outcomes_v4",
            standing_DR050_retention_only={
                "planar_speed_mps_strictly_above": matrix.DR_STAND_PEAK_MPS,
                "consecutive_steps_to_fail": matrix.DR_STAND_PEAK_STEPS,
                "policy_dt_s": 0.01,
                "reported_exceedance_mps": [ZERO_SPEED_MPS, matrix.DR_STAND_PEAK_MPS],
            },
        )
    if audited:
        if not (maneuver and zero_speed):
            raise ValueError("Audited outcomes require the core maneuver course")
        config.update(
            version=AUDITED_OUTCOME_VERSION,
            turn_symmetry_clock="height_delayed_yaw_entry_and_original_exit",
            slope_parking=dict(
                policy_steps=[SLOPE_PARK_START_STEP, SLOPE_PARK_END_STEP],
                required_samples=SLOPE_PARK_END_STEP - SLOPE_PARK_START_STEP,
                planar_speed_peak_mps=ZERO_SPEED_MPS,
            ),
            rough_nonwheel_contact=dict(
                scope="own_H1_lane_only_excludes_main_and_guide_wheels",
                force_n_strictly_above=ROUGH_BODY_CONTACT_N,
                sample_dt_s=0.001,
            ),
        )
    if m09:
        if not audited:
            raise ValueError("Motion M09 requires audited core maneuver outcomes")
        config.update(version=drop_receive.SCORING, drop_receive=drop_receive.configuration())
    return config


def validate_course(config):
    downhill = config["version"] in DOWNHILL_COURSES
    targets = DOWNHILL_TARGETS if downhill else TARGETS
    weights = {**WEIGHTS, "drop_catch": 0.12, DOWNHILL_AXIS: 0.14} if downhill else WEIGHTS
    program = DOWNHILL_PROGRAM if downhill else PROGRAM
    maneuver = config["version"] in matrix.MANEUVER_COURSES
    if maneuver:
        targets, weights, program = (
            MANEUVER_TARGETS,
            matrix.MANEUVER_WEIGHTS,
            matrix.MANEUVER_PROGRAM,
        )
        if config["version"] == drop_receive.COURSE:
            targets = {**targets, "drop_catch": drop_receive.TARGETS}
    elif config["version"] == MIXED_COURSE:
        targets, weights, program = MIXED_TARGETS, MIXED_WEIGHTS, MIXED_PROGRAM
    elif config["version"] in PROGRESSIVE_COURSES:
        v7 = config["version"] in OUTCOME_COURSES
        targets = OUTCOME_TARGETS if v7 else PROGRESSIVE_TARGETS
        weights, program = MIXED_WEIGHTS, OUTCOME_PROGRAM if v7 else PROGRESSIVE_PROGRAM
        if config["version"] in matrix.COURSES:
            include_curb = matrix.CURB in config.get("targets", {})
            targets = matrix.targets(targets, include_curb=include_curb)
            weights = matrix.WEIGHTS if include_curb else matrix.WEIGHTS_NO_CURB
            program = (
                matrix.ZERO_PROGRAM if config["version"] == matrix.ZERO_COURSE else matrix.PROGRAM
            )
    if config["version"] in PROGRESSIVE_COURSES and (
        tuple(config["DR_amplitudes"]) != MODERATE_DR or config["initial_DR_level"] != 1
    ):
        raise ValueError("Progressive Motion requires the shared DR axis capped at 0.50")
    if (
        config["command_program_version"] != program
        or config["targets"] != targets
        or config["fractions"] != FRACTIONS
        or config["focus_weights"] != weights
        or config["anchors"] != (MANEUVER_ANCHORS if maneuver else ANCHORS)
        or config["minimum_signed_yaw_gain"] != 0.75
        or config["terrain_by_axis"] != ({DOWNHILL_AXIS: DOWNHILL_AXIS} if downhill else {})
    ):
        raise ValueError("Unified Motion course, sampling or terrain declaration differs")


def axis_id(name):
    extra = {
        DOWNHILL_AXIS: DOWNHILL,
        "dynamic_speed": DYNAMIC,
        "rough_h1": ROUGH,
        "multi_height": MULTI_HEIGHT,
        matrix.SLOPE: SLOPE,
        matrix.CURB: CURB,
        matrix.DISTURBANCE: DISTURBANCE,
        **dict.fromkeys(matrix.SPIN, HIGH_SPIN),
    }
    if name in extra:
        return extra[name]
    return AXES.index(name) + 1 if name in AXES else 0


def variants(axis, target, *, outcome=False, complete=False, maneuver=False):
    """Fixed cohort keys for both DR profiles; coverage never inferred from commands alone."""
    vx, yaw, height = target
    if complete:
        expanded = (matrix.maneuver_variants if maneuver else matrix.variants)(axis, target)
        if expanded is not None:
            return expanded
    if axis == "level_turn":
        return [(f"{i}_{j}", (i * vx, j * yaw, height), 0.25) for i in (-1, 1) for j in (-1, 1)]
    if axis == "straight_micro_yaw":
        heights = (
            ((0.34, 0.46), (0.25, 0.27), (0.40, 0.27))
            if outcome
            else ((0.34, 0.76), (0.25, 0.12), (0.40, 0.12))
        )
        return [
            (f"{i}_{h}", (i * vx, 0.25, h), weight * 0.5) for i in (-1, 1) for h, weight in heights
        ]
    if axis == "drop_catch":
        return [
            (f"{speed}_{h}", (speed, 0, h), weight * sample)
            for h, weight in ((0.34, 0.8), (0.40, 0.2))
            for speed, sample in ((0.0, 0.17), (1.0, 0.23), (2.0, 0.36), (2.5, 0.24))
        ]
    if axis == "rough_h1":
        if outcome:
            return [
                (f"{family}_{sign}", (sign * vx, 0, height), 0.125)
                for family in ROUGH_FAMILIES
                for sign in (-1, 1)
            ]
        return [(tag, (vx, 0, height), 0.25) for tag in ROUGH_FAMILIES]
    if axis == DOWNHILL_AXIS and outcome:
        return descent_variants(target, transition=False)
    if axis == "dynamic_speed":
        return [(tag, (vx, 0, height), 1 / 3) for tag in ("step", "ramp", "burst")]
    if axis == "multi_height":
        return [
            ("stand020", (0, 0, 0.20), 0.16),
            ("straight020", (min(vx, 1.0), 0, 0.20), 0.16),
            ("straight025", (vx, 0, 0.25), 0.18),
            ("straight030", (vx, 0, 0.30), 0.18),
            ("turn025", (min(vx, 1.4), yaw, 0.25), 0.16),
            ("turn040", (min(vx, 1.8), -yaw, 0.40), 0.16),
        ]
    return [("base", target, 1.0)]


def descent_variants(target, *, transition):
    vx, yaw, height = target
    poses = (0.70, 0.15, 0.15) if transition else (1.0,)
    return [
        (f"{sign}_{tread}", (sign * vx, yaw, height), 0.5 * weight)
        for sign in (-1, 1)
        for tread, weight in enumerate(poses)
    ]


def maneuver_height_delay(goals):
    duration = (goals - 0.34).abs() / 0.02
    return torch.where(duration > 1e-5, (200 + duration * 100).round().long(), 0)


def turn_entry_delay_steps(goals):
    delay = maneuver_height_delay(goals)
    # The reference .34 m row already spends its first .5 s waiting.
    return torch.where(delay > 0, delay - 50, 0)


def dynamic_speed(age, target, kind):
    """0–forward–brake–reverse, with visible step, ramp and burst variants."""
    vx = target[:, 0]
    zero = torch.zeros_like(age)
    up, down, reverse, stop = DYNAMIC_STEP_EDGES
    step = torch.where((age >= up) & (age < down), vx, zero)
    step = torch.where((age >= reverse) & (age < stop), -vx, step)
    ramp = ((age - 1.0) / 2.5).clamp(0, 1) - 2 * ((age - 5.0) / 4.0).clamp(0, 1)
    ramp += ((age - 10.5) / 2.5).clamp(0, 1)
    up, down, reverse, stop = DYNAMIC_BURST_EDGES
    width = DYNAMIC_BURST_RAMP_S
    burst = ((age - up) / width).clamp(0, 1) - ((age - down) / width).clamp(0, 1)
    burst -= ((age - reverse) / width).clamp(0, 1) - ((age - stop) / width).clamp(0, 1)
    return torch.where(kind == 1, vx * ramp, torch.where(kind == 2, vx * burst, step))


def roll_target(command):
    return torch.zeros_like(command[:, 1])


def modes(command, axis, *, asymmetric, is_flat, progressive=False, turning_height=None):
    moving = command[:, 0].abs() > 0.05
    turning = command[:, 1].abs() > 0.05
    small_yaw = (axis != TURN) & (command[:, 1].abs() <= 0.25)
    if progressive:
        small_yaw &= axis != MULTI_HEIGHT
    micro = (axis == MICRO) | (small_yaw & moving)
    travel = moving & turning & ~micro
    if progressive and turning_height is not None:
        # A named height-turn row stays asymmetric through its yaw ramp,
        # even before the instantaneous yaw command crosses 0.05 rad/s.
        travel |= moving & (command[:, 1].abs() > 1e-6) & (axis == MULTI_HEIGHT) & turning_height
    spin = ~moving & turning & (axis != MICRO)
    straight = moving & ~travel
    standing = ~moving & ~spin
    symmetry = (
        (straight | standing) & ~asymmetric & (axis != DOWNHILL) & (axis != SLOPE) & (axis != CURB)
    )
    symmetry &= axis != HIGH_SPIN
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


def cushion_window(touch_ms, now_ms):
    air = touch_ms < 0
    return air, ~air & (now_ms - touch_ms < BUFFER_MS)


def drop_release(h, gap, injected):
    """Split the same mechanical energy between low-clearance release and vertical speed."""
    clearance = torch.where(injected, gap.minimum(h), h)
    vertical = -(2 * 9.81 * (h - clearance).clamp_min(0)).sqrt()
    return clearance, vertical


def schedule(age, target, goals, axis, rise, launch, wave, *, outcome=False):
    # For the ordinary 0.34/0.40/0.25 m anchors and real curves, use the
    # existing verified height-first ramp. Micro-yaw starts with translation.
    micro = axis == MICRO
    ordinary_xy = torch.stack((target[:, 0], torch.where(micro, 0, target[:, 1])), -1)
    cmd, rate = extended_tensor_program(age, ordinary_xy, goals)
    if outcome:
        # Retain the original straight approach and yaw entry ramp, then
        # issue a real, visible exit. Never charge exit samples as steady turn.
        turn_exit = ((age - TURN_EXIT_S) / 2.0).clamp(0, 1)
        cmd[:, 1] *= torch.where(axis == TURN, 1 - turn_exit, 1.0)
    micro_yaw = wave[:, 0] * torch.where(
        wave[:, 3] > 0,
        torch.sin(age * wave[:, 1] + wave[:, 2]),
        torch.ones_like(age),
    )
    cmd[:, 1] = torch.where(micro, micro_yaw * (cmd[:, 0].abs() > 0.05), cmd[:, 1])
    halt = (axis == BRAKE) | (axis == LAUNCH)
    climbing = (axis == LAUNCH) & (rise >= 0)
    h = 0.25 + 0.15 * ((age - rise) / 0.40).clamp(0, 1)
    h = torch.where(climbing & (age - rise >= 0.40 - 1e-5), 0.40, h)
    cmd[:, 2] = torch.where(halt, torch.where(climbing, h, 0.25), cmd[:, 2])
    v = torch.where(launch >= 0, ((age - launch) / 0.28).clamp(0, 1), 0)
    cmd[:, 0] = torch.where(halt, torch.where(axis == LAUNCH, v * target[:, 0], 0), cmd[:, 0])
    continuous = (axis == DROP) | (axis == DOWNHILL)
    cmd[:, 1] = torch.where(halt | continuous, 0, cmd[:, 1])
    cmd[:, 0] = torch.where(continuous, target[:, 0], cmd[:, 0])
    cmd[:, 2] = torch.where(continuous, goals, cmd[:, 2])
    changing = climbing & (age - rise < 0.40 - 1e-5)
    rate = torch.where(halt | continuous, torch.where(changing, 0.375, 0), rate)
    return cmd, rate


def phase_flags(age, goals, axis, launch, special_settled):
    quiet, ramp = extended_phase_flags(age, goals)
    halt = (axis == BRAKE) | (axis == LAUNCH)
    return (
        torch.where(halt | (axis == DROP) | (axis == DOWNHILL), special_settled, quiet),
        torch.where(
            halt | (axis == DROP) | (axis == DOWNHILL),
            (launch >= 0) & (age - launch < 0.28),
            ramp,
        ),
    )


def scoring_start(target, goals, axis):
    micro = axis == MICRO
    xy = torch.stack((target[:, 0], torch.where(micro, 0, target[:, 1])), -1)
    start = torch.where(
        (axis == DOWNHILL) | ((axis >= BRAKE) & (axis <= DROP)),
        torch.full_like(goals, 2.25),
        extended_scored_start(xy, goals),
    )
    return torch.where(axis == DYNAMIC, 1.0, start)


def scoring_end(axis, *, outcome=False):
    end = torch.where(axis == DYNAMIC, 13.0, 31.0)
    return torch.where(axis == TURN, TURN_EXIT_S, end) if outcome else end
