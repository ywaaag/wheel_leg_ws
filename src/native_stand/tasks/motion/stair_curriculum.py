"""Single-step curriculum and physical completion gates; no simulator or lifecycle."""

from __future__ import annotations

import numpy as np

VERSION = "motion040_stair020_curriculum_v1"
SPEED2_VERSION = "motion040_stair020_curriculum_v2"


def configuration(version=VERSION):
    if version not in (VERSION, SPEED2_VERSION):
        raise ValueError("Unknown frozen stair curriculum")
    result = dict(
        version=version,
        height_command_m=0.4,
        leg_halfwidth_rad=0.5,
        wheel_halfwidth_rad_s=80.0,
        actor_interface="multiskill_mcu_v2",
        actor_dim=31,
        single_actor=True,
        perception="proprioception_only; no terrain/stage truth in Actor",
        stages=[
            dict(name="height040_flat", stair_fraction=0.0, approach_speeds_mps=[0.0, 0.3]),
            dict(name="single020_slow", stair_fraction=0.5, approach_speeds_mps=[0.3]),
            dict(name="single020_speed", stair_fraction=0.7, approach_speeds_mps=[0.3, 0.5, 0.8]),
            dict(
                name="single020_randomized", stair_fraction=0.7, approach_speeds_mps=[0.3, 0.5, 0.8]
            ),
        ],
        validation=dict(
            minimum_ended=16,
            minimum_complete_fraction=0.9,
            task_pass_fraction=0.7,
            confirmations=2,
            evidence="normal PPO ended episodes; UNKNOWN does not promote",
        ),
        geometry=dict(rise_m=0.2, tread_length_m=5.0, tread_width_m=5.0),
        success=dict(
            wheel_rear_clearance_m=0.03,
            whole_robot_rear_clearance_m=0.02,
            wheel_bottom_tolerance_m=0.015,
            upper_support_force_N=2.0,
            final_height_error_m=0.035,
            final_roll_peak_rad=float(np.deg2rad(5)),
            final_pitch_peak_rad=float(np.deg2rad(5)),
            final_roll_rms_rad=float(np.deg2rad(3)),
            final_pitch_rms_rad=float(np.deg2rad(3)),
            stable_hold_s=1.0,
            forbidden_contact_force_N=10.0,
            chassis_contact_force_N=150.0,
            robot_self_penetration_m=0.002,
            terrain_penetration_m=0.005,
        ),
        training_readiness="DESIGN_ONLY_PENDING_PHYSICAL_BASELINE_AND_ISAAC_PPO_WIRING",
    )
    if version == SPEED2_VERSION:
        result.update(
            target_impact_speed_mps=2.0,
            precontact_window_s=0.1,
            precontact_speed_tolerance_mps=0.3,
            precontact_height_tolerance_m=0.035,
            motion_rehearsal_fraction=0.3,
            stages=[
                dict(
                    name="height040_flat_speed2", stair_fraction=0.0, approach_speeds_mps=[0.0, 2.0]
                ),
                dict(name="single020_speed2", stair_fraction=0.7, approach_speeds_mps=[2.0]),
                dict(
                    name="single020_speed2_randomized",
                    stair_fraction=0.7,
                    approach_speeds_mps=[2.0],
                ),
            ],
        )
    return result


def validate(config):
    if config != configuration(config.get("version")):
        raise ValueError("Explicit frozen 040/050 single-20cm curriculum required")
    return config


def score(trace, case, termination, config):
    """Whole-body passage + each wheel on the upper tread + bounded stable hold."""
    validate(config)
    gates = config["success"]
    required = (
        "time",
        "command",
        "roll",
        "pitch",
        "root_z",
        "vx",
        "yaw",
        "wheel_rear_forward_m",
        "wheel_bottom_z_m",
        "whole_robot_rear_forward_m",
        "upper_support_N",
        "forbidden_contact_N",
        "self_penetration_m",
        "terrain_penetration_m",
        "riser_contact_N",
        "chassis_contact_N",
    )
    if config["version"] == SPEED2_VERSION:
        required += ("root_velocity_world_mps",)
    if any(name not in trace for name in required) or len(trace["time"]) < 2:
        return dict(status="UNKNOWN", passed=False, teacher_eligible=False, reason="missing_trace")
    t = np.asarray(trace["time"])
    if any(len(trace[name]) != len(t) or not np.isfinite(trace[name]).all() for name in required):
        raise ValueError("Stair trace columns must be aligned and finite")
    if not np.allclose(np.diff(t), 0.001, atol=2e-5, rtol=0):
        raise ValueError("Stair completion requires the actual 1ms physical clock")
    command = trace["command"]
    clear = (
        (trace["wheel_rear_forward_m"] >= gates["wheel_rear_clearance_m"]).all(-1)
        & (trace["wheel_bottom_z_m"] >= 0.2 - gates["wheel_bottom_tolerance_m"]).all(-1)
        & (trace["whole_robot_rear_forward_m"] >= gates["whole_robot_rear_clearance_m"])
    )
    upper = (trace["upper_support_N"] > gates["upper_support_force_N"]).all(-1)
    pose = (
        (abs(trace["root_z"] - 0.2 - command[:, 2]) <= gates["final_height_error_m"])
        & (abs(trace["roll"]) <= gates["final_roll_peak_rad"])
        & (abs(trace["pitch"]) <= gates["final_pitch_peak_rad"])
    )
    speed = abs(trace["vx"] - command[:, 0]) <= np.maximum(0.2, 0.15 * abs(command[:, 0]))
    safety = dict(
        self_collision=bool(
            np.max(trace["self_penetration_m"]) <= gates["robot_self_penetration_m"]
        ),
        terrain_penetration=bool(
            np.max(trace["terrain_penetration_m"]) <= gates["terrain_penetration_m"]
        ),
        forbidden_contact=bool(
            np.max(trace["forbidden_contact_N"]) <= gates["forbidden_contact_force_N"]
        ),
        chassis_contact=bool(
            np.max(trace["chassis_contact_N"]) <= gates["chassis_contact_force_N"]
        ),
    )
    good = clear & upper & pose & speed & (abs(trace["yaw"]) <= 0.3)
    run = best = 0
    for passed in good:
        run = run + 1 if passed else 0
        best = max(best, run)
    hold_ticks = round(gates["stable_hold_s"] / 0.001)
    hold_pass = bool(
        len(t) >= hold_ticks
        and good[-hold_ticks:].all()
        and np.sqrt(np.mean(trace["roll"][-hold_ticks:] ** 2)) <= gates["final_roll_rms_rad"]
        and np.sqrt(np.mean(trace["pitch"][-hold_ticks:] ** 2)) <= gates["final_pitch_rms_rad"]
    )
    complete = bool(termination is None and t[-1] >= case["duration_s"] - 0.002)
    contact = trace["riser_contact_N"] > 2
    approach = {}
    if config["version"] == SPEED2_VERSION:
        # World +Y is the ascent direction. Body vx after pitch/impact cannot
        # establish the horizontal speed before collision; exclude the impact tick.
        first = int(np.flatnonzero(contact)[0]) if contact.any() else 0
        window = round(config["precontact_window_s"] / 0.001)
        start = max(0, first - window)
        velocity = trace["root_velocity_world_mps"][start:first, 1]
        height = trace["root_z"][start:first]
        target = config["target_impact_speed_mps"]
        qualified = bool(
            len(velocity) == window
            and (abs(velocity - target) <= config["precontact_speed_tolerance_mps"]).all()
            and (
                abs(height - config["height_command_m"]) <= config["precontact_height_tolerance_m"]
            ).all()
        )
        approach = dict(
            qualified=qualified,
            target_speed_mps=target,
            world_forward_axis="+Y",
            precontact_window_s=config["precontact_window_s"],
            actual_window_s=len(velocity) * 0.001,
            actual_mean_speed_mps=float(velocity.mean()) if len(velocity) else None,
            actual_last_speed_mps=float(velocity[-1]) if len(velocity) else None,
            actual_speed_range_mps=[float(velocity.min()), float(velocity.max())]
            if len(velocity)
            else None,
            actual_mean_height_m=float(height.mean()) if len(height) else None,
            command_at_contact_mps=float(command[first, 0]) if contact.any() else None,
        )
    started_below = bool(
        (trace["wheel_rear_forward_m"][0] < 0).all() and (trace["wheel_bottom_z_m"][0] < 0.05).all()
    )
    passed = (
        complete
        and started_below
        and bool(contact.any())
        and hold_pass
        and all(safety.values())
        and approach.get("qualified", True)
    )
    return dict(
        version=config["version"],
        status="PASSED" if passed else "FAILED",
        passed=passed,
        teacher_eligible=False,
        complete=complete,
        termination=termination,
        riser_contact_seen=bool(contact.any()),
        started_on_lower_approach=started_below,
        first_riser_contact_s=float(t[np.flatnonzero(contact)[0]]) if contact.any() else None,
        both_wheels_clear_seen=bool(clear.any()),
        upper_support_seen=bool(upper.any()),
        longest_stable_hold_s=best * 0.001,
        safety=safety,
        approach=approach,
        max_wheel_bottom_z_m=np.max(trace["wheel_bottom_z_m"], axis=0).tolist(),
        max_whole_robot_rear_forward_m=float(np.max(trace["whole_robot_rear_forward_m"])),
        full_single_step=passed,
        independent_certificate=False,
        evidence="bounded development baseline; not three-step or real-robot acceptance",
        teacher_blocker="full mechanical/self-collision coverage and independent qualification required",
    )
