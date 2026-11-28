"""Horizontal Motion050 v3/v4 reward. Apply physical high-frequency terms only once."""

import torch

from . import unified_level as u
from . import unified_v4 as v4
from .maneuver_reward import height_density
from .scale_corrections import huber, replace_density, tracking_terms


def configuration():
    return {
        "version": u.REWARD,
        "policy_dt_s": 0.01,
        "roll_reference_rad": 0.0,
        "pitch_reference_rad": 0.0,
        "fullchain_roll_scale_rad": 0.05,
        "stand_drift_deadband_mps": u.DEADBAND,
        "zero_position_hold": False,
        "drop_absorption_ms": u.BUFFER_MS,
    }


def configuration_v4():
    return {
        "version": v4.REWARD,
        "policy_dt_s": 0.01,
        "roll_reference_rad": 0.0,
        "pitch_reference_rad": 0.0,
        "fullchain_roll_scale_rad": 0.05,
        "stand_drift_deadband_mps": v4.DEADBAND,
        "zero_position_hold": False,
        "drop_absorption_ms": v4.BUFFER_MS,
        "stair_down_steps": v4.STAIR_DOWN_COUNT,
        "stair_down_cushion_ms": v4.STAIR_DOWN_BUFFER_MS,
        "dynamic_full_zero_braking": True,
    }


def linear_density(velocity, command, config, *, full_zero_tracking):
    error = velocity - command
    zero = command == 0
    excess = torch.relu(error.abs() - u.DEADBAND)
    full = torch.as_tensor(full_zero_tracking, dtype=torch.bool, device=zero.device)
    shaped = torch.where(zero & ~full, excess, error)
    track, tail = tracking_terms(shaped, config=config)
    return track, tail - torch.where(zero, 1.5 * huber(excess / 0.10), 0)


def drop_masks(axis, touch_ms, now_ms):
    airborne, absorbing = u.cushion_window(touch_ms, now_ms)
    drop = axis == u.DROP
    return drop & airborne, drop & absorbing


def stair_down_masks(axis, was_air, touch_ms, now_ms):
    stair = axis == v4.STAIR_DOWN
    air = stair & was_air
    buffer = stair & ~was_air & (touch_ms >= 0) & (now_ms - touch_ms < v4.STAIR_DOWN_BUFFER_MS)
    return air, buffer


def vertical_columns(*, height_error, vz, height_rate, deficit, air, buffer):
    expose = ~(air | buffer)
    return {
        "height": torch.where(expose, height_density(height_error), 0.0),
        "height_continuous_tail": torch.where(expose, -0.75 * huber(height_error / 0.04), 0.0),
        "transfer_vertical_velocity": torch.where(expose, -0.5 * (vz - height_rate).square(), 0.0),
        "support_force_deficit": torch.where(air, 0.0, -deficit * torch.where(buffer, 2.5, 1.0)),
    }


def apply(env, scale_config):
    runtime = env.motion_unified
    is_v4 = getattr(runtime, "is_v4", False)
    result = env.student_reward_result
    c, s, p, t = (
        env.motion_action_command,
        env.recovery_snapshot,
        env.standing_snapshot,
        runtime.progress,
    )
    axis = runtime.axis
    mode = runtime.modes(c)
    valid_floor = getattr(env, "motion_terrain_height_valid", None)
    if valid_floor is not None:
        result["eligible"] &= valid_floor
        before = result["dt"].sum(-1)
        for name in ("raw", "density", "dt"):
            result[name] *= valid_floor[:, None]
        result["total"] += result["dt"].sum(-1) - before
    now = env.motion_timing.tick
    air, buffer = drop_masks(axis, t.touch_ms, now)
    stair_air = torch.zeros_like(air)
    stair_buf = torch.zeros_like(buffer)
    if is_v4:
        stair_air, stair_buf = stair_down_masks(axis, t.stair_was_air, t.stair_touch_ms, now)
        air = air | stair_air
        buffer = buffer | stair_buf
    data = env.robot.data
    velocity = data.root_lin_vel_w.torch
    vz = velocity[:, 2]
    if getattr(env, "motion_surface", None) is not None:
        from native_stand.simulation.ground_surface import velocity_from_env

        vz = velocity_from_env(env)
    special = (axis >= u.BRAKE) & (axis <= u.DROP)
    vx = torch.where(special, velocity[:, 1], s[:, 7])
    forces = runtime.loads()
    deficit = torch.relu(1 - forces / 2).clamp(0, 1).square().mean(-1)
    columns = vertical_columns(
        height_error=s[:, 6] - c[:, 2],
        vz=vz,
        height_rate=env.maneuver_height_rate,
        deficit=deficit,
        air=air,
        buffer=buffer,
    )
    for key, value in columns.items():
        if key in result["fields"]:
            replace_density(result, key, value)
    angles = p[:, :2]
    rough_soft = (axis == v4.ROUGH) | (axis == v4.STAIR_DOWN) if is_v4 else torch.zeros_like(air)
    attitude_scale = torch.where(rough_soft, 0.70, 1.0)
    replace_density(result, "upright", 2.0 / (1 + (angles / 0.12).square().sum(-1)))
    replace_density(result, "pitch_excess", -0.6 * attitude_scale * huber(angles[:, 0] / 0.08))
    replace_density(
        result,
        "roll_excess",
        -0.5 * attitude_scale * huber(torch.relu(angles[:, 1].abs() - 0.05) / 0.05),
    )
    replace_density(result, "fullchain_roll", -0.6 * attitude_scale * huber(angles[:, 1] / 0.05))
    for name in ("mirror", "wheel_alignment", "leg_balance", "leg_swing_symmetry"):
        if name in result["fields"]:
            old = result["density"][:, result["fields"].index(name)].clone()
            replace_density(result, name, old * mode["symmetry_required"])
    braking = (axis == u.BRAKE) | (axis == u.LAUNCH)
    full_zero = braking | (axis == v4.DYNAMIC) if is_v4 else braking
    track, tail = linear_density(vx, c[:, 0], scale_config, full_zero_tracking=full_zero)
    brake_cost = 1.4 * huber(torch.relu(t.travel - 0.08) / 0.08)
    tail -= torch.where(
        (axis == u.BRAKE) | ((axis == u.LAUNCH) & (t.launch_tick < 0)), brake_cost, 0
    )
    replace_density(result, "linear_tracking", track)
    replace_density(result, "linear_error", tail)
    yaw_track, yaw_tail = tracking_terms(s[:, 9] - c[:, 1], yaw=True, config=scale_config)
    replace_density(result, "yaw_tracking", yaw_track)
    replace_density(result, "yaw_error", yaw_tail)

    # No credit for a high reading or for losing load during "soft" landing.
    support = (forces.amin(-1) / 8).clamp(0, 1) * (forces.sum(-1) / (0.60 * runtime.weight)).clamp(
        0, 1
    )
    desired_leg = p[:, 2:4].mean(-1)
    compression_error = torch.relu(0.19 - desired_leg) + torch.relu(desired_leg - 0.24)
    compliance = support / (1 + (compression_error / 0.03).square())
    angular = data.root_ang_vel_w.torch[:, :2].square().sum(-1)
    air_entry = 0.4 / (1 + ((desired_leg - 0.30) / 0.065).square())
    ground_speed = (1 / (1 + (vz / 0.45).square())) * support
    rebound = torch.relu(vz - 0.25).square()
    drop_air = air & (axis == u.DROP)
    drop_buf = buffer & (axis == u.DROP)
    shaping = torch.where(drop_air, air_entry - 0.3 * angular, 0.0)
    shaping += torch.where(
        drop_buf, 2.0 * compliance + ground_speed - 0.40 * angular - rebound, 0.0
    )
    quick = (axis == u.DROP) & ~(drop_air | drop_buf) & (now - t.touch_ms <= 1000)
    shaping += torch.where(quick, 1.0 * support / (1 + ((s[:, 6] - c[:, 2]) / 0.04).square()), 0.0)
    high_launch = (axis == u.LAUNCH) & (t.launch_tick >= 0)
    short_launch = torch.exp(-((t.travel - t.launch_x) / 0.45).square())
    speed_credit = (vx / env.target_xy[:, 0].clamp_min(0.1)).clamp(0, 1) / (
        1 + ((vx - c[:, 0]) / 0.35).square()
    )
    shaping += torch.where(high_launch, 1.5 * support * short_launch * speed_credit, 0.0)
    if is_v4:
        stair = axis == v4.STAIR_DOWN
        shaping += torch.where(stair_air, 0.3 * air_entry - 0.25 * angular, 0.0)
        shaping += torch.where(
            stair_buf, 1.2 * compliance + 0.8 * ground_speed - 0.3 * angular - 0.5 * rebound, 0.0
        )
        # Encourage steady forward progress down the 10 steps while keeping body upright and off the stairs.
        descending = stair & (t.stair_done_tick < 0)
        step_credit = (vx / env.target_xy[:, 0].clamp_min(0.2)).clamp(0, 1.1)
        shaping += torch.where(descending & ~t.body_hit, 0.6 * step_credit, 0.0)
        shaping -= torch.where(stair & t.body_hit, 3.0, 0.0)
    # Store the special reward in a live non-height column so the height
    # forgiveness window remains exact for inspection.
    prior = result["density"][:, result["fields"].index("upright")].clone()
    replace_density(result, "upright", prior + shaping)
    env.maneuver_swing_difference.copy_(
        result["symmetry_diagnostics"]["leg_swing_signed_difference_rad"].squeeze(-1)
    )
    result["maneuver_reward_version"] = v4.REWARD if is_v4 else u.REWARD
