"""Observable-only Motion Teacher domains for supervision, never deployment."""

import math

VERSION = "motion_observable_teacher_domain_v1"
ROLES = ("quiet_c0", "core_vm1", "new_u2200")
TURN_VERSION = "motion_turn_retention_domain_v1"
MATRIX_VERSION = "motion_capability_teacher_domain_v2"
MATRIX_ROLES = ("retained_vm1", "extended_u2200")
REPLICATION_VERSION = "motion_replication_teacher_domain_v3"


def validate(config):
    if config.get("version") == REPLICATION_VERSION:
        keys = {
            "version",
            "role",
            "reference_height_m",
            "command_tolerance",
            "core_forward_mps",
            "core_reverse_mps",
            "spin_max_yaw_rad_s",
            "quiet_c0_enabled",
            "quiet_gyro_rad_s",
            "quiet_leg_dq_rad_s",
            "quiet_wheel_dq_rad_s",
            "quiet_tilt_rad",
        }
        if set(config) != keys or config["role"] not in ROLES:
            raise ValueError("Explicit three-Teacher replication partition required")
        if type(config["quiet_c0_enabled"]) is not bool or any(
            not isinstance(config[k], int | float) or not math.isfinite(config[k]) or config[k] <= 0
            for k in keys - {"version", "role", "quiet_c0_enabled"}
        ):
            raise ValueError("Finite positive replication domain parameters required")
        return
    if config.get("version") == TURN_VERSION:
        expected = {
            "version",
            "role",
            "command_tolerance",
            "retained_max_turn_vx_mps",
            "retained_max_turn_yaw_rad_s",
        }
        if set(config) != expected or config["role"] not in ("retained_actor", "turn_teacher"):
            raise ValueError("Explicit turn/retention partition required")
        if any(
            not isinstance(config[k], int | float) or not math.isfinite(config[k]) or config[k] <= 0
            for k in expected - {"version", "role"}
        ):
            raise ValueError("Finite positive turn partition parameters required")
        return
    if config.get("version") == MATRIX_VERSION:
        keys = {
            "version",
            "role",
            "reference_height_m",
            "command_tolerance",
            "retained_max_vx_mps",
            "spin_max_vx_mps",
            "spin_max_yaw_rad_s",
        }
        if set(config) != keys or config["role"] not in MATRIX_ROLES:
            raise ValueError("Explicit capability Teacher domain required")
        if any(
            not isinstance(config[k], int | float) or not math.isfinite(config[k]) or config[k] <= 0
            for k in keys - {"version", "role"}
        ):
            raise ValueError("Positive finite capability Teacher domain required")
        return
    expected = {
        "version",
        "role",
        "reference_height_m",
        "command_tolerance",
        "core_max_vx_mps",
        "quiet_gyro_rad_s",
        "quiet_leg_dq_rad_s",
        "quiet_wheel_dq_rad_s",
        "quiet_tilt_rad",
    }
    if set(config) != expected or config["version"] != VERSION or config["role"] not in ROLES:
        raise ValueError("Explicit observable Motion Teacher domain required")
    if any(
        not isinstance(config[k], int | float) or not math.isfinite(config[k]) or config[k] <= 0
        for k in expected - {"version", "role"}
    ):
        raise ValueError("Finite positive observable domain parameters required")


def mask(observation, config):
    import torch

    tolerance = config["command_tolerance"]
    command = observation[:, 22:25] * observation.new_tensor([4.0, 4.0, 0.5])
    if config["version"] == TURN_VERSION:
        extended_turn = (command[:, 1].abs() > tolerance) & (
            (command[:, 0].abs() > config["retained_max_turn_vx_mps"] + tolerance)
            | (command[:, 1].abs() > config["retained_max_turn_yaw_rad_s"] + tolerance)
        )
        return extended_turn if config["role"] == "turn_teacher" else ~extended_turn
    if config["version"] == MATRIX_VERSION:
        same_height = (command[:, 2] - config["reference_height_m"]).abs() <= tolerance
        straight = (command[:, 1].abs() <= tolerance) & (
            command[:, 0].abs() <= config["retained_max_vx_mps"] + tolerance
        )
        spin = (command[:, 0].abs() <= config["spin_max_vx_mps"]) & (
            command[:, 1].abs() <= config["spin_max_yaw_rad_s"] + tolerance
        )
        retained = same_height & (straight | spin)
        return retained if config["role"] == "retained_vm1" else ~retained
    same_height = (command[:, 2] - config["reference_height_m"]).abs() <= tolerance
    straight = command[:, 1].abs() <= tolerance
    if config["version"] == REPLICATION_VERSION:
        translation = (command[:, 0] >= -config["core_reverse_mps"] - tolerance) & (
            command[:, 0] <= config["core_forward_mps"] + tolerance
        )
        spin = (command[:, 0].abs() <= tolerance) & (
            command[:, 1].abs() <= config["spin_max_yaw_rad_s"] + tolerance
        )
        core = same_height & ((straight & translation) | spin)
    else:
        core = (
            same_height & straight & (command[:, 0].abs() <= config["core_max_vx_mps"] + tolerance)
        )
    quiet = (
        core
        & (command[:, 0].abs() <= tolerance)
        & (torch.linalg.vector_norm(observation[:, :3] * 4, dim=1) <= config["quiet_gyro_rad_s"])
        & ((observation[:, [10, 11, 13, 14]] * 20).abs().amax(1) <= config["quiet_leg_dq_rad_s"])
        & ((observation[:, [12, 15]] * 20).abs().amax(1) <= config["quiet_wheel_dq_rad_s"])
        & (-observation[:, 4] >= math.cos(config["quiet_tilt_rad"]))
    )
    if config["version"] == REPLICATION_VERSION:
        quiet &= (command[:, 1].abs() <= tolerance) & config["quiet_c0_enabled"]
    return (
        quiet
        if config["role"] == "quiet_c0"
        else core & ~quiet
        if config["role"] == "core_vm1"
        else ~core
    )
