"""Classify the narrow flat-spin projection failure before PhysX resets the row."""

import torch


def isolated_flat_spin_candidate(
    gaps,
    wheel_columns,
    wheel_force,
    *,
    in_scope,
    physical_fault,
    other_fault,
    penetration_limit_m,
    config,
):
    """The old limit still invalidates the step, even if the row alone can end."""
    severe = gaps < -penetration_limit_m
    wheels = severe.index_select(1, wheel_columns)
    return (
        in_scope
        & physical_fault
        & ~other_fault
        & torch.isfinite(gaps).all(-1)
        & torch.isfinite(wheel_force).all(-1)
        & (severe.sum(-1) == 1)
        & wheels.any(-1)
        & (~wheels | (wheel_force <= config["maximum_flagged_wheel_load_N"])).all(-1)
        & (gaps.amin(-1) >= -(penetration_limit_m + config["maximum_excess_m"]))
    )
