"""One numerical timing contract for new Isaac, MuJoCo and scoring consumers."""

from __future__ import annotations

VERSION = "motion48_height_travel_turn_schedule_v2"
EXTENDED_VERSION = "motion48_height020_rate_limited_schedule_v3"
RELAY_RAISE_VERSION = "motion040_stair_relay_fast_raise_v1"
RELAY_RECEIVE_VERSION = "motion040_stair_relay_supported_receive_v2"
RELAY_HEIGHT_RAMP_MS = 250
RELAY_SUPPORT_READY_MS = 60
RELAY_SPEED_RAMP_MS = 300
# Only these explicit flat cohorts use the fast command. Other Motion
# rehearsal consumes the existing rate-limited program.
RELAY_AXES = ("relay_raise025", "relay_raise034", "relay_accel040")
RELAY_RECEIVE_AXES = (*RELAY_AXES, "relay_receive")


def relay_cohort_id(axis):
    return RELAY_RECEIVE_AXES.index(axis) + 1 if axis in RELAY_RECEIVE_AXES else 0


def relay_times(cohort, like):
    """Command events after ordinary Motion ownership; negative offsets are not used."""
    import torch

    low = cohort == 1
    direct_accel = cohort == 3
    rise_from = torch.where(
        low,
        like.new_tensor(0.25),
        torch.where(direct_accel, like.new_tensor(0.40), like.new_tensor(0.34)),
    )
    # The low cohort first lowers on closed-loop flat ground and settles there.
    start = torch.where(
        low,
        like.new_tensor(2.50),
        torch.where(direct_accel, like.new_tensor(1.50), like.new_tensor(0.50)),
    )
    high = start + (cohort != 3).to(like) * (RELAY_HEIGHT_RAMP_MS / 1000)
    accel = high + RELAY_SUPPORT_READY_MS / 1000
    return rise_from, start, high, accel


def relay_tensor_program(age, target_xy, goals, cohort):
    import torch

    ordinary, ordinary_rate = extended_tensor_program(age, target_xy, goals)
    begin, start, high, accel = relay_times(cohort, age)
    phase = ((age - start) * (1000 / RELAY_HEIGHT_RAMP_MS)).clamp(0, 1)
    height = begin + (0.40 - begin) * phase
    height = torch.where(age >= high, 0.40, height)
    # Precondition from the existing legal .34 m reset with no state injection.
    prepare_slope = (begin - 0.34) / 1.5
    prepare = 0.34 + (begin - 0.34) * ((age - 0.50) / 1.5).clamp(0, 1)
    height = torch.where(age < start, prepare, height)
    settled_high = 0.34 + 0.06 * ((age - 0.50) / 0.50).clamp(0, 1)
    height = torch.where(cohort == 3, settled_high, height)
    factor = ((age - accel) * (1000 / RELAY_SPEED_RAMP_MS)).clamp(0, 1)
    values = torch.stack((target_xy[:, 0] * factor, torch.zeros_like(age), height), -1)
    rate = torch.where(
        (age >= start) & (age < high), (0.40 - begin) * (1000 / RELAY_HEIGHT_RAMP_MS), 0.0
    )
    rate = torch.where((cohort == 1) & (age >= 0.50) & (age < 2.0), prepare_slope, rate)
    rate = torch.where((cohort == 3) & (age >= 0.50) & (age < 1.0), 0.12, rate)
    return torch.where((cohort > 0)[:, None], values, ordinary), torch.where(
        cohort > 0, rate, ordinary_rate
    )


def relay_scored_start(target_xy, goals, cohort):
    import torch

    *_, accel = relay_times(cohort, goals)
    return torch.where(
        cohort > 0,
        accel + RELAY_SPEED_RAMP_MS / 1000 + 1.0,
        extended_scored_start(target_xy, goals),
    )


def relay_phase_flags(age, goals, cohort):
    import torch

    quiet, ramp = extended_phase_flags(age, goals)
    _, _, high, accel = relay_times(cohort, age)
    return (
        torch.where(cohort > 0, (age >= high) & (age < accel), quiet),
        torch.where(cohort > 0, (age >= accel) & (age < accel + RELAY_SPEED_RAMP_MS / 1000), ramp),
    )


def receive_tensor_program(age, target_xy, goals, cohort, initial, carry, rise, launch):
    """Training command based on actual support. No new policy input columns."""
    import torch

    normal, rate = relay_tensor_program(age, target_xy, goals, cohort)
    low = cohort == 4
    since_rise = age - rise
    rise_time = RELAY_HEIGHT_RAMP_MS / 1000
    rise_fraction = (since_rise / rise_time).clamp(0, 1)
    height = initial + (0.40 - initial) * rise_fraction
    height = torch.where((rise >= 0) & (since_rise >= rise_time), 0.40, height)
    height = torch.where(rise < 0, initial, height)
    factor = torch.where(
        launch < 0, 0.0, ((age - launch) / (RELAY_SPEED_RAMP_MS / 1000)).clamp(0, 1)
    )
    start_v = torch.where(low, carry, 0.0)
    vx = start_v + (target_xy[:, 0] - start_v) * factor
    cmd = torch.stack((vx, normal[:, 1], torch.where(low, height, normal[:, 2])), -1)
    rising = (rise >= 0) & (since_rise >= 0) & (since_rise < rise_time)
    rate = torch.where(low, torch.where(rising, (0.40 - initial) / rise_time, 0.0), rate)
    return torch.where((cohort > 0)[:, None], cmd, normal), rate


def extended_tensor_program(age, target_xy, goals):
    import torch

    duration = (goals - 0.34).abs() / 0.02
    moving_height = (goals - 0.34).abs() > 1e-6
    phase = ((age - 1) / duration.clamp_min(0.01)).clamp(0, 1)
    height = 0.34 + (goals - 0.34) * phase
    height = torch.where(phase >= 1, goals, height)
    ready = torch.where(moving_height, 2.0 + duration, age.new_full(age.shape, 0.5))
    linear = ((age - ready) / 1.0).clamp(0, 1)
    mixed = (target_xy[:, 0] != 0) & (target_xy[:, 1] != 0)
    angular = torch.where(mixed, ((age - ready - 4) / 2).clamp(0, 1), linear)
    rate = torch.where((age > 1) & (age < 1 + duration), (goals - 0.34).sign() * 0.02, 0.0)
    return torch.cat(
        (
            target_xy[:, 0:1] * linear[:, None],
            target_xy[:, 1:2] * angular[:, None],
            height[:, None],
        ),
        -1,
    ), rate


def extended_scored_start(target_xy, goals):
    import torch

    duration = (goals - 0.34).abs() / 0.02
    ready = torch.where(duration > 1e-6, 2 + duration, torch.full_like(duration, 0.5))
    return ready + torch.where((target_xy[:, 0] != 0) & (target_xy[:, 1] != 0), 7.0, 3.0)


def extended_phase_flags(age, goals):
    """Causal Critic phase flags for the same rate-limited schedule."""
    import torch

    duration = (goals - 0.34).abs() / 0.02
    ready = torch.where(duration > 1e-6, 2 + duration, torch.full_like(duration, 0.5))
    quiet = (duration > 1e-6) & (age >= 1 + duration) & (age < ready)
    ramp = (age >= ready) & (age < ready + 1)
    return quiet, ramp


def extended_numpy_program(seconds, command):
    import numpy as np

    vx, yaw, goal = command
    duration = abs(goal - 0.34) / 0.02
    phase = float(np.clip((seconds - 1) / max(duration, 0.01), 0, 1))
    height = goal if phase >= 1 else 0.34 + (goal - 0.34) * phase
    ready = 2 + duration if duration > 1e-6 else 0.5
    linear = float(np.clip(seconds - ready, 0, 1))
    angular = float(np.clip((seconds - ready - 4) / 2, 0, 1)) if vx and yaw else linear
    return np.array([vx * linear, yaw * angular, height])


def tensor_program(age, target_xy, goals):
    import torch

    changing = (goals - 0.34).abs() > 1e-6
    height = 0.34 + (goals - 0.34) * ((age - 1.0) / 2.0).clamp(0, 1)
    linear = torch.where(changing, ((age - 6.0) / 2.0).clamp(0, 1), ((age - 0.5) / 1.0).clamp(0, 1))
    mixed = (target_xy[:, 0] != 0) & (target_xy[:, 1] != 0)
    angular = torch.where(
        mixed,
        torch.where(changing, ((age - 11.0) / 2.0).clamp(0, 1), ((age - 5.0) / 2.0).clamp(0, 1)),
        linear,
    )
    command = torch.cat(
        (
            target_xy[:, 0:1] * linear[:, None],
            target_xy[:, 1:2] * angular[:, None],
            height[:, None],
        ),
        -1,
    )
    rate = torch.where((age > 1) & (age < 3), (goals - 0.34) / 2.0, torch.zeros_like(goals))
    return command, rate


def numpy_program(seconds, command):
    import numpy as np

    vx, yaw, goal = command
    changing = abs(goal - 0.34) > 1e-6

    def clip(x):
        return float(np.clip(x, 0.0, 1.0))

    height = 0.34 + (goal - 0.34) * clip((seconds - 1.0) / 2.0)
    linear = clip((seconds - 6.0) / 2.0) if changing else clip((seconds - 0.5) / 1.0)
    angular = (
        (clip((seconds - 11.0) / 2.0) if changing else clip((seconds - 5.0) / 2.0))
        if vx and yaw
        else linear
    )
    return np.array([vx * linear, yaw * angular, height])


def scored_start(command):
    vx, yaw, goal = command
    changing = abs(goal - 0.34) > 1e-6
    return (13.0 if vx and yaw else 10.0) if changing else (7.0 if vx and yaw else 5.0)
