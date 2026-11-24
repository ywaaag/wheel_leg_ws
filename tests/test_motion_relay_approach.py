"""Shared fast Motion command schedule and the unchanged rehearsal route."""

from types import SimpleNamespace

import torch

from native_stand.tasks.motion.maneuver_program import (
    RELAY_RAISE_VERSION,
    extended_tensor_program,
    relay_phase_flags,
    relay_tensor_program,
)
from native_stand.tasks.motion.maneuver_statistics import episode_class
from native_stand.tasks.motion.maneuver_targets import command_program

FROZEN_TEST_SCOPE = "PORTABLE"


def test_025_raise_and_040_launch_use_same_clock_as_case_command():
    axis = torch.ones(7, dtype=torch.int64)
    age = torch.tensor([2.5, 2.625, 2.75, 2.81, 2.96, 3.11, 4.0], dtype=torch.float64)
    target = torch.tensor([[2.0, 0.0]], dtype=torch.float64).repeat(len(age), 1)
    height = torch.full_like(age, 0.40)
    cmd, rate = relay_tensor_program(age, target, height, axis)
    torch.testing.assert_close(cmd[:, 2], height.new_tensor([0.25, 0.325, *([0.40] * 5)]))
    torch.testing.assert_close(cmd[:, 0], height.new_tensor([0, 0, 0, 0, 1, 2, 2]))
    torch.testing.assert_close(rate, height.new_tensor([0.6, 0.6, 0, 0, 0, 0, 0]))
    case = dict(
        command=[2.0, 0.0, 0.40], axis="relay_raise025", command_program_version=RELAY_RAISE_VERSION
    )
    for sec, row in zip(age, cmd, strict=True):
        torch.testing.assert_close(torch.from_numpy(command_program(float(sec), case)), row)
    quiet, ramp = relay_phase_flags(age, height, axis)
    assert quiet.tolist() == [False, False, True, False, False, False, False]
    assert ramp.tolist() == [False, False, False, True, True, False, False]


def test_040_launch_cohort_does_not_change_existing_034_rehearsal_commands():
    age = torch.tensor([1.70, 1.70, 0.50])
    goals = torch.tensor([0.34, 0.40, 0.40])
    target = torch.tensor([[3.6, 0], [2.0, 0], [2.0, 0]])
    commands, rate = relay_tensor_program(age, target, goals, torch.tensor([0, 3, 2]))
    original, original_rate = extended_tensor_program(age[:1], target[:1], goals[:1])
    torch.testing.assert_close(commands[:1], original)
    torch.testing.assert_close(rate[:1], original_rate)
    torch.testing.assert_close(commands[1], torch.tensor([2 * (0.14 / 0.3), 0, 0.40]))
    torch.testing.assert_close(commands[2], torch.tensor([0.0, 0.0, 0.34]))


def test_fast_window_counts_height_without_load_as_unready_at_launch():
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        stage_spec={"commands": [[2.0, 0.0]], "command_program_version": RELAY_RAISE_VERSION},
        maneuver_relay_cohort=torch.ones(1, dtype=torch.int64),
        command_index=torch.zeros(2, dtype=torch.int64),
    )
    stats = episode_class(object)(env)
    s = torch.zeros(2, 12)
    s[:, 6] = 0.4
    posture = torch.zeros(2, 2)
    valid = torch.ones(2, dtype=torch.bool)
    cmd = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, 0.4]])
    stats.observe_fast(torch.full((2,), 2.81), valid, torch.tensor([False, True]), cmd, s, posture)
    # A wheel returning later cannot relabel the already measured launch.
    stats.observe_fast(torch.full((2,), 2.82), valid, valid, cmd, s, posture)
    assert stats.fast_response[:, 4:6].tolist() == [[1.0, 0.0], [1.0, 1.0]]
