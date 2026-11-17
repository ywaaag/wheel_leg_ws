"""One visible-command Teacher owns all six physical target channels."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_stand.learning.distillation.routing import ActionLabels, Teacher, label
from native_stand.tasks.motion.teacher_domain import mask, validate

FROZEN_TEST_SCOPE = "PORTABLE"


def domain(role):
    return dict(
        version="motion_turn_retention_domain_v1",
        role=role,
        command_tolerance=1e-6,
        retained_max_turn_vx_mps=1,
        retained_max_turn_yaw_rad_s=0.5,
    )


def test_actual_31d_commands_partition_retention_and_extension_without_future_or_measured_speed():
    commands = np.array(
        [
            [0, 0, 0.34],
            [3.6, 0, 0.34],
            [-3.6, 0, 0.34],
            [0.25, 0, 0.2],
            [1, 0.5, 0.34],
            [-1, -0.5, 0.34],
            [-1, 0.5, 0.34],
            [2, 1, 0.34],
            [2, -1, 0.34],
            [-2, 1, 0.34],
            [-2, -1, 0.34],
            [1.5, -0.5, 0.34],
            [0, 0, 0.34],
        ],
        np.float32,
    )
    obs = torch.zeros((len(commands), 31))
    obs[:, 22:25] = torch.tensor(commands) / torch.tensor([4, 4, 0.5])
    obs[-1, :3] = 5
    obs[-1, 10:16] = 10  # A push cannot route a zero-command state to turn Teacher.
    before = obs.clone()
    teachers = []
    for value, role in enumerate(["retained_actor", "turn_teacher"]):
        d = domain(role)
        validate(d)
        model = SimpleNamespace(mean=lambda x, value=value: torch.full((len(x), 6), float(value)))
        teachers.append(Teacher(role, model, ActionLabels("physical"), 0, {}, observation_domain=d))
    target, owner, valid = label(
        teachers, obs, {"future_scenario": np.arange(len(obs))}, ActionLabels("physical")
    )
    assert owner.tolist() == [0] * 7 + [1] * 5 + [0] and valid.all()
    torch.testing.assert_close(target, owner[:, None].expand(-1, 6).float())
    torch.testing.assert_close(obs, before)
    torch.testing.assert_close(
        mask(obs, domain("retained_actor")), ~mask(obs, domain("turn_teacher"))
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("command_tolerance", float("nan")),
        ("retained_max_turn_vx_mps", 0),
        ("role", "hidden_episode"),
        ("retained_max_turn_yaw_rad_s", -1),
    ],
)
def test_rejects_invalid_partition(key, value):
    cfg = domain("retained_actor")
    cfg[key] = value
    with pytest.raises(ValueError):
        validate(cfg)
