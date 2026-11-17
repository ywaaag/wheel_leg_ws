"""Exact routed local labels and real BC/Adam continuation through the consumer."""

import copy
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_iterative_supervision import fixture_job

from native_stand.artifacts.io import read_json
from native_stand.experiments.supervision_flow import execute
from native_stand.learning.distillation.routing import ActionLabels, Teacher
from native_stand.learning.distillation.sensitivity import (
    loss,
    make_directions,
    teacher_targets,
    validate,
)

FROZEN_TEST_SCOPE = "PORTABLE"
CONFIG = dict(
    version="motion_local_response_v1", weight=0.02, directions=2, finite_step=0.001, batch_size=16
)
GRAVITY_CONFIG = {
    **CONFIG,
    "version": "motion_local_response_gravity_tangent_v2",
    "directions": 4,
}


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(31, 6)
        self.seen = []

    def forward(self, observation, stochastic_output=False):
        x = observation["student_actor"]
        self.seen.append(x.detach().clone())
        return self.layer(x)


@pytest.mark.parametrize("config", [CONFIG, GRAVITY_CONFIG])
def test_exact_teacher_derivative_uses_actual_owner_codec_and_no_unknown_query(config):
    torch.manual_seed(1)
    model = Linear().requires_grad_(False)
    teacher = Teacher(
        "one",
        SimpleNamespace(actor=model),
        ActionLabels("affine", gains=[2] * 6, center=[0.1] * 6),
        0,
        {},
    )
    x = torch.randn(3, 31)
    before = x.clone()
    x[1] = 100
    before = x.clone()
    rng = torch.get_rng_state().clone()
    d = make_directions(x, config, 81)
    torch.testing.assert_close(torch.get_rng_state(), rng)
    assert not d[:, :, 22:].any()
    if config == CONFIG:
        assert not d[:, :, 3:6].any()
    codec = ActionLabels("affine", gains=[0.5] * 6, center=[0] * 6)
    target = teacher_targets([teacher], x, torch.tensor([0, -1, 0]), codec, d, config)
    expected = 4 * torch.einsum("oc,bdc->bdo", model.layer.weight, d[[0, 2]])
    torch.testing.assert_close(target[[0, 2]], expected)
    assert torch.isnan(target[1]).all()
    assert len(model.seen) == 1 and len(model.seen[0]) == 2
    torch.testing.assert_close(x, before)


@pytest.mark.parametrize("config", [CONFIG, GRAVITY_CONFIG])
def test_student_response_loss_has_weight_gradients_and_finite_difference_accuracy(config):
    torch.manual_seed(2)
    student = Linear()
    x = torch.randn(5, 31)
    d = make_directions(x, config, 1)
    exact = torch.einsum("oc,bdc->bdo", student.layer.weight.detach(), d)
    p = dict(leg_scale_rad=0.05, wheel_scale_rad_s=10)
    contract = dict(leg_halfwidth_rad=0.5, wheel_halfwidth_rad_s=80)
    assert loss(student, x, d, exact, config, p, contract) < 1e-7
    objective = loss(student, x, d, torch.zeros_like(exact), config, p, contract)
    objective.backward()
    assert student.layer.weight.grad.norm() > 0


@pytest.mark.parametrize("config", [CONFIG, GRAVITY_CONFIG])
def test_actual_supervision_local_labels_unknown_and_adam_resume_match(tmp_path, config):
    job = fixture_job(tmp_path, rounds=2)
    physical = dict(
        kind="motion_physical_huber", leg_scale_rad=0.05, wheel_scale_rad_s=10, sensitivity=config
    )
    job = dataclasses.replace(
        job, supervision=dataclasses.replace(job.supervision, iteration=None, loss=physical)
    )

    def run(path, stop):
        return execute(
            job,
            path,
            stop_requested=stop,
            on_round_complete=lambda p: counts.append(p["round"]),
            on_round_saved=lambda p: None,
        )

    counts = []
    full = tmp_path / "full"
    _, done = run(full, lambda: False)
    assert done
    counts = []
    resumed = tmp_path / "resumed"
    _, done = run(resumed, lambda: len(counts) == 1)
    assert not done
    _, done = run(resumed, lambda: False)
    assert done and counts == [1, 2]
    with np.load(resumed / "phase_000_label/labels.npz") as payload:
        assert payload["response_directions"].shape == (60, config["directions"], 31)
        assert np.isfinite(payload["teacher_response"]).all()
    a = torch.load(full / "phase_001_fit/distillation_latest.pt", weights_only=False)
    b = torch.load(resumed / "phase_001_fit/distillation_latest.pt", weights_only=False)
    for key in a["actor"]:
        torch.testing.assert_close(a["actor"][key], b["actor"][key], atol=0, rtol=0)
    assert a["history"] == b["history"] and a["split"] == b["split"]
    assert read_json(resumed / "supervision_state.json")["phase_cursor"] == 3


def test_gravity_tangents_and_network_queries_stay_on_the_actual_sphere():
    torch.manual_seed(72)
    model = Linear()
    states = torch.randn(7, 31)
    before = states.clone()
    directions = make_directions(states, GRAVITY_CONFIG, 3)
    gravity = states[:, 3:6]
    tangents = directions[:, :2, 3:6]
    torch.testing.assert_close((tangents * gravity[:, None]).sum(-1), torch.zeros(7, 2))
    torch.testing.assert_close(tangents.norm(dim=-1), torch.ones(7, 2))
    torch.testing.assert_close((tangents[:, 0] * tangents[:, 1]).sum(-1), torch.zeros(7))
    assert not directions[:, :2, :3].any()
    assert not directions[:, :2, 6:].any()
    assert not directions[:, 2:, 3:6].any()
    loss(
        model,
        states,
        directions,
        torch.zeros(7, 4, 6),
        GRAVITY_CONFIG,
        dict(leg_scale_rad=0.05, wheel_scale_rad_s=10),
        dict(leg_halfwidth_rad=0.5, wheel_halfwidth_rad_s=80),
    )
    for seen in model.seen:
        shaped = seen.reshape(7, 4, 31)
        torch.testing.assert_close(
            shaped[:, :, 3:6].norm(dim=-1), gravity.norm(dim=-1)[:, None].expand(-1, 4)
        )
        torch.testing.assert_close(shaped[:, :, 22:], states[:, None, 22:].expand(-1, 4, -1))
    torch.testing.assert_close(states, before)


def test_gravity_response_rejects_radial_or_missing_gravity_definition():
    with pytest.raises(ValueError):
        validate({**GRAVITY_CONFIG, "directions": 2})
    with pytest.raises(ValueError, match="gravity"):
        make_directions(torch.zeros(2, 31), GRAVITY_CONFIG, 1)


@pytest.mark.parametrize(
    "key,value",
    [("weight", 0), ("finite_step", float("nan")), ("directions", 0), ("batch_size", 9000)],
)
def test_invalid_sensitivity_config_rejected(key, value):
    cfg = copy.deepcopy(CONFIG)
    cfg[key] = value
    with pytest.raises(ValueError):
        validate(cfg)
