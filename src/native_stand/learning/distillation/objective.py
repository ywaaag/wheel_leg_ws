"""Explicit physical-target BC objective and episode/phase sampling."""

from math import isfinite

import torch

from native_stand.tasks.motion.encoding import WHEELS

PHYSICAL_HUBER = "physical_huber"
STAIR_WHEEL_LOGIT_HUBER = "stair_wheel_logit_huber_v1"


def validate_objective(config, student_kind):
    if config is None:
        return
    if student_kind not in (
        "recovery_physical",
        "stair_recovery_physical",
        "stair_autonomous_physical",
        "stair_atomic_physical",
    ):
        raise ValueError("Physical Huber requires the Recovery physical decoder")
    kind = config.get("kind")
    fields = {"kind", "scales", "phase_weights", "updates_per_round"}
    if kind == STAIR_WHEEL_LOGIT_HUBER:
        fields.add("wheel_logit_weight")
        if student_kind != "stair_atomic_physical":
            raise ValueError("Wheel logit supervision requires the single-network Stair Actor")
    elif kind != PHYSICAL_HUBER:
        raise ValueError("Unsupported physical supervised objective")
    if set(config) != fields:
        raise ValueError("Explicit physical objective fields required")
    if config["scales"] != [
        0.05,
        0.05,
        10.0,
        0.05,
        0.05,
        10.0,
    ]:
        raise ValueError("Recovery physical Huber scales differ")
    if kind == STAIR_WHEEL_LOGIT_HUBER:
        weight = config["wheel_logit_weight"]
        if type(weight) not in (int, float) or not isfinite(weight) or weight <= 0:
            raise ValueError("Wheel logit supervision requires a positive finite weight")
    if type(config["updates_per_round"]) is not int or config["updates_per_round"] < 1:
        raise ValueError("Positive fixed supervised update count required")
    weights = config["phase_weights"]
    if not weights or any(
        not torch.isfinite(torch.tensor(float(v))) or float(v) <= 0 for v in weights.values()
    ):
        raise ValueError("Positive finite phase weights required")


def per_row_loss(prediction, target, config=None):
    if config is None:
        return (prediction - target).square().mean(-1)
    residual = (prediction - target) / prediction.new_tensor(config["scales"])
    return torch.nn.functional.huber_loss(
        residual, torch.zeros_like(residual), reduction="none"
    ).mean(-1)


def actor_loss(student, states, target, config):
    if config["kind"] != STAIR_WHEEL_LOGIT_HUBER:
        physical = student({"student_actor": states}, stochastic_output=False)
        return per_row_loss(physical, target, config).mean()

    physical, logits = student.mean_and_logits(states)
    # The two wheel outputs are 100 * tanh(z). Endpoint labels get finite
    # reference coordinates without changing any executed physical targets.
    coordinates = (target[..., WHEELS] / 100.0).clamp(-0.995, 0.995).atanh()
    wheel_loss = torch.nn.functional.huber_loss(logits[..., WHEELS], coordinates)
    return per_row_loss(physical, target, config).mean() + config["wheel_logit_weight"] * wheel_loss


def sampling_weights(episodes, phases, phase_weights):
    """Each episode gets equal mass; its observed phases get declared relative mass."""
    episodes = torch.as_tensor(episodes)
    phases = torch.as_tensor(phases)
    if phases.shape != episodes.shape or not len(episodes):
        raise ValueError("Actual per-row Recovery phase evidence required")
    result = torch.zeros(len(episodes), dtype=torch.float64)
    for episode in episodes.unique():
        mask = episodes == episode
        present = phases[mask].unique().tolist()
        if any(str(p) not in phase_weights for p in present):
            raise ValueError("Unknown Recovery sampling phase")
        mass = sum(phase_weights[str(p)] for p in present)
        for phase in present:
            rows = mask & (phases == phase)
            result[rows] = phase_weights[str(phase)] / mass / int(rows.sum())
    return result / result.sum()
