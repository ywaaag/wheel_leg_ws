"""Local Teacher response at real observations; never executes perturbed states."""

import math

import torch

VERSION = "motion_local_response_v1"
COLUMNS = (0, 1, 2, *range(6, 22))


def validate(config):
    if (
        set(config) != {"version", "weight", "directions", "finite_step", "batch_size"}
        or config["version"] != VERSION
    ):
        raise ValueError("Explicit motion_local_response_v1 required")
    if any(
        not isinstance(config[k], int | float) or not math.isfinite(config[k]) or config[k] <= 0
        for k in ("weight", "finite_step")
    ):
        raise ValueError("Positive finite local-response weight and step required")
    if (
        type(config["directions"]) is not int
        or not 1 <= config["directions"] <= 4
        or type(config["batch_size"]) is not int
        or not 1 <= config["batch_size"] <= 4096
    ):
        raise ValueError("Bounded local-response directions and label batch required")


def make_directions(observation, config, seed):
    """Dedicated generator; excludes commands, gravity manifold and mode flags."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    value = torch.randn((len(observation), config["directions"], len(COLUMNS)), generator=generator)
    value /= value.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    directions = torch.zeros((len(observation), config["directions"], 31), dtype=observation.dtype)
    directions[:, :, COLUMNS] = value
    return directions.to(observation.device)


def teacher_targets(teachers, observation, owner, student_codec, directions, config):
    """Exact autograd Jv at each admitted actual state, retaining its single owner."""
    target = observation.new_full((len(observation), directions.shape[1], 6), float("nan"))
    for teacher_index, teacher in enumerate(teachers):
        rows = torch.nonzero(owner == teacher_index).flatten()
        for offset in range(0, len(rows), config["batch_size"]):
            indices = rows[offset : offset + config["batch_size"]]
            x = observation[indices].detach().requires_grad_(True)
            with torch.enable_grad():
                raw = teacher.model.actor({"student_actor": x}, stochastic_output=False)
                converted = student_codec.labels(teacher.codec.physical(raw, x), x)
                jacobian = torch.stack(
                    [
                        torch.autograd.grad(
                            converted[:, channel].sum(), x, retain_graph=channel < 5
                        )[0]
                        for channel in range(6)
                    ],
                    dim=1,
                )
            target[indices] = torch.einsum("boc,bdc->bdo", jacobian.detach(), directions[indices])
    return target


def loss(student, states, directions, target, config, physical_config, output_contract):
    """Central differences of Student only; differentiable in weights, no Hessian."""
    step = config["finite_step"]
    delta = directions * step
    shape = (-1, states.shape[1])
    plus = student(
        {"student_actor": (states[:, None] + delta).reshape(shape)}, stochastic_output=False
    )
    minus = student(
        {"student_actor": (states[:, None] - delta).reshape(shape)}, stochastic_output=False
    )
    response = ((plus - minus) / (2 * step)).reshape_as(target)
    leg = output_contract["leg_halfwidth_rad"] / physical_config["leg_scale_rad"]
    wheel = output_contract["wheel_halfwidth_rad_s"] / physical_config["wheel_scale_rad_s"]
    error = (response - target) * response.new_tensor([leg, leg, wheel, leg, leg, wheel])
    return config["weight"] * torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error))
