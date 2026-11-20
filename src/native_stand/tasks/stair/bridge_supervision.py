"""Stair and Recovery Teachers on one explicitly requested two-phase Actor input."""

from math import isfinite

import torch

from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import encode_actor_input, encode_task

from .observations import ACTOR_FIELDS
from .spec import ACTION, ACTOR_DIM, CHANNELS, FRAME_DIM, STAND_HEIGHT

INPUT = "stair_proprio26_recovery_request_v1"
OUTPUT = "stair_recovery_cubic_mean_v1"
KIND = "stair_recovery_physical"
STAIR_VIEW = "stair26_to_stair25_v1"
RECOVERY_VIEW = "stair26_to_recovery31_v1"
TEACHER_VIEWS = (STAIR_VIEW, RECOVERY_VIEW)
INPUT_FIELDS = (*ACTOR_FIELDS, ("recovery_requested", 1))
RECOVERY_OUTPUT = "recovery_cubic_physical_Gaussian_v2"
RECOVERY_INPUT = "recovery_cubic_physical_v2"


def student_input():
    return {
        "version": INPUT,
        "fields": [{"name": name, "width": width} for name, width in INPUT_FIELDS],
        "leg_q_and_previous_scale_rad": 1.5,
        "wheel_previous_scale_rad_s": 100.0,
        "request": "binary external latch; 0 for over-edge, 1 for recovery until episode end",
    }


def teacher_mask(observation, view):
    if observation.shape != (len(observation), ACTOR_DIM + 1):
        raise ValueError("Stair bridge needs the declared 26D Actor input")
    request = observation[:, ACTOR_DIM]
    if not bool(((request == 0) | (request == 1)).all()):
        raise ValueError("Stair Recovery request must be a visible binary input")
    return request == int(view == RECOVERY_VIEW)


def teacher_observation(observation, view):
    if view == STAIR_VIEW:
        return observation[:, :ACTOR_DIM]
    height = observation[:, 24] * 0.50
    if not bool(torch.isclose(height, height.new_tensor(STAND_HEIGHT), rtol=0, atol=1e-6).all()):
        raise ValueError("Stair Recovery Teacher is bound to the 0.34m stand goal")
    zero = torch.zeros_like(height)
    command = torch.stack((zero, zero, height), dim=-1)
    return encode_actor_input(observation[:, :FRAME_DIM], encode_task(command, skill="Recovery"))


def stair_teacher_target(raw, observation, contract):
    return ActionDecoder.from_contract(contract["center_definition"]).decode(
        raw, observation[:, 23] * 0.50
    )["requested_target"]


def student_output(recovery_contract, hidden_dims):
    center = recovery_contract.get("center_rad", ())
    if (
        recovery_contract.get("action_version") != RECOVERY_OUTPUT
        or len(center) != 4
        or any(not isfinite(c) or abs(c) > 1.35 for c in center)
        or recovery_contract.get("leg_lower_rad") != [-1.5] * 4
        or recovery_contract.get("leg_upper_rad") != [1.5] * 4
        or recovery_contract.get("wheel_scale_rad_s") != 100.0
        or recovery_contract.get("center_slope_rad") != 0.15
    ):
        raise ValueError("Stair bridge requires the frozen Recovery cubic mean decoder")
    return {
        "action_version": OUTPUT,
        "input_version": INPUT,
        "mean_activation": "Tanh",
        "actor_dimensions": [ACTOR_DIM + 1, *hidden_dims, 6],
        "decoder": "recovery_centered_cubic_v1",
        "center_rad": list(center),
        "leg_lower_rad": recovery_contract["leg_lower_rad"],
        "leg_upper_rad": recovery_contract["leg_upper_rad"],
        "center_slope_rad": recovery_contract["center_slope_rad"],
        "wheel_scale_rad_s": recovery_contract["wheel_scale_rad_s"],
        "output_order_model": list(CHANNELS),
        "previous": "actual_adopted_physical_target",
        "request_transition_blend_s": 0.03,
    }


def validate_inference(spec):
    output = spec.output_contract
    if (
        (spec.input_dim, spec.output_dim) != (ACTOR_DIM + 1, 6)
        or spec.input_contract != student_input()
        or output != student_output({**output, "action_version": RECOVERY_OUTPUT}, spec.hidden_dims)
    ):
        raise ValueError("Stair bridge inference contract differs")


def validate_job(job):
    recipe = job.supervision
    if (
        job.algorithm != "distillation"
        or job.backend != "cpu"
        or job.action.version != OUTPUT
        or job.model.action_version != OUTPUT
        or job.model.interface != INPUT
        or (job.model.actor_input, job.action.dim) != (ACTOR_DIM + 1, 6)
        or job.observation.frame_dim != FRAME_DIM
        or (job.observation.leg_input_scale_rad, job.observation.wheel_input_scale_rad_s)
        != (1.5, 100.0)
        or job.action.order != CHANNELS
        or job.action.leg_scale_rad != 0.15
        or job.action.wheel_scale_rad_s != 100.0
        or job.initialization.mode != "scratch"
        or job.limits.smoke_updates
        or job.limits.formal_updates
        or recipe is None
    ):
        raise ValueError("Stair bridge is a distinct offline supervision contract")
    views = {t.observation_adapter: t for t in recipe.teachers}
    if (
        len(recipe.teachers) != 2
        or set(views) != set(TEACHER_VIEWS)
        or any(t.conditions or t.observation_domain or t.action_adapter for t in views.values())
        or not all(t.qualified for t in views.values())
    ):
        raise ValueError("Stair bridge requires one visible-only Teacher per request value")
    stair, recovery = views[STAIR_VIEW], views[RECOVERY_VIEW]
    if (
        stair.inference.get("kind") != "tanh"
        or stair.inference.get("input_dim") != ACTOR_DIM
        or stair.inference["output_contract"].get("action_version") != ACTION
        or stair.labels != {"kind": "stair_handoff", "contract": stair.inference["output_contract"]}
        or recovery.inference.get("kind") != "recovery_physical"
        or recovery.inference["input_contract"].get("version") != RECOVERY_INPUT
        or recovery.labels != {"kind": "physical"}
        or recipe.student.get("kind") != KIND
        or recipe.student.get("input_dim") != job.model.actor_input
        or list(recipe.student.get("hidden_dims", ())) != list(job.model.actor_hidden_dims)
        or recipe.student["output_contract"]
        != student_output(recovery.inference["output_contract"], job.model.actor_hidden_dims)
        or recipe.student_labels != {"kind": "physical"}
        or recipe.objective is None
        or recipe.iteration is not None
        or recipe.initial_student is not None
        or any(p.operation not in ("label", "fit") for p in recipe.phases)
    ):
        raise ValueError("Stair bridge Teacher/Student physical label contracts differ")


def phase_columns(observation, columns):
    """Sampling labels are redundant, never a source of authority for the router."""
    phase = observation[:, ACTOR_DIM]
    if (
        phase.shape != columns.shape
        or not ((phase == 0) | (phase == 1)).all()
        or not (phase == columns).all()
    ):
        raise ValueError("Stair bridge sampling phase disagrees with the visible request")
