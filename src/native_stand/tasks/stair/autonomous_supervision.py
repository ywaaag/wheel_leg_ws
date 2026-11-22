"""Input, provenance and Teacher eligibility for the single Stair Actor."""

import torch

from . import bridge_supervision as bridge
from .observations import ACTOR_FIELDS
from .spec import ACTION, ACTOR_DIM, CHANNELS, FRAME_DIM, INTERFACE, STAIR_SECONDS

INPUT = "stair_causal49_v1"
OUTPUT = "stair_autonomous_recovery_cubic_v1"
COMPOSED_OUTPUT = "stair_autonomous_dual_prior_cubic_v2"
KIND = "stair_autonomous_physical"
STAIR_VIEW = "stair49_to_stair25_v1"
RECOVERY_VIEW = "stair49_to_recovery31_v1"
TEACHER_VIEWS = (STAIR_VIEW, RECOVERY_VIEW)
LAGS = (8, 24)
SENSOR_COLUMNS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15)
DIM = ACTOR_DIM + len(LAGS) * len(SENSOR_COLUMNS)
PRIOR_TAPER = (0.55, 1.15)
SETTLE_TAPER = (1.72, 1.89)
COMPOSED_TAPER = (1.98, 2.02)
TAIL_CORRECTION = 0.018
ADMISSION_CONDITIONS = ("stair_supported", "stair_whole_over")


def student_input():
    return dict(
        version=INPUT,
        fields=[dict(name=n, width=d) for n, d in ACTOR_FIELDS],
        sensor_columns=list(SENSOR_COLUMNS),
        history_lag_ticks=list(LAGS),
        period_s=0.01,
        history_seed="repeat_first_Stair_owned_observation",
        leg_q_and_previous_scale_rad=1.5,
        wheel_previous_scale_rad_s=100.0,
    )


class History:
    """Causal observed frames. Motion may still own a subset of the batch."""

    def __init__(self, example):
        n = len(example)
        self.cursor = 0
        self.steps = torch.zeros(n, dtype=torch.long, device=example.device)
        self.columns = torch.tensor(SENSOR_COLUMNS, device=example.device)
        self.first = example.new_zeros(n, len(SENSOR_COLUMNS))
        self.ring = example.new_zeros(max(LAGS) + 1, n, len(SENSOR_COLUMNS))

    def observe(self, current, owned):
        compact = current.index_select(-1, self.columns)
        start = owned & (self.steps == 0)
        self.first.copy_(torch.where(start[:, None], compact, self.first))
        self.ring[self.cursor].copy_(compact)
        previous = [
            torch.where(
                ((self.steps >= lag) & owned)[:, None],
                self.ring[(self.cursor - lag) % len(self.ring)],
                torch.where(owned[:, None], self.first, compact),
            )
            for lag in LAGS
        ]
        self.cursor = (self.cursor + 1) % len(self.ring)
        self.steps.copy_(torch.where(owned, self.steps + 1, 0))
        return torch.cat((current, *previous), dim=-1)


def local_age(observation):
    return observation[:, 22] * STAIR_SECONDS


def _settled(sample):
    return (
        (sample[:, :3].abs().amax(-1) <= 0.05)
        & (sample[:, 3].abs() <= 0.14)
        & (sample[:, 4] <= -0.77)
        & (sample[:, 5] >= -0.64)
        & (sample[:, 5] <= -0.35)
        & (sample[:, 6] >= 0.23)
        & (sample[:, 8] <= -0.23)
    )


def recovery_due(observation):
    """Label routing only; geometry may reject, but may not choose a Teacher."""
    age = local_age(observation)
    s80 = _settled(observation[:, ACTOR_DIM : ACTOR_DIM + len(SENSOR_COLUMNS)])
    s240 = _settled(observation[:, ACTOR_DIM + len(SENSOR_COLUMNS) :])
    now = _settled(observation[:, : len(SENSOR_COLUMNS)])
    return (age >= 1.44) | ((age >= 1.20) & ((now & s80) | s240))


def sampling_phase(observation):
    age = local_age(observation)
    return torch.where(
        recovery_due(observation),
        torch.where(age < 1.72, 3, 4),
        torch.where(age < 0.12, 0, torch.where(age < 0.40, 1, 2)),
    )


def phase_columns(observation, columns):
    if not torch.equal(sampling_phase(torch.as_tensor(observation)), torch.as_tensor(columns)):
        raise ValueError("Stair sampling bands differ from the causal Actor observables")


def require_late_admission(behavior_valid, conditions):
    for key in ADMISSION_CONDITIONS:
        x = torch.as_tensor(conditions[key])
        if not bool(((x == 0) | (x == 1)).all()):
            raise ValueError("Stair geometry admission requires recorded binary evidence")
    late = torch.as_tensor(conditions["recovery_phase"]) >= 3
    support, over = [torch.as_tensor(conditions[key]).bool() for key in ADMISSION_CONDITIONS]
    if bool((torch.as_tensor(behavior_valid).bool() & late & ~(support & over)).any()):
        raise ValueError("Stair Recovery Teacher cannot label unsupported or pre-edge states")


def teacher_mask(observation, view):
    if observation.shape != (len(observation), DIM):
        raise ValueError("Autonomous Stair requires all 49 causal columns")
    return recovery_due(observation) == (view == RECOVERY_VIEW)


def teacher_observation(observation, view):
    return bridge.teacher_observation(
        observation, bridge.RECOVERY_VIEW if view == RECOVERY_VIEW else bridge.STAIR_VIEW
    )


def student_output(
    recovery,
    prior,
    prior_dimensions,
    prior_sha256,
    hidden_dims,
    *,
    taper=PRIOR_TAPER,
    recovery_sha256=None,
):
    result = bridge.student_output(recovery, hidden_dims)
    result.pop("request_transition_blend_s")
    if (
        prior.get("action_version") != ACTION
        or any(abs(c) >= 1.35 for c in result["center_rad"])
        or prior.get("input_version") != INTERFACE
        or len(prior_sha256) != 64
        or len(prior_dimensions) < 3
        or prior_dimensions[0] != ACTOR_DIM
        or prior_dimensions[-1] != 6
        or tuple(taper)
        not in ((COMPOSED_TAPER,) if recovery_sha256 else (PRIOR_TAPER, SETTLE_TAPER))
    ):
        raise ValueError("Autonomous Student needs a bound 25D/050 Stair initialization")
    result.update(
        action_version=OUTPUT,
        input_version=INPUT,
        actor_dimensions=[DIM, *hidden_dims, 6],
        decoder="recovery_cubic_with_continuous_residual_about_stair_prior_v1",
        prior=dict(sha256=prior_sha256, dimensions=list(prior_dimensions), output_contract=prior),
        correction_envelope_s=list(taper),
    )
    if recovery_sha256:
        if (
            len(recovery_sha256) != 64
            or recovery["actor_dimensions"][0] != 31
            or recovery["actor_dimensions"][-1] != 6
        ):
            raise ValueError("Autonomous Stair requires a bound Recovery31 source")
        result.update(
            action_version=COMPOSED_OUTPUT,
            decoder="continuous_physical_blend_of_embedded_priors_v2",
            recovery_prior=dict(sha256=recovery_sha256, dimensions=recovery["actor_dimensions"]),
            max_cubic_coordinate_correction=TAIL_CORRECTION,
        )
    return result


def validate_inference(spec):
    o = spec.output_contract
    p = o["prior"]
    if (
        (spec.input_dim, spec.output_dim) != (DIM, 6)
        or spec.input_contract != student_input()
        or o
        != student_output(
            {
                **o,
                "action_version": bridge.RECOVERY_OUTPUT,
                "actor_dimensions": o.get("recovery_prior", {}).get("dimensions", []),
            },
            p["output_contract"],
            p["dimensions"],
            p["sha256"],
            spec.hidden_dims,
            taper=o["correction_envelope_s"],
            recovery_sha256=o.get("recovery_prior", {}).get("sha256"),
        )
    ):
        raise ValueError("Autonomous Stair inference contract differs")


def validate_job(job):
    recipe = job.supervision
    if (
        (job.algorithm, job.backend) != ("distillation", "cpu")
        or job.model.interface != INPUT
        or job.action.version not in (OUTPUT, COMPOSED_OUTPUT)
        or job.model.action_version != job.action.version
        or (job.model.actor_input, job.action.dim) != (DIM, 6)
        or job.observation.frame_dim != FRAME_DIM
        or (job.observation.leg_input_scale_rad, job.observation.wheel_input_scale_rad_s)
        != (1.5, 100.0)
        or job.action.order != CHANNELS
        or (job.action.leg_scale_rad, job.action.wheel_scale_rad_s) != (0.15, 100.0)
        or (job.limits.smoke_updates, job.limits.formal_updates) != (0, 0)
        or job.initialization.mode != "scratch"
        or recipe is None
        or recipe.initial_student is None
        or recipe.iteration is not None
        or recipe.student_labels != {"kind": "physical"}
        or recipe.objective is None
        or any(p.operation not in ("label", "fit") for p in recipe.phases)
    ):
        raise ValueError("Autonomous Stair uses the shared offline label and fit lifecycle")
    views = {t.observation_adapter: t for t in recipe.teachers}
    if (
        len(recipe.teachers) != 2
        or set(views) != set(TEACHER_VIEWS)
        or any(
            t.conditions or t.observation_domain or t.action_adapter or not t.qualified
            for t in recipe.teachers
        )
    ):
        raise ValueError("Exactly two autonomous Stair label sources required")
    stair, recovery = views[STAIR_VIEW], views[RECOVERY_VIEW]
    sd = stair.inference
    rd = recovery.inference
    if (
        (sd.get("kind"), sd.get("input_dim"), sd.get("output_dim")) != ("tanh", ACTOR_DIM, 6)
        or stair.labels != {"kind": "stair_handoff", "contract": sd["output_contract"]}
        or rd.get("kind") != "recovery_physical"
        or rd["input_contract"].get("version") != bridge.RECOVERY_INPUT
        or recovery.labels != {"kind": "physical"}
        or recipe.student.get("kind") != KIND
        or recipe.student["output_contract"]["action_version"] != job.action.version
        or list(recipe.student.get("hidden_dims", ())) != list(job.model.actor_hidden_dims)
        or recipe.student["output_contract"]
        != student_output(
            rd["output_contract"],
            sd["output_contract"],
            [sd["input_dim"], *sd["hidden_dims"], sd["output_dim"]],
            stair.sha256,
            job.model.actor_hidden_dims,
            taper=recipe.student["output_contract"]["correction_envelope_s"],
            recovery_sha256=recovery.sha256 if job.action.version == COMPOSED_OUTPUT else None,
        )
    ):
        raise ValueError("Autonomous Stair Teacher views or physical contracts differ")
