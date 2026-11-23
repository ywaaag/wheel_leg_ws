"""Single-task, clock-free Actor contract for a 20 cm Stair and 0.25 m finish."""

from math import isfinite

import torch

from native_stand.tasks.motion.encoding import ACTOR_DIM as MCU_DIM
from native_stand.tasks.motion.encoding import INPUT_VERSION as MCU_INPUT
from native_stand.tasks.motion.encoding import encode_task

from .spec import ATOMIC_ACTION, ATOMIC_STAND_HEIGHT, CHANNELS, FRAME_DIM

INPUT = "stair_mcu31_goal025_v1"
KIND = "stair_atomic_physical"
LABELS = "precomputed_physical_labels_v1"
DIM = MCU_DIM


def input_contract():
    return dict(
        version=INPUT,
        frame_encoding=MCU_INPUT,
        fields=[
            dict(name="v4_motion22_proprio_with_adopted_previous", width=FRAME_DIM),
            dict(name="vx_yaw_height_mcu_commands", width=3),
            dict(name="mcu_skill_and_jump_onehots", width=6),
        ],
        period_s=0.01,
        history_lag_ticks=[],
        stand_command=[0.0, 0.0, ATOMIC_STAND_HEIGHT],
        height_reference="body root above tread",
        skill="Recovery",
        jump="NONE",
        leg_q_and_previous_scale_rad=1.5,
        wheel_previous_scale_rad_s=100.0,
    )


def task_vector(like):
    """A constant 9D MCU context throughout ownership; no inner stage bit."""
    return encode_task(
        like.new_tensor([0.0, 0.0, ATOMIC_STAND_HEIGHT]), skill="Recovery", jump="NONE"
    )


def actor_input(proprio, task):
    """Use the existing validated frame and MCU column ordering without a new host sync."""
    return torch.cat((proprio[:, :FRAME_DIM], task.expand(len(proprio), -1)), dim=-1)


def output_contract(center_rad):
    center = [float(x) for x in center_rad]
    if len(center) != 4 or any(not isfinite(x) or abs(x) >= 1.35 for x in center):
        raise ValueError("Stair requires four finite low-stance centers inside cubic reach")
    return dict(
        action_version=ATOMIC_ACTION,
        input_version=INPUT,
        stand_height_command_m=ATOMIC_STAND_HEIGHT,
        height_reference="body root above tread",
        decoder="recovery_centered_cubic_v1",
        center_rad=center,
        center_slope_rad=0.15,
        leg_lower_rad=[-1.5] * 4,
        leg_upper_rad=[1.5] * 4,
        wheel_scale_rad_s=100.0,
        output_order_model=list(CHANNELS),
        raw_action="physical Gaussian before execution protection",
        previous="actual_adopted_physical_target",
    )


def validate_inference(spec):
    if (
        (spec.input_dim, spec.output_dim) != (DIM, 6)
        or spec.input_contract != input_contract()
        or spec.output_contract != output_contract(spec.output_contract["center_rad"])
    ):
        raise ValueError("Atomic Stair input or output contract differs")


def validate_job(job):
    from native_stand.learning.inference import InferenceSpec

    fit = job.supervision
    replay = job.assets.get("stair_distillation")
    if (
        (job.task, job.algorithm, job.backend) != ("stair", "distillation", "cpu")
        or job.runtime.device != "cpu"
        or job.initialization.mode != "scratch"
        or job.limits.smoke_updates
        or job.limits.formal_updates
        or job.model.interface != INPUT
        or job.model.action_version != ATOMIC_ACTION
        or job.model.actor_input != DIM
        or job.observation.actor_dim != DIM
        or job.observation.frame_dim != FRAME_DIM
        or (job.observation.leg_input_scale_rad, job.observation.wheel_input_scale_rad_s)
        != (1.5, 100.0)
        or job.action.order != CHANNELS
        or (job.action.leg_scale_rad, job.action.wheel_scale_rad_s) != (0.15, 100.0)
        or job.control.height_command_m != ATOMIC_STAND_HEIGHT
        or fit is None
        or ((replay is None) != (fit.dataset.get("kind") == LABELS))
        or fit.student.get("kind") != KIND
        or fit.student_labels != {"kind": "physical"}
        or tuple(fit.student["hidden_dims"]) != job.model.actor_hidden_dims
        or fit.objective is None
    ):
        raise ValueError("Atomic Stair fit requires SHA-bound physical labels, without online PPO")
    student = InferenceSpec.from_record(fit.student)
    if replay is not None:
        if len(fit.teachers) != 1 or not fit.teachers[0].qualified:
            raise ValueError("Stair replay supervision requires exactly one qualified Teacher")
        teacher = fit.teachers[0]
        source = InferenceSpec.from_record(teacher.inference)
        if (
            source.kind != KIND
            or source.input_contract != student.input_contract
            or source.output_contract != student.output_contract
            or teacher.labels != {"kind": "physical"}
            or teacher.conditions
            or teacher.observation_adapter is not None
            or teacher.action_adapter is not None
        ):
            raise ValueError("Stair Teacher and Student must use the same atomic physical contract")


def label_teachers(teachers):
    """Ordered physical-label sources; the owner column indexes this table."""
    return [
        dict(name=t.name, sha256=t.sha256, inference=t.inference, label_transform=t.labels)
        for t in teachers
    ]


def validate_label_batch(job, data, valid, roles):
    """Check fixed splits, physical targets, and per-row source identity before fitting."""
    import numpy as np

    from native_stand.artifacts.io import identified_digest
    from native_stand.learning.distillation.loop import check_label_provenance
    from native_stand.learning.distillation.splits import EpisodeSplit

    fit = job.supervision
    validate_job(job)
    label_meta = check_label_provenance(data, fit.teachers[0].sha256, job, "dataset")
    n = len(data["states"])
    x, y = data["states"], data["teacher_actions"]
    if (
        label_meta["input_version"] != INPUT
        or x.shape != (n, DIM)
        or y is None
        or y.shape != (n, len(CHANNELS))
        or valid.shape != (n,)
        or valid.dtype != np.bool_
        or roles.shape != (n,)
        or set(roles) != {"train", "development", "holdout"}
        or not (np.isfinite(x).all() and np.isfinite(y).all())
        or not (x[:, FRAME_DIM:] == task_vector(torch.from_numpy(x)).numpy()).all()
        or (np.abs(y) > [1.5, 1.5, 100.0, 1.5, 1.5, 100.0]).any()
        or data["phases"] is None
        or data["phases"].shape != (n,)
        or any(str(k) not in fit.objective["phase_weights"] for k in set(data["phases"]))
    ):
        raise ValueError("Atomic Stair supervised physical labels or command differ")
    owner = data.get("teacher_owner")
    if "teachers" in label_meta:
        records = label_teachers(fit.teachers)
        identity = identified_digest(records)
        if (
            identified_digest(label_meta["teachers"]) != identity
            or label_meta["teacher_set"] != identity
            or label_meta.get("label_space") != fit.student_labels
            or owner is None
            or owner.shape != (n,)
            or owner.dtype.kind not in "iu"
            or (owner[~valid] != -1).any()
            or (owner[valid] < 0).any()
            or (owner[valid] >= len(records)).any()
            or set(owner[valid & (roles == "train")]) != set(range(len(records)))
        ):
            raise ValueError("Atomic Stair label owner or ordered Teacher identity differs")
        # Recorded eligibility can reject a row, but the same visible frame
        # may never assign different Teachers to two admitted targets.
        _, keys, ids = np.unique(x[valid], axis=0, return_index=True, return_inverse=True)
        if (owner[valid][keys][ids] != owner[valid]).any():
            raise ValueError(
                "Atomic Stair Teacher route differs for identical visible observations"
            )
    elif len(fit.teachers) != 1 or owner is not None:
        raise ValueError("Atomic Stair needs one valid label owner per admitted row")
    episodes = np.asarray(data["episodes"])
    split = [tuple(set(episodes[roles == role])) for role in ("train", "development", "holdout")]
    EpisodeSplit(*split)
    if not all(np.any(valid & (roles == role)) for role in ("train", "development", "holdout")):
        raise ValueError("Atomic Stair needs usable rows from three independent splits")
