"""CPU behavior cloning of identified Motion boundary and measured Jump labels."""

import numpy as np
import torch

from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import LEGS, encode_task

from . import relay

LABELS = "precomputed_jump_relay_labels_v1"
LABEL_SPACE = {"kind": "jump_relay_preblend_mean_v1"}
ROLES = ("train", "development", "holdout")


def inference_spec(job):
    from native_stand.learning.inference import InferenceSpec

    return InferenceSpec(
        "tanh",
        relay.ACTOR_DIM,
        tuple(job.model.actor_hidden_dims),
        len(relay.CHANNELS),
        dict(version=relay.INTERFACE, observation=job.as_run_record()["observation"]),
        relay.contract(job),
    )


def label_teachers(recipe):
    motion = recipe.teachers[0]
    return [
        dict(
            name=motion.name, sha256=motion.sha256, inference=motion.inference, labels=motion.labels
        ),
        dict(name="relay_reference", artifact_sources=recipe.dataset["label_sources"]),
    ]


def validate_job(job):
    from native_stand.artifacts.io import identified_digest

    recipe = job.supervision
    rule = job.assets.get("jump_relay", {})
    if (
        (job.task, job.algorithm, job.backend, job.runtime.device)
        != ("jump", "distillation", "cpu", "cpu")
        or job.initialization.mode != "scratch"
        or job.limits.formal_updates
        or job.limits.smoke_updates
        or job.model.interface != relay.INTERFACE
        or job.model.action_version != relay.ACTION
        or job.model.actor_input != relay.ACTOR_DIM
        or vars(job.observation)
        != dict(
            frame_dim=22,
            actor_dim=relay.ACTOR_DIM,
            critic_dim=relay.CRITIC_DIM,
            leg_input_scale_rad=1.5,
            wheel_input_scale_rad_s=100.0,
        )
        or job.action.order != relay.CHANNELS
        or (job.action.version, job.action.leg_scale_rad, job.action.wheel_scale_rad_s)
        != (relay.ACTION, relay.LEG_SCALE, relay.WHEEL_SCALE)
        or (job.control.height_command_m, job.control.policy_dt_s) != (relay.HEIGHT, 0.01)
        or rule.get("version") != relay.EXECUTION
        or type(rule.get("jump_ms")) is not int
        or not 550 <= rule["jump_ms"] <= 750
        or rule["jump_ms"] % relay.POLICY_MS
        or recipe is None
        or recipe.dataset.get("kind") != LABELS
        or recipe.student_labels != LABEL_SPACE
        or recipe.objective is not None
        or recipe.loss is not None
        or len(recipe.teachers) != 1
    ):
        raise ValueError("Jump relay BC requires the time33 contract and bounded CPU labels")
    if identified_digest(recipe.student) != identified_digest(inference_spec(job).record()):
        raise ValueError("Jump relay supervisor and evaluation Actor contracts differ")
    sources = recipe.dataset.get("label_sources", ())
    names = [s["name"] for s in sources]
    if len(set(names)) != len(names) or not {"reference_script", "physical_evidence"} <= set(names):
        raise ValueError("Jump relay reference must bind its behavior and measured evidence")
    actor = recipe.teachers[0]
    motion = job.assets["jump_bindings"]["motion_actor"]
    output = actor.inference["output_contract"]
    if (
        (actor.path, actor.sha256) != (motion["path"], motion["sha256"])
        or not actor.qualified
        or actor.inference["kind"] != "tanh"
        or (actor.inference["input_dim"], actor.inference["output_dim"]) != (31, 6)
        or actor.inference["input_contract"]["version"] != "multiskill_mcu_v2"
        or output["action_version"] != "motion_multiheight020_support_center_050_80_v1"
        or actor.labels != dict(kind="motion_contract", contract=output)
    ):
        raise ValueError("Jump relay BC boundary Teacher must match the bound Motion050 Actor")


def validate_label_batch(job, data, valid, roles):
    """Reject mismatched timers, targets, leakage across splits and ambiguous routing."""
    from native_stand.artifacts.io import identified_digest
    from native_stand.learning.distillation.loop import check_label_provenance
    from native_stand.learning.distillation.splits import EpisodeSplit

    validate_job(job)
    recipe = job.supervision
    teacher = recipe.teachers[0]
    expected = label_teachers(recipe)
    meta = check_label_provenance(data, teacher.sha256, job, "dataset")
    x, y, owner = data["states"], data["teacher_actions"], data.get("teacher_owner")
    n = len(x)
    if (
        x.shape != (n, relay.ACTOR_DIM)
        or y is None
        or y.shape != (n, job.action.dim)
        or valid.shape != (n,)
        or valid.dtype != np.bool_
        or not valid.all()
        or roles.shape != (n,)
        or set(roles) != set(ROLES)
        or not (np.isfinite(x).all() and np.isfinite(y).all())
        or not (np.abs(y) < 1).all()
        or meta["input_version"] != relay.INTERFACE
        or meta.get("label_space") != LABEL_SPACE
        or meta.get("teacher_set") != identified_digest(expected)
        or identified_digest(meta.get("teachers")) != identified_digest(expected)
        or owner is None
        or owner.shape != (n,)
        or owner.dtype.kind not in "iu"
    ):
        raise ValueError("Jump relay labels or source identities differ")
    ms = np.rint(x[:, -2] * 1000).astype(np.int64)
    jump_ms = job.assets["jump_relay"]["jump_ms"]
    episode = np.asarray(data["episodes"])
    EpisodeSplit(*(tuple(set(episode[roles == role])) for role in ROLES))
    if (
        any(set(owner[roles == role]) != {0, 1} for role in ROLES)
        or not np.array_equal(owner, (ms > 0).astype(owner.dtype))
        or (ms < 0).any()
        or (ms >= jump_ms).any()
        or (ms % relay.POLICY_MS).any()
        or not np.allclose(x[:, -2], ms * 0.001, atol=1e-6, rtol=0)
        or not np.allclose(x[:, -1], ms / jump_ms, atol=1e-6, rtol=0)
        or len(np.unique(np.column_stack((episode, ms)), axis=0)) != n
    ):
        raise ValueError("Jump relay label owner must follow the observable 10ms timer")
    state, raw = torch.from_numpy(x), torch.from_numpy(y)
    cmd = state[:, 22:25] * state.new_tensor([4.0, 4.0, 0.5])
    if (
        not bool(((cmd[:, 0] >= 0.0) & (cmd[:, 0] <= 2.0)).all())
        or not bool((cmd[:, 1] == 0).all())
        or not bool(torch.isclose(cmd[:, 2], state.new_tensor(relay.HEIGHT)).all())
        or not torch.equal(state[:, 25:31], encode_task(cmd)[:, 3:])
    ):
        raise ValueError("Jump relay supervised observation commands differ")
    center = ActionDecoder.from_contract(teacher.inference["output_contract"]).center
    base = relay.jump_reference(center.centers(cmd[:, 2]), cmd[:, 0])
    scale, cap = relay.jump_action_bounds(base)
    targets = relay.jump_target(raw, base, scale, cap)
    if not torch.allclose(base + raw * scale, targets, atol=2e-6, rtol=0) or bool(
        (targets[:, LEGS].abs() > 1.5 + 2e-6).any()
    ):
        raise ValueError("Jump relay labels exceed the physical target envelope")
