"""CPU behavior cloning of identified Motion boundary and measured Jump labels."""

import numpy as np
import torch

from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import FRAME_DIM, LEGS, encode_task

from . import relay, relay_history

LABELS = "precomputed_jump_relay_labels_v1"
HISTORY_LABELS = "precomputed_jump_relay_history_labels_v2"
LABEL_KINDS = (LABELS, HISTORY_LABELS)
LABEL_SPACE = {"kind": "jump_relay_preblend_mean_v1"}
ROLES = ("train", "development", "holdout")


def inference_spec(job):
    from native_stand.learning.inference import InferenceSpec

    return InferenceSpec(
        "tanh",
        job.model.actor_input,
        tuple(job.model.actor_hidden_dims),
        len(relay.CHANNELS),
        dict(version=job.model.interface, observation=job.as_run_record()["observation"]),
        relay.contract(job),
    )


def label_teachers(recipe):
    motion = recipe.teachers[0]
    if recipe.dataset["kind"] == HISTORY_LABELS:
        return [
            dict(
                name=motion.name,
                sha256=motion.sha256,
                inference=motion.inference,
                labels=motion.labels,
            )
        ]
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
    if relay.history_teacher(job):
        return _validate_history_job(job, recipe, rule)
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
    if relay.history_teacher(job):
        return _validate_history_labels(job, data, valid, roles)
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


def _validate_history_job(job, recipe, rule):
    from native_stand.artifacts.io import identified_digest

    critic_width = sum(width for _, width in relay.critic_fields(job))
    if (
        (job.task, job.algorithm, job.backend, job.runtime.device)
        != ("jump", "distillation", "cpu", "cpu")
        or (job.model.interface, job.model.actor_input, job.model.critic_input, job.action.version)
        != (
            relay_history.INTERFACE,
            relay_history.ACTOR_DIM,
            critic_width,
            relay_history.ACTION,
        )
        or vars(job.observation)
        != dict(
            frame_dim=22,
            actor_dim=115,
            critic_dim=critic_width,
            leg_input_scale_rad=1.5,
            wheel_input_scale_rad_s=100.0,
        )
        or (job.action.order, job.action.leg_scale_rad, job.action.wheel_scale_rad_s)
        != (relay.CHANNELS, relay.LEG_SCALE, relay.WHEEL_SCALE)
        or (job.control.height_command_m, job.control.policy_dt_s) != (relay.HEIGHT, 0.01)
        or rule.get("version") != relay.EXECUTION
        or type(rule.get("jump_ms")) is not int
        or not 550 <= rule["jump_ms"] <= relay.TEACHER_MAX_JUMP_MS
        or rule["jump_ms"] % relay.POLICY_MS
        or (relay.whole_height(job) and rule["jump_ms"] != 850)
        or job.initialization.mode != "scratch"
        or job.limits.formal_updates
        or job.limits.smoke_updates
        or recipe is None
        or recipe.dataset.get("kind") != HISTORY_LABELS
        or recipe.student_labels != LABEL_SPACE
        or len(recipe.teachers) != 1
        or recipe.objective is not None
        or recipe.loss is not None
    ):
        raise ValueError(
            "Jump history BC requires the explicit time115, physical target and zero PPO contract"
        )
    if identified_digest(recipe.student) != identified_digest(inference_spec(job).record()):
        raise ValueError("Jump history Student inference differs from the executing Actor")
    actor = recipe.teachers[0]
    spec = actor.inference
    output = spec["output_contract"]
    source = job.assets["jump_bindings"]["jump_history_label_teacher"]
    allowed = {
        (relay.INTERFACE, relay.ACTION): relay.ACTOR_DIM,
        (relay_history.INTERFACE, relay_history.ACTION): relay_history.ACTOR_DIM,
    }
    key = (spec["input_contract"]["version"], output["action_version"])
    student = relay.contract(job)
    shared = (
        "output_order_model",
        "leg_halfwidth_rad",
        "wheel_halfwidth_rad_s",
        "previous_source",
        "motion_actor_sha256",
        "motion_export_sha256",
        "physical_effort_caps_Nm",
        "equivalent_exec",
    )
    if (
        (actor.path, actor.sha256) != (source["path"], source["sha256"])
        or not actor.qualified
        or spec["kind"] != "tanh"
        or spec["input_dim"] != allowed.get(key)
        or spec["output_dim"] != 6
        or actor.labels != LABEL_SPACE
        or any(output[k] != student[k] for k in shared)
        or output["schedule"]["jump_ms"] != rule["jump_ms"]
    ):
        raise ValueError("Jump history labels must identify a qualified same-timing relay Teacher")
    if relay.whole_height(job) and (
        key != (relay_history.INTERFACE, relay_history.ACTION)
        or identified_digest(output) != identified_digest(student)
    ):
        raise ValueError("Whole-height Jump labels require the identical deployed relay contract")
    sources = [s["name"] for s in recipe.dataset.get("label_sources", ())]
    if len(sources) != len(set(sources)) or not {"physical_evidence", "causal_trace"} <= set(
        sources
    ):
        raise ValueError("Jump history BC needs the identified physical trace and evidence")


def _validate_history_labels(job, data, valid, roles):
    from native_stand.artifacts.io import identified_digest
    from native_stand.learning.distillation.loop import check_label_provenance
    from native_stand.learning.distillation.splits import EpisodeSplit

    recipe = job.supervision
    expected = label_teachers(recipe)
    meta = check_label_provenance(data, recipe.teachers[0].sha256, job, "dataset")
    x, y, owner = data["states"], data["teacher_actions"], data.get("teacher_owner")
    n = len(x)
    if (
        x.shape != (n, relay_history.ACTOR_DIM)
        or y.shape != (n, 6)
        or valid.shape != (n,)
        or valid.dtype != np.bool_
        or not valid.all()
        or roles.shape != (n,)
        or set(roles) != set(ROLES)
        or not (np.isfinite(x).all() and np.isfinite(y).all() and (np.abs(y) <= 1.0).all())
        or owner is None
        or owner.shape != (n,)
        or owner.dtype.kind not in "iu"
        or (owner != 0).any()
        or meta["input_version"] != relay_history.INTERFACE
        or meta.get("label_space") != LABEL_SPACE
        or meta.get("teacher_set") != identified_digest(expected)
        or identified_digest(meta.get("teachers")) != identified_digest(expected)
    ):
        raise ValueError("Jump history labels, observations or Teacher identity differ")
    episode = np.asarray(data["episodes"])
    EpisodeSplit(*(tuple(set(episode[roles == role])) for role in ROLES))
    ms = np.rint(1000 * x[:, -2]).astype(np.int64)
    jump = job.assets["jump_relay"]["jump_ms"]
    steps = jump // relay.POLICY_MS
    eids, counts = np.unique(episode, return_counts=True)
    cmd = x[:, -5:-2] * np.asarray([4.0, 4.0, 0.5])
    if (
        (ms < 0).any()
        or (ms >= jump).any()
        or (ms % relay.POLICY_MS).any()
        or not np.allclose(x[:, -2], ms * 0.001, atol=1e-6, rtol=0)
        or not np.allclose(x[:, -1], ms / jump, atol=1e-6, rtol=0)
        or len(np.unique(np.column_stack((episode, ms)), axis=0)) != n
        or not (counts == steps).all()
        or not len(eids)
        or not ((cmd[:, 0] >= 0) & (cmd[:, 0] <= 2.0) & (np.abs(cmd[:, 1]) <= 0.30 + 1e-6)).all()
        or not np.allclose(cmd[:, 2], relay.HEIGHT, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "Jump history BC needs complete, distinct relay trajectories and causal timers"
        )
    order = np.lexsort((ms, episode))
    before, after = order[:-1], order[1:]
    adjacent = episode[before] == episode[after]
    width = relay_history.FRAMES * FRAME_DIM
    if not np.array_equal(
        x[before[adjacent], FRAME_DIM:width], x[after[adjacent], : width - FRAME_DIM]
    ):
        raise ValueError(
            "Jump history labels need overlapping, chronologically ordered sensor frames"
        )
