"""Load a same-contract Actor mean into a fresh PPO learner for the timed relay."""

import math
from pathlib import Path

from native_stand.learning.inference import InferenceSpec, from_source
from native_stand.tasks.jump import relay, relay_history
from native_stand.tasks.motion.encoding import FRAME_DIM

from . import assembly


def widen_time33_teacher(teacher, student):
    """Embed a 33D mean in the latest history frame and preserve extra capacity."""
    import torch
    from torch.nn import Linear

    before = [layer for layer in teacher.mlp if isinstance(layer, Linear)]
    after = [layer for layer in student.mlp if isinstance(layer, Linear)]
    if (
        (teacher.input_dim, student.input_dim, teacher.output_dim, student.output_dim)
        != (relay.ACTOR_DIM, relay_history.ACTOR_DIM, 6, 6)
        or len(before) != len(after)
        or any(a.out_features < b.out_features for b, a in zip(before, after, strict=True))
    ):
        raise ValueError("The Jump history seed needs a compatible widened ELU Actor")
    offset = (relay_history.FRAMES - 1) * FRAME_DIM
    with torch.no_grad():
        first, widened = before[0], after[0]
        size = first.out_features
        widened.weight[:size].zero_()
        widened.weight[:size, offset : offset + 25].copy_(first.weight[:, :25])
        widened.weight[:size, -2:].copy_(first.weight[:, -2:])
        # Legacy encode_task used the constant Motion and NONE one-hot values.
        widened.bias[:size].copy_(first.bias + first.weight[:, 25] + first.weight[:, 28])
        for old, new in zip(before[1:], after[1:], strict=True):
            size = old.out_features
            new.weight[:size].zero_()
            new.weight[:size, : old.in_features].copy_(old.weight)
            new.bias[:size].copy_(old.bias)
    return student


def setup_exploration(ppo, job, level):
    """Use a reproducible per-course physical std; change only between PPO batches."""
    import torch

    from .networks import exploration_std

    schedule = (
        relay.ROBUST_EXPLORATION
        if relay.robust(job)
        else relay.WHOLE_EXPLORATION
        if relay.whole_height(job)
        else relay.HEIGHT_EXPLORATION
        if relay.height_course(job)
        else relay.TEACHER_EXPLORATION
    )
    leg, wheel = schedule[level]
    std = exploration_std(
        job.action.order,
        leg_rad=leg,
        wheel_rad_s=wheel,
        leg_output_rad=job.action.leg_scale_rad,
        wheel_output_rad_s=job.action.wheel_scale_rad_s,
    )
    with torch.no_grad():
        ppo.actor.log_std.copy_(std.to(ppo.actor.log_std).log())
    return leg, wheel, ppo.optimizer.param_groups[0]["lr"]


def adjust_actor_rate(ppo, job, kl):
    """React to measured drift; the updated rate lives inside saved Adam."""
    group = ppo.optimizer.param_groups[0]
    rate = group["lr"]
    base, goal = job.ppo.learning_rate, job.ppo.kl_limit
    if not math.isfinite(kl) or kl > goal:
        rate *= 0.8
    elif kl < goal / 3:
        rate *= 1.05
    rate = min(1.5 * base, max(0.25 * base, rate))
    group["lr"] = rate
    ppo.learning_rate = rate
    return rate


def bootstrap_actor(job, source):
    init = job.initialization
    if (
        init.mode != "actor_only"
        or not relay.tuck_course(job)
        or source.sha256 != init.sha256
        or Path(source.path).resolve() != init.checkpoint.resolve()
    ):
        raise ValueError("Jump relay needs its declared Actor source")
    payload = source.payload
    whole = relay.whole_height(job)
    robust = relay.robust(job)
    high = relay.height_course(job) or whole
    contract = relay.contract(job)
    observation = dict(job.as_run_record()["observation"])
    old_clock = 850 if robust else 800 if whole else 700
    if high:
        from native_stand.artifacts.checkpoint import FULL_STATE_KEYS, SCHEMA_VERSION

        update = payload.get("update")
        runtime = payload.get("runtime_state", {})
        before_updates = (1100,) if robust else (400,) if whole else (400, 500)
        before_critic = (
            relay.WHOLE_CRITIC if robust else relay.HEIGHT_CRITIC if whole else relay.TEACHER_CRITIC
        )
        before_course = (
            relay.WHOLE_COURSE if robust else relay.HEIGHT_COURSE if whole else relay.TEACHER_COURSE
        )
        if (
            payload.get("schema_version") != SCHEMA_VERSION
            or not set(FULL_STATE_KEYS) <= payload.keys()
            or update not in before_updates
            or payload["counters"].get("updates") != update
            or payload.get("critic_privileged_version") != before_critic
            or payload.get("action_version") != relay_history.ACTION
            or payload.get("interface_version") != relay_history.INTERFACE
            or runtime.get("version") != relay.EXECUTION
            or runtime.get("course", {}).get("version") != before_course
            or payload.get("output_contract") is None
        ):
            need = "v8 full u1100" if robust else "v7 full u400" if whole else "v6 full u400/u500"
            raise ValueError(f"Jump needs an identified {need} checkpoint")
        observation["critic_dim"] = (
            relay.WHOLE_CRITIC_DIM
            if robust
            else relay.HEIGHT_CRITIC_DIM
            if whole
            else relay.TEACHER_CRITIC_DIM
        )
        schedule = contract["schedule"]
        schedule["jump_ms"] = old_clock
        if whole:
            original = payload["output_contract"]
            for k in ("motion_actor_sha256", "motion_export_sha256"):
                contract[k] = original[k]
            if robust:
                # Training-only fields changed; t and t/T, physical outputs
                # and the full Actor history contract are byte-for-byte v8.
                schedule["training_approach_ms"] = original["schedule"]["training_approach_ms"]
                schedule["training_reused_catch_ms"] = 750
            else:
                contract["training_form"]["quality_window"] = relay.LEGACY_FORM_WINDOW
            schedule["training_reused_catch_stable_ms"] = original["schedule"][
                "training_reused_catch_stable_ms"
            ]
        else:
            del schedule["training_reused_catch_ms"], schedule["training_reused_catch_stable_ms"]
    elif {
        "critic",
        "optimizer",
        "training_rng",
        "rng",
        "CUDA_rng",
        "runtime_state",
        "execution_state",
    } & payload.keys() or payload.get("inference_spec") is None:
        raise ValueError("Jump relay bootstrap must contain only the declared inference Actor")
    # Historical BC serialized critic_dim inside the observation record even
    # though the Actor does not read it. All actual Actor semantics still match.
    if not relay.history_teacher(job):
        observation["critic_dim"] = relay.CRITIC_DIM
    expected = InferenceSpec(
        "tanh",
        job.model.actor_input,
        job.model.actor_hidden_dims,
        job.action.dim,
        dict(version=job.model.interface, observation=observation),
        contract,
    )
    loaded = from_source(source, expected)
    if high and not robust:
        import torch

        # Re-express the old t/T column in the new units. With the same
        # elapsed time and sensed history, the initial mean is unchanged.
        with torch.no_grad():
            loaded.actor.mlp[0].weight[:, -1].mul_(job.assets["jump_relay"]["jump_ms"] / old_clock)
    if any(not value.isfinite().all() for value in loaded.actor.state_dict().values()):
        raise ValueError("Nonfinite Jump relay bootstrap Actor")
    return loaded.actor


def build_policy(job, observations, *, device="cpu", source=None):
    actor = assembly.build_actor(job)
    if job.initialization.mode == "actor_only":
        if source is None:
            raise ValueError("Missing declared Jump relay Actor")
        if (
            "optimizer" not in source.payload
            or source.path == job.initialization.checkpoint.resolve()
        ):
            # Same-run full resume is verified and restored by the common engine.
            # A fresh fit only copies the MLP, keeping the declared PPO std.
            actor.mlp.load_state_dict(bootstrap_actor(job, source).mlp.state_dict(), strict=True)
    result = assembly.assemble_ppo(
        actor, assembly.build_critic(job), observations, job, device=device
    )
    return dict(
        ppo=result,
        observation_keys=dict(
            actor=assembly.ACTOR_KEY, critic=assembly.CRITIC_KEY, action_valid=assembly.CONTROL_KEY
        ),
        action_valid_key=assembly.CONTROL_KEY,
    )
