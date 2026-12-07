"""Formal Jump relay dispatch, frozen dependencies and the common PPO adapter."""

import math
from pathlib import Path
from time import monotonic

from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json
from native_stand.simulation.engine import GenericPPOAdapter, initialization_payload
from native_stand.tasks.jump import relay

REQUIRED = {
    "asset",
    "description",
    "spring_geometry",
    "mechanics",
    "V4",
    "execution_manifest",
    "execution_jump_response",
    "motion_actor",
    "motion_export",
    "motion_gate",
}


def validate_job(job):
    relay.build_task(job)
    refs = job.assets.get("jump_bindings", {})
    if job.assets.get("preparation_only") is True:
        if (
            job.limits.formal_updates
            or job.limits.smoke_updates
            or refs
            or job.initialization.mode != "scratch"
        ):
            raise ValueError("Prepared Jump relay config must have no allocation or bound files")
        return
    if not refs.keys() >= REQUIRED:
        raise ValueError(f"Missing relay bindings: {sorted(REQUIRED - refs.keys())}")
    whole = relay.whole_height(job)
    if whole and "motion_gate_evidence" not in refs:
        raise ValueError("Whole-height Jump requires the paired Motion gate evidence")
    for name, ref in refs.items():
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Jump relay dependency SHA differs: " + name)
    from .jump_backend import validate_execution_sources
    from .jump_isaac_scene import IMPACT_SOLVER, ORDERED_TENSOR_IO
    from .jump_mechanical_stops import verify_geometry

    validate_execution_sources(job)
    verify_geometry(job.assets)
    r = job.assets["jump_isaac"]
    grant = allocation(job)
    if relay.hardening(job):
        from .jump_relay_robust_binding import validate_hardening_source

        validate_hardening_source(job, grant, initialization_payload(job), learner_binding)
    else:
        validate_repaired_source(job, grant)
    if relay.tuck_course(job) and job.initialization.mode == "scratch":
        raise ValueError("Jump tuck training requires a same-contract Actor or a complete learner")
    if job.initialization.mode == "actor_only":
        from native_stand.artifacts.checkpoint import load_actor_source
        from native_stand.learning.ppo.jump_relay import bootstrap_actor

        source = load_actor_source(job.initialization.checkpoint)
        bootstrap_actor(job, source)
        if relay.height_course(job):
            validate_height_source(job, grant, source)
        elif relay.robust(job):
            from .jump_relay_robust_binding import validate_seed

            validate_seed(job, grant, source, learner_binding)
        elif whole:
            validate_whole_height_source(job, grant, source)
    if (
        job.assets.get("jump_ground") != "native_plane_v1"
        or job.assets.get("jump_wheel_collision") is not None
        or r.get("tensor_io") != ORDERED_TENSOR_IO
        or r.get("solver_profile") != IMPACT_SOLVER
        or not job.assets.get("jump_mechanical_stops")
        or job.evaluation.conditions
    ):
        raise ValueError("Jump relay requires gate-verified native Plane and hard-stops TGS scene")
    gate = read_json(refs["motion_gate"]["path"])
    export = read_json(refs["motion_export"]["path"])
    actor = refs["motion_actor"]["sha256"]
    formal = export["inference_spec"]
    exe = export["execution"]
    geometry = read_json(refs["description"]["path"])
    wheel_shapes = {
        s["body"]: s["radius"]
        for s in geometry["collision_shapes"]
        if s["kind"] == "Cylinder" and s["body"] in ("left_wheel", "right_wheel")
    }
    if (
        gate["actor_sha256"] != actor
        or export["files"]["actor.pt"] != actor
        or gate["export_manifest_sha256"] != refs["motion_export"]["sha256"]
        or gate["inference_spec"] != formal
        or gate["paired_V4_sha256"] != refs["V4"]["sha256"]
        or exe["control"]["effort_limits_nm"] != list(job.control.effort_limits_nm)
        or (formal["kind"], formal["input_dim"], formal["output_dim"]) != ("tanh", 31, 6)
        or formal["input_contract"]["version"] != "multiskill_mcu_v2"
        or formal["output_contract"]["action_version"]
        != "motion_multiheight020_support_center_050_80_v1"
        or (
            formal["output_contract"]["leg_halfwidth_rad"],
            formal["output_contract"]["wheel_halfwidth_rad_s"],
        )
        != (0.5, 80.0)
        or (
            formal["output_contract"]["input_leg_q_and_previous_scale_rad"],
            formal["output_contract"]["input_wheel_previous_scale_rad_s"],
        )
        != (1.5, 100.0)
        or formal["output_contract"]["center_formula"]["wheel_radius_m"] != relay.WHEEL_RADIUS_M
        or wheel_shapes.keys() != {"left_wheel", "right_wheel"}
        or any(
            not math.isclose(x, relay.WHEEL_RADIUS_M, rel_tol=0, abs_tol=1e-12)
            for x in wheel_shapes.values()
        )
    ):
        raise ValueError("Frozen Motion controller differs from the verified export/V4 contract")
    if relay.robust(job):
        from .jump_relay_robust_binding import validate_motion

        validate_motion(
            job,
            refs,
            gate,
            export,
            geometry,
            gate_seed_sha256=grant.get("qualification_seed_sha256")
            if relay.hardening(job)
            else None,
        )
    elif whole:
        evidence = read_json(refs["motion_gate_evidence"]["path"])
        if (
            gate.get("version") != "jump_relay_motion_paired_gate_v2"
            or gate.get("source_update") != 2900
            or gate.get("source_checkpoint_sha256") != export["source"]["sha256"]
            or gate.get("paired_evidence_sha256") != refs["motion_gate_evidence"]["sha256"]
            or gate.get("hardware_verified") is not False
            or formal["hidden_dims"] != [2048, 1024, 512]
            or exe["control"] != job.as_run_record()["control"]
            or evidence["status"] != "ZERO_PPO_MOTION_GATE_COMPLETED"
            or evidence["PPO_updates"] != 0
            or evidence["model"]["actor"]["sha256"] != actor
            or evidence["model"]["manifest"]["sha256"] != refs["motion_export"]["sha256"]
            or evidence["simulations"]["physical_solver"]
            != dict(
                type="TGS",
                positions=128,
                velocities=8,
                ground="native plane",
                mechanical_stops=True,
            )
            or not evidence["simulations"]["paired_DR_valid"]
            or evidence["simulations"]["relay_fault_count"] != 0
            or (len(geometry["bodies"]), len(geometry["collision_shapes"])) != (39, 40)
        ):
            raise ValueError("Jump v8 Motion selection or paired physical evidence differs")


def allocation(job):
    ref = job.assets["relay_authorization"]
    if ref != job.assets["jump_isaac"]["resource_policy"]["authorization"]:
        raise ValueError("Jump relay GPU and training authorizations must be the same record")
    if file_sha256(ref["path"]) != ref["sha256"]:
        raise ValueError("Jump relay authorization SHA differs")
    record = read_json(ref["path"])
    if (
        record["total_PPO_updates"] != job.limits.formal_updates
        or record["chain_wall_s"] != job.limits.chain_wall_s
        or job.limits.formal_updates < 1
        or job.limits.smoke_updates
        or job.limits.sample_limit is not None
        or record["legacy_not_a_resume_source"] is not True
    ):
        raise ValueError("Jump relay authorized run and budget differ")
    if "prior_allocation" in record:
        prior = record["prior_allocation"]
        state, budget = (_read_binding(prior[key]) for key in ("state", "budget"))
        remainder = prior["total_PPO_updates"] - prior["used_PPO_updates"]
        debit = record["total_PPO_updates"]
        if relay.hardening(job):
            parent = _read_binding(record["source_allocation"])
            carried = parent["retained_PPO_updates"]
            if (
                state["status"] != "COMPLETED"
                or state.get("failure") is not None
                or parent["run_id"] != prior["run_id"]
                or parent["total_PPO_updates"] != prior["total_PPO_updates"]
                or carried != parent["remaining_before_allocation"] - parent["total_PPO_updates"]
                or record["qualification_seed_sha256"] != parent["actor_initialization"]["sha256"]
            ):
                raise ValueError("Jump targeted hardening requires the completed v9 allocation")
            remainder += carried
        split = (
            record.get("remaining_before_allocation") == remainder
            and record.get("retained_PPO_updates") == remainder - debit >= 0
            if relay.robust(job)
            else debit == remainder
        )
        if (
            state["run_id"] != prior["run_id"]
            or state["status"] not in ("STOPPED_BOUNDED", "FAILED", "COMPLETED")
            or state["updates_used"] != budget["used"]["formal"]
            or budget["used"]["formal"] != prior["used_PPO_updates"]
            or budget["limits"]["formal"] != prior["total_PPO_updates"]
            or budget["limits"]["smoke"] != 0
            or budget["used"]["smoke"] != 0
            or not split
        ):
            raise ValueError("Jump relay predecessor and remaining allocation differ")
        if (relay.height_course(job) or relay.whole_height(job)) and any(
            attempt["status"] == "RUNNING" for attempt in budget.get("attempts", {}).values()
        ):
            raise ValueError("Jump height relay predecessor still has an unsettled attempt")
    if job.initialization.mode == "actor_only" and (
        "prior_allocation" not in record
        or record.get("actor_initialization") != _bootstrap_ref(job)
    ):
        raise ValueError("Jump relay Actor and predecessor must share one allocation")
    if relay.hardening(job) and (
        "prior_allocation" not in record
        or record.get("project_balance_version") != "jump_v9_carried_balance_v1"
        or record.get("full_initialization") != _bootstrap_ref(job)
        or not 250 <= record["total_PPO_updates"] <= 300
    ):
        raise ValueError("Jump targeted hardening needs one bounded continuation allocation")
    return record


def _read_binding(ref):
    path = ref["path"]
    if file_sha256(path) != ref["sha256"]:
        raise ValueError("Jump relay predecessor receipt changed: " + path)
    return read_json(path)


def _bootstrap_ref(job):
    init = job.initialization
    return dict(path=str(init.checkpoint), sha256=init.sha256)


def validate_height_source(job, grant, source):
    """Prove that the selected v6 Actor is a paid checkpoint of the stopped run."""
    from native_stand.experiments.config import job_from_record

    prior = grant.get("prior_allocation", {})
    if not {"run", "state", "budget", "run_id", "checkpoint"} <= prior.keys():
        raise ValueError("Jump v7 must bind the stopped v6 run and selected baseline")
    before, state = (_read_binding(prior[k]) for k in ("run", "state"))
    previous = job_from_record(before["config"])
    run = Path(prior["run"]["path"]).resolve().parent
    p = source.payload
    update = p["update"]
    refs = job.assets["jump_bindings"]
    old_refs = previous.assets["jump_bindings"]
    if (
        state.get("status") != "STOPPED_BOUNDED"
        or state.get("failure") is not None
        or state.get("run_id") != before.get("run_id")
        or state["run_id"] != prior["run_id"]
        or state["updates_used"] < update
        or (state.get("latest_model") or {}).get("update") != state["updates_used"]
        or Path(prior["state"]["path"]).resolve() != run / "state.json"
        or Path(prior["budget"]["path"]).resolve() != run / "budget.json"
        or prior["checkpoint"] != _bootstrap_ref(job)
        or source.path != run / "checkpoints" / f"model_update_{update}.pt"
        or Path(p.get("run_identity", "")).resolve() != run
        or p.get("logical_run_id") != before.get("logical_run_id")
        or p.get("source_identity") != before["source"]
        or previous.reward.version != relay.TEACHER_REWARD
        or previous.curriculum.version != relay.TEACHER_COURSE
        or any(old_refs[key]["sha256"] != refs[key]["sha256"] for key in REQUIRED)
        or p.get("relay_binding") != learner_binding(previous)
    ):
        raise ValueError("Jump v7 seed differs from the paid, stopped v6 execution lineage")


def validate_whole_height_source(job, grant, source):
    """Separate the v7 debit, terminal save and preserved u400 mean source."""
    from native_stand.experiments.config import job_from_record

    prior = grant.get("prior_allocation", {})
    if (
        not {
            "run",
            "state",
            "budget",
            "run_id",
            "checkpoint",
            "checkpoint_update",
            "uncheckpointed_updates",
            "used_PPO_updates",
        }
        <= prior.keys()
    ):
        raise ValueError("Jump v8 requires the v7 debit and latest complete save")
    before, state = (_read_binding(prior[k]) for k in ("run", "state"))
    previous = job_from_record(before["config"])
    run = Path(prior["run"]["path"]).resolve().parent
    p = source.payload
    latest = state.get("latest_model") or {}
    saved = prior["checkpoint_update"]
    charged = prior["used_PPO_updates"]
    refs, old_refs = (j.assets["jump_bindings"] for j in (job, previous))
    if (
        state.get("status") != "FAILED"
        or not state.get("failure")
        or state.get("run_id") != before.get("run_id")
        or state.get("run_id") != prior["run_id"]
        or state.get("updates_used") != charged
        or type(saved) is not int
        or not 400 <= saved <= charged
        or prior["uncheckpointed_updates"] != charged - saved
        or latest.get("update") != saved
        or latest.get("sha256") != prior["checkpoint"]["sha256"]
        or Path(prior["checkpoint"]["path"]).resolve()
        != run / "checkpoints" / f"model_update_{saved}.pt"
        or Path(latest.get("checkpoint", "")).resolve()
        != Path(prior["checkpoint"]["path"]).resolve()
        or Path(prior["state"]["path"]).resolve() != run / "state.json"
        or Path(prior["budget"]["path"]).resolve() != run / "budget.json"
        or file_sha256(prior["checkpoint"]["path"]) != prior["checkpoint"]["sha256"]
        or Path(p.get("run_identity", "")).resolve() != run
        or p.get("logical_run_id") != before.get("logical_run_id")
        or p.get("source_identity") != before["source"]
        or p.get("update") != 400
        or not relay.height_course(previous)
        or previous.reward.version != relay.HEIGHT_REWARD
        or previous.assets["jump_relay"]["jump_ms"] != 800
        or p.get("output_contract") != relay.contract(previous)
        or p.get("relay_binding") != learner_binding(previous)
        or any(
            old_refs[key]["sha256"] != refs[key]["sha256"]
            for key in REQUIRED - {"motion_actor", "motion_export", "motion_gate"}
        )
    ):
        raise ValueError("Jump v8 seed or settlement differs from the identified v7 lineage")


def learner_binding(job):
    return json_digest(
        dict(
            task=relay.contract(job),
            critic=list(relay.critic_fields(job)),
            reward=job.reward.weights,
            source={k: v["sha256"] for k, v in job.assets["jump_bindings"].items()},
            course=job.curriculum.version,
            gamma=job.ppo.gamma,
            num_envs=job.runtime.envs,
            **(
                {
                    "training_start": job.assets["jump_relay_start"],
                    "reward_version": job.reward.version,
                }
                if relay.hardening(job)
                else {}
            ),
        )
    )


def validate_repaired_source(job, grant):
    """Only the latest complete learner of the same contract can cross a source repair."""
    if job.initialization.mode != "full":
        return
    prior = grant.get("prior_allocation", {})
    if not {"run", "state", "budget", "checkpoint", "run_id", "used_PPO_updates"} <= prior.keys():
        raise ValueError("Jump relay full initialization requires a bound predecessor")
    path = Path(prior["run"]["path"]).resolve()
    run = _read_binding(prior["run"])
    state = _read_binding(prior["state"])
    latest = state["latest_model"] or {}
    checkpoint = Path(prior["checkpoint"]["path"]).resolve()
    prior_updates = prior["used_PPO_updates"]
    saved_update = prior.get("checkpoint_update", prior_updates)
    uncheckpointed = prior.get("uncheckpointed_updates", 0)
    if (
        type(prior_updates) is not int
        or type(saved_update) is not int
        or not 0 < saved_update <= prior_updates
        or type(uncheckpointed) is not int
        or uncheckpointed != prior_updates - saved_update
        or (uncheckpointed and (state["status"] != "FAILED" or not state.get("failure")))
    ):
        raise ValueError(
            "Jump relay repaired source must bind saved and charged updates separately"
        )
    if (
        run["run_id"] != prior["run_id"]
        or state["run_id"] != prior["run_id"]
        or state["updates_used"] != prior_updates
        or latest.get("update") != saved_update
        or latest.get("sha256") != job.initialization.sha256
        or prior["checkpoint"]["sha256"] != job.initialization.sha256
        or checkpoint != Path(job.initialization.checkpoint).resolve()
        or checkpoint != Path(latest["checkpoint"]).resolve()
        or not checkpoint.is_relative_to(path.parent / "checkpoints")
        or Path(prior["state"]["path"]).resolve() != path.parent / "state.json"
        or Path(prior["budget"]["path"]).resolve() != path.parent / "budget.json"
    ):
        raise ValueError("Jump relay full initialization is not the predecessor's latest save")
    source = initialization_payload(job)
    payload = source.payload
    current, old = job.as_run_record(), run["config"]
    keys = ("model", "observation", "action", "control", "reward", "curriculum", "ppo")
    if (
        payload.get("run_identity") != str(path.parent)
        or payload.get("source_identity") != run["source"]
        or payload.get("relay_binding") != learner_binding(job)
        or payload.get("config_contract_sha256") != json_digest({k: current[k] for k in keys})
        or any(json_digest(old[k]) != json_digest(current[k]) for k in keys)
        or payload.get("runtime_state", {}).get("version") != relay.EXECUTION
        or payload.get("runtime_state", {}).get("physical_restore") is not False
        or payload.get("runtime_state", {}).get("course", {}).get("version")
        != job.curriculum.version
        or payload.get("counters", {}).get("updates") != saved_update
        or payload.get("warmup_updates_done") != 0
        or not payload.get("training_rng")
        or len(payload["optimizer"].get("param_groups", [])) != 2
        or any(
            old["runtime"][k] != current["runtime"][k]
            for k in ("envs", "steps_per_env", "device", "seed")
        )
    ):
        raise ValueError("Jump relay full initialization changes the learner contract")


def available(job):
    return (
        (job.action.version == relay.ACTION or relay.history_teacher(job))
        and job.backend == "isaac",
        "Explicit Isaac relay required",
    )


def validate_submission_target(job, runs_root, run_id):
    if relay.hardening(job):
        grant = allocation(job)
        root = Path(runs_root).resolve()
        if run_id != grant["run_id"] or root != Path(grant["runs_root"]).resolve():
            raise ValueError("Jump targeted hardening budget belongs to one named run and root")


def preflight(job):
    validate_job(job)
    if job.assets.get("preparation_only"):
        raise ValueError("Prepared Jump relay plan cannot launch")
    from .recovery_isaac.backend import require_idle_gpu

    gpu = job.assets["jump_isaac"]
    policy = gpu["resource_policy"]
    return require_idle_gpu(
        gpu["gpu_uuid"], policy, shared_training_task=policy.get("shared_training_task")
    )


def make_env(job, *, measurement=None):
    import tempfile

    from native_stand.learning.inference import InferenceSpec, load_model
    from native_stand.learning.ppo.performance import Measurement
    from native_stand.tasks.motion.action_contract import ActionDecoder

    resources = preflight(job)
    refs = job.assets["jump_bindings"]
    checkpoint = refs["motion_actor"]
    spec = InferenceSpec.from_record(read_json(refs["motion_export"]["path"])["inference_spec"])
    motion = load_model(checkpoint["path"], spec, sha256=checkpoint["sha256"])
    decoder = ActionDecoder.from_contract(motion.spec.output_contract)
    from .jump_relay_isaac import IsaacRelay

    root = Path(job.assets["jump_isaac"]["execution_root"])
    root.mkdir(parents=True, exist_ok=True)
    out = tempfile.mkdtemp(prefix="relay-", dir=root)
    return IsaacRelay(
        job,
        resources,
        motion.actor,
        decoder,
        out,
        measurement or Measurement(False, job.runtime.device),
        track_nonfinite=True,
    )


def make_measured_env(job, measurement):
    return make_env(job, measurement=measurement)


def make_stage_adapter(backend):
    return RelayAdapter(backend)


class RelayAdapter(GenericPPOAdapter):
    def checkpoint_publication(self, context, state):
        # Relay publishes outcome metrics each update and has no checkpoint
        # candidate window. The common writer still indexes and prunes saves.
        return None, ()

    def build(self, context, stage, resume_from):
        import random

        import numpy as np
        import torch

        from native_stand.artifacts.model_refs import ModelReference, register_dependencies

        job = context.job
        refs = job.assets["jump_bindings"]
        grant = allocation(job)
        if context.run_dir.name != grant["run_id"]:
            raise ValueError("Jump relay allocation belongs to one named run")
        self.binding = learner_binding(job)
        if resume_from is not None and (
            resume_from.payload.get("relay_binding") != self.binding
            or resume_from.payload.get("action_version") != job.action.version
            or resume_from.payload.get("runtime_state", {}).get("version") != relay.EXECUTION
            or resume_from.payload.get("runtime_state", {}).get("course", {}).get("version")
            != job.curriculum.version
        ):
            raise ValueError("Relay cannot restore the stationary Jump learner or another contract")
        random.seed(job.runtime.seed)
        np.random.seed(job.runtime.seed)
        torch.manual_seed(job.runtime.seed)
        super().build(context, stage, resume_from)
        self.ppo.critic_control_only = True
        self.verified = False
        already_registered = resume_from is not None
        if not already_registered:
            register_dependencies(
                context.refs,
                consumer=context.run_dir.name,
                references={
                    **{k: v for k, v in refs.items() if k != "motion_actor"},
                    "relay_authorization": job.assets["relay_authorization"],
                },
            )
            src = refs["motion_actor"]
            refs_to_register = [
                ModelReference(
                    src["sha256"],
                    src["path"],
                    ("control",),
                    context.run_dir.name,
                    reason="Frozen Motion050; training never optimizes it",
                )
            ]
            if job.initialization.mode in ("actor_only", "full"):
                src = _bootstrap_ref(job)
                refs_to_register.append(
                    ModelReference(
                        src["sha256"],
                        src["path"],
                        ("initialization",),
                        context.run_dir.name,
                        reason=(
                            "Complete source learner, fresh physical cohort"
                            if job.initialization.mode == "full"
                            else "Only the Jump Actor mean initializes the new PPO learner"
                        ),
                    )
                )
            context.refs.register_many(refs_to_register)
        write_json(
            context.output / "jump_relay_semantics.json",
            dict(
                binding=self.binding,
                output=relay.contract(job),
                critic_layout=list(relay.critic_fields(job)),
                reward_version=job.reward.version,
                course_version=job.curriculum.version,
                actor_initialization=_bootstrap_ref(job)
                if job.initialization.mode == "actor_only"
                else None,
                full_initialization=_bootstrap_ref(job)
                if job.initialization.mode == "full"
                else None,
                initial_course=self.env.course.state_dict(),
                warmup_updates_inherited=self._prior_warmup,
                motion_actor=refs["motion_actor"],
                motion_hardware_verified=False,
                physics=read_json(self.env.output / "construction.json"),
                physical_resume=False,
                training_start=job.assets.get("jump_relay_start", "fresh_motion"),
                fast_tick=relay.fast_tick_options(job),
                only_jump_optimizer_samples=True,
                all_physics_ticks_counted=True,
                source_release=job.assets.get("source_release"),
            ),
        )

    def update_once(self, context, index):
        from .relay_diagnostic import RelayNonfiniteFault

        started = monotonic()
        if relay.history_teacher(self.job):
            from native_stand.learning.ppo.jump_relay import setup_exploration

            leg_std, wheel_std, lr = setup_exploration(self.ppo, self.job, self.env.course.level)
        try:
            self.env.prepare_rollout()
            metrics = super().update_once(context, index)
        except RelayNonfiniteFault as fault:
            try:
                from native_stand.artifacts.io import write_json_new

                write_json_new(
                    context.output / "runtime_fault_detail.json",
                    {
                        "update_before_fault": context.updates_used,
                        "failure": str(fault),
                        **fault.detail,
                    },
                )
            except (OSError, ValueError) as error:
                fault.add_note(f"Jump relay fault receipt failed: {error!r}")
            raise
        metrics["seconds_per_update"] = monotonic() - started
        metrics["jump_relay"] = self.env.last
        metrics["jump_relay_course"] = self.env.course.state_dict()
        metrics["valid_actor_samples"] = self.ppo.mask_summary["valid_actor_samples"]
        if relay.history_teacher(self.job):
            from native_stand.learning.ppo.jump_relay import adjust_actor_rate

            kl = self.ppo.mask_summary["kl_valid_mean"]
            changed = metrics["actor_optimizer_steps"] > 0
            next_lr = adjust_actor_rate(self.ppo, self.job, kl) if changed else lr
            metrics.update(
                kl=kl,
                actor_lr=lr,
                actor_next_lr=next_lr,
                exploration_leg_rad=leg_std,
                exploration_wheel_rad_s=wheel_std,
            )
        return metrics

    def after_update(self, context, index, metrics):
        if relay.robust(self.job):
            warmed = context.updates_used > self._warmup
            actor_changed = metrics["actor_optimizer_steps"] > 0
            if metrics["critic_optimizer_steps"] <= 0 or actor_changed != warmed:
                raise RuntimeError("Jump v9 optimizer receipt differs from its declared warmup")
            self.env.record_optimized_rollout()
            metrics["jump_relay_course"] = self.env.course.state_dict()
            if warmed and not self.verified:
                context.verify_first_update()
                self.verified = True
            return
        if not self.verified:
            if metrics["actor_optimizer_steps"] <= 0 or metrics["critic_optimizer_steps"] <= 0:
                raise RuntimeError("Jump relay did not perform an Actor and a Critic update")
            context.verify_first_update()
            self.verified = True

    def capture(self, context, counters):
        state = super().capture(context, counters)
        refs = self.job.assets["jump_bindings"]
        if self.job.initialization.mode in ("actor_only", "full"):
            key = (
                "relay_bootstrap_actor"
                if self.job.initialization.mode == "actor_only"
                else "relay_bootstrap_full"
            )
            refs = {**refs, key: _bootstrap_ref(self.job)}
        state.update(
            relay_binding=self.binding,
            action_version=self.job.action.version,
            interface_version=self.job.model.interface,
            critic_privileged_version=self.job.model.critic_privileged_version,
            output_contract=relay.contract(self.job),
            required_dependencies=refs,
        )
        return state
