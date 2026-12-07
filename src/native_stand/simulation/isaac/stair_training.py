"""Adapt Stair's physical transitions to the existing controlled PPO and artifacts."""

from __future__ import annotations

import math
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from native_stand.artifacts.io import append_jsonl, json_digest, read_json, write_json
from native_stand.artifacts.model_refs import ModelReference, register_dependencies
from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
from native_stand.learning.ppo.source_anchor import KEY as RETENTION_KEY
from native_stand.simulation.engine import GenericPPOAdapter
from native_stand.tasks.stair import firmware_relay as relay
from native_stand.tasks.stair import motion_receive, phase2
from native_stand.tasks.stair.action import output_contract
from native_stand.tasks.stair.course import Course, phase2_smoke_review, phase2_summary
from native_stand.tasks.stair.observations import ACTOR_FIELDS, PRIVILEGED_FIELDS
from native_stand.tasks.stair.spec import (
    ACTION,
    APPROACH_SECONDS,
    ATOMIC_ACTION,
    CRITIC,
    CRITIC_DIM,
    INTERFACE,
    NEW_ACTION,
    POLICY_DT,
    REWARD_CONTRACTS,
    ROLLING_FULL_CONTINUATIONS,
    ROLLING_REWARD_TRANSITIONS,
    SHORT_TREAD_GRANT_KEY,
)

from .observability import section
from .stair_backend import (
    ATOMIC_BUDGET_KEY,
    CONTINUATION_KEY,
    tread_continuation,
    validate_training_source,
)
from .stair_skill import StairStepFault


class TrainingEnvironment:
    infinite_horizon = False

    def __init__(self, core, app, skill, framework, references, motion_source, *, job=None):
        self.core, self.app, self.skill = core, app, skill
        self.framework, self.references = framework, references
        self.num_envs = core.num_envs
        self.paired = getattr(skill, "paired", False)
        self.course = Course(getattr(skill, "course_version", skill.progress.course_version))
        self.phase2a = skill.action_version == phase2.ACTION
        self.phase2a_continuation = self.phase2a and phase2.from_settled_placement(job)
        if self.paired:
            self.course.level = skill.scene_level
            self._retention = torch.full(
                (self.num_envs, 1), -1, device=core.device, dtype=torch.long
            )
        self.inference_spec = None
        self.interface = INTERFACE
        self.history = None
        self.atomic_task = None
        self.steps_to_observation_check = None
        mode = None if job is None else job.assets.get(CONTINUATION_KEY, {}).get("mode")
        self.full_execution_continuation = mode in ROLLING_FULL_CONTINUATIONS
        self.paired_repair = mode in relay.PAIRED_REPAIRS
        transition = ROLLING_REWARD_TRANSITIONS.get(mode)
        self.reward_change_continuation = transition is not None
        self.source_course_version = (
            REWARD_CONTRACTS[transition[0]][0] if transition else self.course.version
        )
        if self.phase2a:
            from native_stand.learning.ppo.stair_phase2 import inference_spec

            self.inference_spec = inference_spec(job)
            self.output_contract = self.inference_spec.output_contract
            self.interface = job.model.interface
        elif skill.action_version == ATOMIC_ACTION:
            from native_stand.learning.ppo.stair_atomic import inference_spec

            self.inference_spec = inference_spec(job)
            self.output_contract = self.inference_spec.output_contract
            self.interface = job.model.interface
        elif skill.action_version == NEW_ACTION:
            from native_stand.learning.inference import InferenceSpec
            from native_stand.learning.ppo.stair_continuous import inference_spec

            self.inference_spec = inference_spec(
                InferenceSpec.from_record(job.assets["new_stair_policy"])
            )
            self.output_contract = self.inference_spec.output_contract
            self.interface = job.model.interface
        else:
            self.output_contract = output_contract(
                motion_source["output_contract"], skill.action_version
            )
        core.student_fault_diagnostics_enabled = False
        core.curriculum_training = True
        core.select_initial_family("motion_native_normal", "train")
        self.reset()

    def reset(self):
        self.history = None
        self.skill.motion_selection = None
        self._obs = self._pack(self.core.reset()[0])

    @contextmanager
    def rollout_checks(self, steps):
        if not self.skill.compact_execution:
            yield
            return
        # An intermediate observation is checked with its next pre-physics
        # action; the last one must be checked before it can bootstrap GAE.
        self.steps_to_observation_check = steps
        self.skill.defer_observation_checks = True
        try:
            yield
        finally:
            self.skill.defer_observation_checks = False
            self.steps_to_observation_check = None

    def _pack(self, obs):
        raw = obs[ACTOR_KEY]
        owned = self.core.actor_valid_pre()
        if self.phase2a:
            # Exact Actor prefix of the one source-stamped producer; no
            # separate read of current (potentially post-impact) geometry.
            actor = obs[CRITIC_KEY][:, : phase2.ACTOR_DIM]
            self.skill.queue_phase2_observation_checks(obs[CRITIC_KEY], owned)
        elif self.skill.action_version == ATOMIC_ACTION:
            from native_stand.tasks.stair import atomic

            if self.atomic_task is None:
                self.atomic_task = atomic.task_vector(raw)
            actor = atomic.actor_input(raw, self.atomic_task)
            c_actor_frame = getattr(self.skill, "c_actor_frame", None)
            if c_actor_frame is not None:
                actor = c_actor_frame(raw, actor)
                owned = self.core.actor_valid_pre()
        else:
            actor = self.skill.actor_input(raw)
        if self.skill.action_version == NEW_ACTION:
            if self.history is None:
                from native_stand.tasks.stair.autonomous_supervision import History

                self.history = History(actor)
            actor = self.history.observe(actor, owned)
        value = TensorDict(
            {
                ACTOR_KEY: actor,
                CRITIC_KEY: obs[CRITIC_KEY],
                CONTROL_KEY: owned[:, None],
            },
            batch_size=[self.num_envs],
        )
        if self.paired:
            motion, active = self.skill.motion_frame()
            causal = self.skill.motion_value
            # Stair's 562D tensor has already copied the prefix. Motion gets
            # the same physical history with its actual C input in columns 0:31.
            causal[:, : motion.shape[-1]].copy_(motion)
            self._motion_obs = TensorDict(
                {
                    ACTOR_KEY: motion,
                    CRITIC_KEY: causal,
                    CONTROL_KEY: active[:, None],
                    RETENTION_KEY: self._retention,
                },
                batch_size=[self.num_envs],
            )
        return value

    def observations(self):
        return self._obs

    def paired_observations(self):
        return {"motion": self._motion_obs, "stair": self._obs}

    def step_pair(self, actions):
        self.skill.motion_raw.copy_(actions["motion"])
        result = self.step(actions["stair"])
        motion = {
            "reward": self.skill.motion_rewards,
            "adopted": self.skill.actual_motion,
        }
        if self.skill.fixed_every:
            motion.update(
                adopted=self.skill.actual_motion & ~self.skill.frozen_sample,
                dones=result["dones"] | self.skill.motion_segment_done,
            )
        return {
            "dones": result["dones"],
            "stair": {"reward": result["rewards"], "adopted": self.skill.actual_sample},
            "motion": motion,
            **(
                {"invalid_transition": self.skill.invalid_step}
                if self.skill.flat_fault_rule
                else {}
            ),
        }

    def step(self, actions):
        with section(getattr(self.core, "measurement", None), "stair.control_physics_reset"):
            obs, rewards, terminated, truncated, _ = self.core.step(actions)
        self._obs = self._pack(obs)
        if self.steps_to_observation_check is not None:
            self.steps_to_observation_check -= 1
            if self.steps_to_observation_check == 0:
                self.skill.verify_observation()
        return dict(
            rewards=rewards,
            dones=terminated | truncated,
            terminated=terminated,
            truncated=truncated,
        )

    def prepare_rollout(self):
        """A bounded frozen-policy approach when no row is yet Stair-owned."""
        straight = torch.zeros(self.num_envs, 6, device=self.core.device)
        steps = 0
        with torch.inference_mode():
            while not bool(self._obs[CONTROL_KEY].any()):
                # Legal initialization can take 1 s in the bound V4 view.
                if steps >= math.ceil((APPROACH_SECONDS + 1.1) / POLICY_DT):
                    raise RuntimeError("No legal main-wheel stair impact; no PPO update")
                self.step(straight)
                steps += 1
        return steps

    def runtime_state(self):
        return {
            "version": self.interface,
            "course": self.course.state_dict(),
            "reset_counters": self.core.identified_dr.episodes.detach().cpu().clone(),
            "physical_resume": False,
        }

    def load_runtime_state(self, state):
        counter = state["reset_counters"]
        if (
            state["version"] != self.interface
            or state["physical_resume"] is not False
            or not torch.is_tensor(counter)
            or counter.shape != (self.num_envs,)
            or counter.dtype != torch.long
            or bool((counter < 0).any())
        ):
            raise ValueError("Stair runtime identity or reset counters differ")
        self.course.restore(state["course"])
        self.skill.set_level(self.course.level)
        self.core.identified_dr.episodes.copy_(counter.to(self.core.device))
        # Like Recovery, restore the learner and course then make legal new
        # physical episodes. Never reuse an old contact, hold or transport buffer.
        self.reset()

    def initialize_from_training_state(self, state):
        if getattr(self, "phase2a_continuation", False):
            self.load_runtime_state(state)
            return
        if self.paired_repair:
            source = Course(relay.COURSE)
            source.restore(state["course"])
            if source.level != self.skill.scene_level:
                raise ValueError("Paired repair scene does not match the saved curriculum geometry")
            # Keep the earned geometry and reset stream. The new live/frozen
            # cohorts must earn their own promotion windows.
            self.course.level = source.level
            self.load_runtime_state({**state, "course": self.course.state_dict()})
            return
        if self.full_execution_continuation:
            # The completed course decisions and reset stream survive; do not
            # put any of the old run's incomplete window into a fresh cohort.
            source = state["course"]
            previous = (
                self.course
                if self.source_course_version == self.course.version
                else Course(self.source_course_version)
            )
            previous.restore(source)
            fresh = {
                **source,
                "version": self.course.version,
                "window": [[0] * len(self.course.fields) for _ in self.course.levels],
                "window_start": 1,
            }
            if self.reward_change_continuation:
                # Keep attained difficulty; a different reward must earn its
                # own consecutive windows and target confirmation.
                fresh.update(streak=0, confirmed=False)
            self.load_runtime_state({**state, "course": fresh})

    def close(self):
        try:
            if self.core is not None:
                self.core.close()
        finally:
            self.app.close()


class StairAdapter(GenericPPOAdapter):
    phase2a_source_updates = 0
    phase2a_advisory = False

    def checkpoint_publication(self, context, state):
        # Stair reviews ended episodes independently of saving. Reuse the
        # single checkpoint writer without Jump's candidate publication.
        return None, ()

    @staticmethod
    def write_fault(context, fault):
        try:
            write_json(
                context.output / "runtime_fault_detail.json",
                {
                    "update_before_fault": context.updates_used,
                    "failure": str(fault),
                    **fault.detail,
                },
            )
        except Exception as err:
            fault.add_note(f"Stair fault receipt failed: {err!r}")

    def build(self, context, stage, resume_from):
        mode = context.job.assets.get(CONTINUATION_KEY, {}).get("mode")
        full_execution = mode in ROLLING_FULL_CONTINUATIONS
        paired_repair = mode in relay.PAIRED_REPAIRS
        paired = mode in (relay.CONTINUATION, *relay.PAIRED_REPAIRS)
        if full_execution or paired:
            target = Path(context.job.assets[CONTINUATION_KEY]["target_run"]).resolve()
            if target != context.run_dir.resolve():
                raise ValueError("Stair full continuation is assigned to a different run")
        elif SHORT_TREAD_GRANT_KEY in context.job.assets:
            grant = read_json(context.job.assets[SHORT_TREAD_GRANT_KEY]["path"])
            if Path(grant["target_run"]).resolve() != context.run_dir.resolve():
                raise ValueError("Short-tread stop grant is assigned to a different run")
        elif context.job.action.version == ATOMIC_ACTION:
            allocation = read_json(context.job.assets[ATOMIC_BUDGET_KEY]["allocation"]["path"])
            if allocation["new_run"] != str(context.run_dir.resolve()):
                raise ValueError("Atomic Stair budget is assigned to a different run")
        seed = context.job.runtime.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        payload = getattr(resume_from, "payload", None)
        self.first_optimization_verified = False
        continuation = tread_continuation(context.job)
        if resume_from is not None and (
            not payload
            or payload.get("interface_version") != context.job.model.interface
            or payload.get("action_version") != context.job.action.version
            or "runtime_state" not in payload
        ):
            raise ValueError("Only a complete same-run Stair learner can resume")
        if paired and (payload is not None or paired_repair):
            from dataclasses import replace
            from functools import partial

            from native_stand.simulation.engine import initialization_payload

            world_source = (
                payload if payload is not None else initialization_payload(context.job).payload
            )
            level = world_source["runtime_state"]["course"]["level"]
            self.backend = replace(
                self.backend,
                make_measured_env=partial(self.backend.make_measured_env, relay_level=level),
            )
        try:
            super().build(context, stage, resume_from)
        except StairStepFault as fault:
            self.write_fault(context, fault)
            raise
        self.ppo.critic_control_only = True
        teacher_critic = getattr(self.env, "phase2a", False)
        privileged_fields = PRIVILEGED_FIELDS
        if teacher_critic:
            from native_stand.tasks.stair.phase2_observations import ACTOR_FIELDS as TEACHER_FIELDS
            from native_stand.tasks.stair.phase2_observations import CRITIC_FIELDS, describe

            privileged_fields = describe((*TEACHER_FIELDS, *CRITIC_FIELDS))
        self.binding_fields = {
            "dependencies": {name: ref["sha256"] for name, ref in self.env.references.items()},
            "actor_fields": (
                ACTOR_FIELDS
                if self.env.inference_spec is None
                else self.env.inference_spec.input_contract
            ),
            "crit": phase2.CRITIC if teacher_critic else CRITIC,
            "privileged_fields": privileged_fields,
        }
        solver = context.job.assets.get("stair_impact_solver")
        if solver is not None:
            self.binding_fields["impact_solver"] = solver
        self.binding = json_digest({**self.binding_fields, "output": self.env.output_contract})
        if resume_from is not None and payload.get("stair_contract_sha256") != self.binding:
            raise ValueError("Stair resume physical/observation/approach policy identity differs")
        startup_rows = self.env.course.startup_rows
        if startup_rows is not None:
            if len(startup_rows) != min(context.updates_used, motion_receive.ACTOR_GATE_UPDATE):
                raise ValueError("Dense Stair startup records differ from the saved update")
            startup = self.env.course.startup_review()
            if startup is not None and not startup["passed"]:
                raise ValueError("Dense Stair startup check failed; repair before restarting")
        refs = self.env.references
        ancestry = {}
        if teacher_critic:
            continuation_2a = phase2.from_settled_placement(context.job)
            self.phase2a_advisory = phase2.advisory_reviews(context.job)
            if continuation_2a:
                self.phase2a_source_updates = phase2.ENGINEERING_UPDATES
            if (
                not self.phase2a_advisory
                and context.updates_used == phase2.ENGINEERING_UPDATES
                and resume_from is not None
            ):
                course = self.env.course
                row = dict(zip(course.fields, course.window[0], strict=True))
                if not phase2_smoke_review(phase2_summary(row))["passed"]:
                    raise ValueError("Stair 2A engineering return ordering has not passed")
            ancestry = {
                "initialization": "full" if continuation_2a else "scratch",
                "stand_height_command_m": phase2.STAND_HEIGHT,
                "actor_phase_or_clock_input": False,
                "contact_reference": phase2.CONTACT_REFERENCE,
                "engineering_gate": phase2.ENGINEERING_UPDATES,
            }
            if continuation_2a:
                if resume_from is None:
                    source = self._loaded_payload
                    source_binding = {
                        **self.binding_fields,
                        "dependencies": {
                            name: ref["sha256"]
                            for name, ref in source["required_dependencies"].items()
                        },
                        "output": self.env.output_contract,
                    }
                    if source["stair_contract_sha256"] != json_digest(source_binding):
                        raise ValueError(
                            "Stair 2A predecessor physical and observation binding differs"
                        )
                ancestry.update(
                    review_policy=phase2.REVIEW_ONLY,
                    source_checkpoint=refs["phase2a_predecessor_checkpoint"],
                    source_learner_updates=self.phase2a_source_updates,
                    earlier_charged_updates=2 * phase2.ENGINEERING_UPDATES,
                    course_restored=True,
                    allocated_updates=context.job.limits.formal_updates,
                )
            elif self.phase2a_advisory:
                grant = context.job.assets[phase2.SUPPORT_GRANT]
                if Path(grant["target_run"]).resolve() != context.run_dir.resolve():
                    raise ValueError("Stair 2A support grant is assigned to a different run")
                ancestry.update(
                    review_policy=phase2.REVIEW_ONLY,
                    reward_order=refs["phase2a_reward_order"],
                    allocated_updates=context.job.limits.formal_updates,
                )
        elif self.env.skill.action_version == ATOMIC_ACTION:
            ancestry = {
                "actor_initialization": refs["atomic_stair_seed"],
                **(
                    {"new_grant": context.job.assets[SHORT_TREAD_GRANT_KEY]}
                    if SHORT_TREAD_GRANT_KEY in context.job.assets
                    else {"old_budget_transfer": context.job.assets[ATOMIC_BUDGET_KEY]}
                ),
                "stand_height_command_m": context.job.control.height_command_m,
                "actor_phase_or_clock_input": False,
            }
        elif self.env.inference_spec is not None:
            from .stair_backend import NEW_BUDGET_KEY

            ancestry = {
                "ppo_seed": refs["new_stair_seed"],
                "old_budget_transfer": context.job.assets[NEW_BUDGET_KEY],
            }
        if continuation is not None:
            _, previous, evidence = continuation
            if resume_from is None:
                source = self._loaded_payload
                validate_training_source(context.job, continuation, source, refs)
                old_output = (
                    self.env.output_contract
                    if full_execution or paired
                    else output_contract(
                        self.env.output_contract["center_definition"], source["action_version"]
                    )
                )
                fields = {**self.binding_fields, "output": old_output}
                if source["action_version"] == ACTION:
                    fields.pop("impact_solver", None)
                source_binding = json_digest(fields)
                if not paired and (
                    source.get("stair_contract_sha256") != source_binding
                    or source.get("output_contract") != old_output
                ):
                    raise ValueError("Stair continuation output or observation contract differs")
            ancestry = {
                "reward_continuation": {
                    **evidence,
                    "mode": mode or "reward_transition",
                    "previous_checkpoint": previous["latest_model"],
                    "previous_updates_charged": previous["updates_used"],
                    "charged_without_checkpoint": previous["updates_used"]
                    - previous["latest_model"]["update"],
                    "allocated_updates": context.job.limits.formal_updates,
                    "source_course_restored": full_execution or paired_repair,
                    **(
                        {"source_partial_window_carried": False}
                        if full_execution or paired_repair
                        else {}
                    ),
                    **(
                        {"source_course_confirmation_carried": False}
                        if paired_repair or mode in ROLLING_REWARD_TRANSITIONS
                        else {}
                    ),
                }
            }
        if paired:
            self._build_pair(
                resume_from=self._loaded_payload if paired_repair and payload is None else payload
            )
        motion = refs["motion_controller"]
        register_dependencies(
            context.refs,
            consumer=context.run_dir.name,
            references={
                **{key: ref for key, ref in refs.items() if key != "motion_controller"},
                **(
                    {f"stair_{key}": ref for key, ref in evidence.items()}
                    if continuation is not None
                    else {}
                ),
            },
        )
        context.refs.register_many(
            [
                ModelReference(
                    motion["sha256"],
                    motion["path"],
                    ("control",),
                    context.run_dir.name,
                    reason=(
                        "Shared-world starting Motion Actor; separate PPO learner"
                        if paired
                        else "Frozen blind approach, never optimized by Stair"
                    ),
                )
            ]
        )
        write_json(
            context.run_dir / "source/stair_semantics.json",
            {
                "contract_sha256": self.binding,
                "output": self.env.output_contract,
                "actor_input": context.job.model.actor_input,
                "actor_fields": self.binding_fields["actor_fields"],
                "critic_input": phase2.CRITIC_DIM if teacher_critic else CRITIC_DIM,
                "critic_privileged_fields": privileged_fields,
                "motion_controller": motion,
                "physics": self.env.core.motion_stair_readback,
                "framework": self.env.framework,
                "prefix_is_optimizer_data": False,
                "paired_recipe": context.job.assets[relay.RUNTIME]["paired"] if paired else None,
                "physics_restored": False,
                **ancestry,
            },
        )

    def update_once(self, context, index):
        if self.env.paired:
            from native_stand.learning.ppo.paired import PairedCoverageError

            skill = self.env.skill
            skill.isolated_faults.clear()
            try:
                self.pair_update_number = context.updates_used + 1
                return self.pair.update(self.env, stop_requested=context.stop_requested)
            except PairedCoverageError as fault:
                lesson = self.env.skill.lesson
                fault.detail.update(
                    live_episode_counts=lesson.ended.cpu().tolist(),
                    frozen_approach_episode_counts=lesson.frozen_ended.cpu().tolist(),
                    adopted_by_cohort=self._read_coverage(),
                )
                self.write_fault(context, fault)
                return {
                    "incomplete": True,
                    "learner_state_checkpoint_safe": True,
                    "rollout_failure": fault,
                }
            except StairStepFault as fault:
                self.write_fault(context, fault)
                if (
                    context.job.assets[relay.RUNTIME]["paired"]["version"]
                    in (relay.PAIRED_REHEARSAL_PLANE, relay.PAIRED_FLAT_DETECTION)
                    and not self.pair.optimization_started
                    and context.updates_used > 0
                ):
                    # This was a collection fault. The checkpoint holds no
                    # live PhysX state or partial rollout, only finished learning.
                    for learner in self.pair.learners.values():
                        learner.storage.clear()
                    return {
                        "incomplete": True,
                        "learner_state_checkpoint_safe": True,
                        "rollout_failure": fault,
                    }
                raise
            finally:
                if skill.isolated_faults:
                    import sys

                    primary = sys.exc_info()[1]
                    try:
                        append_jsonl(
                            context.output / "isolated_runtime_rows.jsonl",
                            [
                                {"update_before_fault": context.updates_used, **r}
                                for r in skill.isolated_faults
                            ],
                        )
                    except Exception as err:
                        if primary is None:
                            raise
                        primary.add_note(f"Isolated Stair fault receipt failed: {err!r}")
        start = time.monotonic()
        try:
            if self.env.skill.compact_execution:
                self.env.skill.reset_dispatch_measurement()
            with self.measurement.section("stair_approach_catchup"):
                prime_steps = self.env.prepare_rollout()
            with self.env.rollout_checks(self._steps_per_env):
                metrics = super().update_once(context, index)
        except StairStepFault as fault:
            self.write_fault(context, fault)
            raise
        metrics.update(
            stair_owned_samples=self.ppo.mask_summary["valid_actor_samples"],
            non_stair_samples=self.ppo.mask_summary["invalid_actor_samples"],
            frozen_motion_catchup_steps=prime_steps,
            seconds_per_update=time.monotonic() - start,
        )
        if self.env.skill.compact_execution:
            metrics.update(
                motion_controller_rows=self.env.skill.motion_forward_rows,
                motion_controller_dense_baseline_rows=self.env.skill.motion_dense_rows,
                joined_observation_checks=self.env.skill.joined_observation_checks,
            )
        return metrics

    def after_update(self, context, index, metrics):
        env = self.env
        rows = env.skill.lesson.drain_counts() if env.paired else env.skill.progress.drain_counts()
        if getattr(env, "phase2a", False):
            self._after_phase2a(context, metrics, rows)
            return
        receive = env.skill.progress.continuous
        receive = receive.motion_receive if receive is not None else None
        histograms = receive.drain_histograms() if receive is not None else None
        env.course.record(rows, histograms=histograms)
        if not self.first_optimization_verified:
            if env.skill.progress.edge_catch:
                metrics["stair_contact_pairs"] = env.core.motion_stair_readback.get("contact_pairs")
            context.verify_first_update()
            self.first_optimization_verified = True
        metrics["stair_ended_episodes"] = [
            dict(zip(env.course.fields, row, strict=True)) for row in rows
        ]
        if receive is not None and receive.symmetric:
            level = env.course.level
            summary = motion_receive.window_summary(
                metrics["stair_ended_episodes"][level],
                histograms[level],
                dense=True,
                symmetric=True,
                early=receive.early,
                quick_tuck=receive.quick_tuck,
                settle=receive.landing is not None,
                hold=receive.handoff_hold is not None,
            )
            metrics["stair_settled_telemetry"] = {
                "course_level": level,
                "adoption_range_ms": summary["first_adoption_range_ms"],
                **{k: v for k, v in summary["observations"].items() if k.startswith("trained_")},
            }
            if receive.early:
                keys = (
                    "ready_front_m",
                    "ready_forward_mps",
                    "impact_to_ready_s",
                    "clear_to_ready_s",
                    "post_clear_support_breaks",
                    *(
                        (
                            "impact_to_clear_s",
                            "pre_clear_max_stretch_m",
                            "pre_clear_max_rear_m",
                            "post_clear_peak_height_m",
                            "ready_yaw_drift_deg",
                        )
                        if receive.quick_tuck
                        else ()
                    ),
                )
                metrics["stair_early_handoff"] = {
                    "ready_count": summary["ready_count"],
                    "impact_count": summary["impact_count"],
                    **{k: summary["observations"][k] for k in keys},
                    **(
                        {
                            "pure_support_v2": True,
                            "raw_load_milestones": summary["raw_load_milestones"],
                            "ready_within_700ms_rate": summary["ready_within_700ms_rate"],
                            "chassis_guard_rate": summary["chassis_guard_rate"],
                            **{k: v for k, v in summary["observations"].items() if "v2_" in k},
                        }
                        if receive.landing is not None
                        else {}
                    ),
                }
            if receive.handoff_hold is not None:
                metrics["stair_handoff_hold"] = {
                    **summary["handoff_hold"],
                    "impact_buckets_mps": summary["impact_buckets_mps"],
                    "observations": {
                        k: v
                        for k, v in summary["observations"].items()
                        if k.startswith("hold_") or k == "impact_to_first_eligible50_s"
                    },
                }
        startup = env.course.review_startup(
            context.updates_used, metrics, metrics["stair_ended_episodes"][0]
        )
        if startup is not None:
            metrics["stair_startup_gate"] = startup
            if not startup["passed"]:
                context.limit_reason = "stair_" + startup["gate"] + "_rejected"
        if env.paired:
            coverage = self._read_coverage()
            metrics["stair_paired_rollout"] = {
                "policies": metrics["learners"],
                "shared_rollout_windows": metrics["shared_rollout_windows"],
                "physical_transitions": metrics["shared_physical_transitions"],
                "minimum_adopted_per_policy": metrics["minimum_adopted_samples"],
                "adopted_by_cohort": coverage,
                "isolated_runtime_rows": len(env.skill.isolated_faults),
            }
            for name, stats in metrics["learners"].items():
                self.measurement.count(f"paired.ppo.{name}", stats["adopted_samples"])
            for name, total in (coverage or {}).items():
                self.measurement.count(f"paired.physical.{name}", total)
            if env.skill.fixed_every:
                metrics["stair_frozen_approach_episodes"] = [
                    dict(zip(env.course.fields, row, strict=True))
                    for row in env.skill.lesson.drain_frozen_counts()
                ]
        review = env.course.review(context.updates_used)
        if review is not None:
            metrics["stair_training_window"] = review
        if not env.paired and env.skill.level != env.course.level:
            env.skill.set_level(env.course.level)

    def _after_phase2a(self, context, metrics, rows):
        env = self.env
        course = env.course
        course.record(rows)
        update = context.updates_used + self.phase2a_source_updates
        advisory = self.phase2a_advisory or self.phase2a_source_updates > 0
        metrics["stair_phase2a"] = {
            "reward_terms_ended_sum": env.skill.progress.drain_components(),
            "updates": context.updates_used,
            "rollout": phase2_summary(dict(zip(course.fields, rows[course.level], strict=True))),
            **{k: v for k, v in self.ppo.mask_summary.items() if "KL" in k},
        }
        if self.phase2a_source_updates:
            metrics["stair_phase2a"].update(
                learner_updates=update,
                training_chain_updates=update + phase2.ENGINEERING_UPDATES,
            )
        if not self.first_optimization_verified:
            context.verify_first_update()
            self.first_optimization_verified = True
        if update == phase2.ENGINEERING_UPDATES:
            row = dict(zip(course.fields, course.window[0], strict=True))
            gate = phase2_smoke_review(phase2_summary(row))
            if advisory:
                gate["stops_training"] = False
            metrics["stair_phase2a"]["engineering_return_order"] = gate
            if not advisory and not gate["passed"]:
                context.limit_reason = "phase2a_engineering_return_order_" + gate["status"].lower()
        review = course.review(update)
        if review is not None:
            metrics["stair_training_window"] = review
        if env.skill.level != course.level:
            env.skill.set_level(course.level)
        if update in phase2.CHECKPOINT_REVIEWS:
            if advisory:
                metrics["stair_phase2a"]["checkpoint_review"] = {
                    "learner_update": update,
                    "stops_training": False,
                }
            else:
                context.limit_reason = f"phase2a_checkpoint_review_u{update}"

    def _read_coverage(self):
        if not self.env.skill.fixed_every:
            return None
        counts = self.env.skill.relay_sample_counts
        result = dict(
            zip(
                ("live_motion", "frozen_motion", "stair_live_approach", "stair_frozen_approach"),
                counts.cpu().tolist(),
                strict=True,
            )
        )
        counts.zero_()
        return result

    @staticmethod
    def learner_names(job):
        return ("motion", "stair") if relay.RUNTIME in job.assets else ()

    def completed_learners(self, update):
        if update != getattr(self, "pair_update_number", None):
            return ()
        return tuple(self.pair.completed)

    def _build_pair(self, *, resume_from):
        from dataclasses import replace

        from native_stand.artifacts.runtime_paths import execution_job
        from native_stand.experiments.config import job_from_record
        from native_stand.learning.ppo import assembly, supported
        from native_stand.learning.ppo.paired import PairedRollout
        from native_stand.students.resume import restore_rng

        from .stair_relay_admission import validate_paired_learner

        env = self.env
        pair_recipe = self.job.assets[relay.RUNTIME]["paired"]
        original = execution_job(job_from_record(env.motion_source_run["config"]))
        self.motion_job = replace(
            original,
            model=replace(
                original.model,
                critic_input=relay.MOTION_CRITIC_DIM,
                critic_privileged_version=relay.MOTION_CRITIC,
            ),
            observation=replace(original.observation, critic_dim=relay.MOTION_CRITIC_DIM),
            runtime=self.job.runtime,
            ppo=replace(
                original.ppo,
                critic_warmup_updates=0,
                learning_rate=pair_recipe["motion_actor_lr"],
            ),
        )
        prior = env.motion_source
        fresh = resume_from is None
        if fresh:
            # Actor/exploration/bank remain unchanged. The replaced value
            # contract requires a newly built Critic and Adam state.
            source = {**prior, "critic": assembly.build_critic(self.motion_job).state_dict()}
        else:
            source = validate_paired_learner(resume_from, prior, self.job)
        self.motion_ppo = supported.assemble_from_full(
            source, env.paired_observations()["motion"], self.motion_job, fresh=fresh
        )
        self.motion_ppo.measurement = self.ppo.measurement = self.measurement
        self.pair = PairedRollout(
            {"motion": self.motion_ppo, "stair": self.ppo},
            steps=self._steps_per_env,
            max_windows=pair_recipe["max_empty_rollouts"],
            measurement=self.measurement,
        )
        if not fresh:
            restore_rng(resume_from["training_rng"])

    def after_save(self, context, reference):
        env = self.env
        if not getattr(env, "paired", False) or env.skill.scene_level == env.course.level:
            return
        from native_stand.students.resume import restore_rng, rng_state

        if context.stop_requested():
            return  # This checkpoint already records the new geometry level.
        runtime, rng = env.runtime_state(), rng_state()
        env.core.close()
        env.core = None
        # An independent AppLauncher would create another PhysX; reuse this app.
        try:
            new = env.open_world(env.course.level)
            self.env = new
            new.load_runtime_state(runtime)
        finally:
            restore_rng(rng)

    def capture(self, context, counters):
        if self.phase2a_source_updates:
            learner_updates = counters["updates"] + self.phase2a_source_updates
            counters = {
                **counters,
                "learner_updates": learner_updates,
                "training_chain_updates": learner_updates + phase2.ENGINEERING_UPDATES,
            }
        state = super().capture(context, counters)
        state.update(
            stair_contract_sha256=self.binding,
            action_version=self.env.skill.action_version,
            interface_version=self.env.interface,
            critic_privileged_version=self.binding_fields["crit"],
            output_contract=self.env.output_contract,
            required_dependencies=self.env.references,
        )
        if self.env.inference_spec is not None:
            state["inference_spec"] = self.env.inference_spec.record()
        if self.env.paired:
            from native_stand.learning.ppo import assembly

            motion = assembly.capture_full(self.motion_ppo, counters=counters)
            prior = self.env.motion_source
            anchor = getattr(self.motion_ppo, "source_anchor", None)
            if anchor is not None:
                motion.update(
                    source_anchor_actor=anchor.teacher.state_dict(),
                    source_policy_retention=prior["source_policy_retention"],
                    source_anchor_runtime_state=anchor.state_dict(),
                )
            motion.update(
                critic_privileged_version=relay.MOTION_CRITIC,
                network_architecture={
                    **prior["network_architecture"],
                    "critic_input": relay.MOTION_CRITIC_DIM,
                },
                output_contract=prior["output_contract"],
                interface_version=prior["interface_version"],
                action_version=prior["action_version"],
                std_parameterization="log_std",
                warmup_updates_done=0,
                execution_timing=prior["execution_timing"],
            )
            state["paired_motion"] = motion
        return state
