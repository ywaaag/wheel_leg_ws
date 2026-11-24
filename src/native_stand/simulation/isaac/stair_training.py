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

from native_stand.artifacts.io import json_digest, read_json, write_json
from native_stand.artifacts.model_refs import ModelReference, register_dependencies
from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
from native_stand.simulation.engine import GenericPPOAdapter
from native_stand.tasks.stair.action import output_contract
from native_stand.tasks.stair.course import Course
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
)

from .observability import section
from .stair_backend import (
    ATOMIC_BUDGET_KEY,
    CONTINUATION_KEY,
    tread_continuation,
    validate_tread_source,
)
from .stair_skill import StairStepFault


class TrainingEnvironment:
    infinite_horizon = False

    def __init__(self, core, app, skill, framework, references, motion_source, *, job=None):
        self.core, self.app, self.skill = core, app, skill
        self.framework, self.references = framework, references
        self.num_envs = core.num_envs
        self.course = Course(skill.progress.course_version)
        self.inference_spec = None
        self.interface = INTERFACE
        self.history = None
        self.atomic_task = None
        self.steps_to_observation_check = None
        mode = None if job is None else job.assets.get(CONTINUATION_KEY, {}).get("mode")
        self.full_execution_continuation = mode in ROLLING_FULL_CONTINUATIONS
        transition = ROLLING_REWARD_TRANSITIONS.get(mode)
        self.reward_change_continuation = transition is not None
        self.source_course_version = (
            REWARD_CONTRACTS[transition[0]][0] if transition else self.course.version
        )
        if skill.action_version == ATOMIC_ACTION:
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
        if self.skill.action_version == ATOMIC_ACTION:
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
        return value

    def observations(self):
        return self._obs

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
            self.core.close()
        finally:
            self.app.close()


class StairAdapter(GenericPPOAdapter):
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
        if full_execution:
            target = Path(context.job.assets[CONTINUATION_KEY]["target_run"]).resolve()
            if target != context.run_dir.resolve():
                raise ValueError("Stair full continuation is assigned to a different run")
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
        try:
            super().build(context, stage, resume_from)
        except StairStepFault as fault:
            self.write_fault(context, fault)
            raise
        self.ppo.critic_control_only = True
        self.binding_fields = {
            "dependencies": {name: ref["sha256"] for name, ref in self.env.references.items()},
            "actor_fields": (
                ACTOR_FIELDS
                if self.env.inference_spec is None
                else self.env.inference_spec.input_contract
            ),
            "crit": CRITIC,
            "privileged_fields": PRIVILEGED_FIELDS,
        }
        solver = context.job.assets.get("stair_impact_solver")
        if solver is not None:
            self.binding_fields["impact_solver"] = solver
        self.binding = json_digest({**self.binding_fields, "output": self.env.output_contract})
        if resume_from is not None and payload.get("stair_contract_sha256") != self.binding:
            raise ValueError("Stair resume physical/observation/approach policy identity differs")
        refs = self.env.references
        ancestry = {}
        if self.env.skill.action_version == ATOMIC_ACTION:
            ancestry = {
                "actor_initialization": refs["atomic_stair_seed"],
                "old_budget_transfer": context.job.assets[ATOMIC_BUDGET_KEY],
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
                validate_tread_source(continuation, source, refs)
                old_output = (
                    self.env.output_contract
                    if full_execution
                    else output_contract(
                        self.env.output_contract["center_definition"], source["action_version"]
                    )
                )
                fields = {**self.binding_fields, "output": old_output}
                if source["action_version"] == ACTION:
                    fields.pop("impact_solver", None)
                source_binding = json_digest(fields)
                if (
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
                    "source_course_restored": full_execution,
                    **({"source_partial_window_carried": False} if full_execution else {}),
                    **(
                        {"source_course_confirmation_carried": False}
                        if mode in ROLLING_REWARD_TRANSITIONS
                        else {}
                    ),
                }
            }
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
                    reason="Frozen blind approach, never optimized by Stair",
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
                "critic_input": CRITIC_DIM,
                "critic_privileged_fields": PRIVILEGED_FIELDS,
                "motion_controller": motion,
                "physics": self.env.core.motion_stair_readback,
                "framework": self.env.framework,
                "prefix_is_optimizer_data": False,
                "physics_restored": False,
                **ancestry,
            },
        )

    def update_once(self, context, index):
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
        rows = env.skill.progress.drain_counts()
        env.course.record(rows)
        if not self.first_optimization_verified:
            if env.skill.progress.edge_catch:
                metrics["stair_contact_pairs"] = env.core.motion_stair_readback.get("contact_pairs")
            context.verify_first_update()
            self.first_optimization_verified = True
        metrics["stair_ended_episodes"] = [
            dict(zip(env.course.fields, row, strict=True)) for row in rows
        ]
        review = env.course.review(context.updates_used)
        if review is not None:
            metrics["stair_training_window"] = review
        if env.skill.level != env.course.level:
            env.skill.set_level(env.course.level)

    def capture(self, context, counters):
        state = super().capture(context, counters)
        state.update(
            stair_contract_sha256=self.binding,
            action_version=self.env.skill.action_version,
            interface_version=self.env.interface,
            critic_privileged_version=CRITIC,
            output_contract=self.env.output_contract,
            required_dependencies=self.env.references,
        )
        if self.env.inference_spec is not None:
            state["inference_spec"] = self.env.inference_spec.record()
        return state
