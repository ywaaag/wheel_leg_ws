"""Adapt Stair's physical transitions to the existing controlled PPO and artifacts."""

from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
from tensordict import TensorDict

from native_stand.artifacts.io import json_digest, write_json
from native_stand.artifacts.model_refs import ModelReference, register_dependencies
from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
from native_stand.simulation.engine import GenericPPOAdapter
from native_stand.tasks.stair.course import Course
from native_stand.tasks.stair.observations import ACTOR_FIELDS, PRIVILEGED_FIELDS
from native_stand.tasks.stair.spec import (
    ACTION,
    ACTOR_DIM,
    APPROACH_HEIGHT,
    APPROACH_SECONDS,
    CENTER_HOLD_SECONDS,
    CENTER_RAMP_SECONDS,
    CHANNELS,
    CRITIC,
    CRITIC_DIM,
    INTERFACE,
    POLICY_DT,
    STAND_HEIGHT,
    TARGET_BLEND_SECONDS,
)

from .stair_backend import CONTINUATION_KEY, tread_continuation, validate_tread_source
from .stair_skill import StairStepFault


class TrainingEnvironment:
    infinite_horizon = False

    def __init__(self, core, app, skill, framework, references, motion_source):
        self.core, self.app, self.skill = core, app, skill
        self.framework, self.references = framework, references
        self.num_envs = core.num_envs
        self.course = Course(skill.progress.course_version)
        self.output_contract = {
            "action_version": ACTION,
            "input_version": INTERFACE,
            "output_order_model": list(CHANNELS),
            "leg_halfwidth_rad": 0.50,
            "wheel_halfwidth_rad_s": 80.0,
            "center_definition": motion_source["output_contract"],
            "center_schedule": {
                "entry_m": APPROACH_HEIGHT,
                "standing_m": STAND_HEIGHT,
                "hold_s": CENTER_HOLD_SECONDS,
                "ramp_s": CENTER_RAMP_SECONDS,
                "height_reference": "root_relative_to_support_surface",
            },
            "handoff_blend_seconds": TARGET_BLEND_SECONDS,
            "previous_source": "actual_locally_adopted_target",
        }
        core.student_fault_diagnostics_enabled = False
        core.curriculum_training = True
        core.select_initial_family("motion_native_normal", "train")
        self.reset()

    def reset(self):
        self._obs = self._pack(self.core.reset()[0])

    def _pack(self, obs):
        value = TensorDict(
            {
                ACTOR_KEY: self.skill.actor_input(obs[ACTOR_KEY]),
                CRITIC_KEY: obs[CRITIC_KEY],
                CONTROL_KEY: self.core.actor_valid_pre()[:, None],
            },
            batch_size=[self.num_envs],
        )
        return value

    def observations(self):
        return self._obs

    def step(self, actions):
        obs, rewards, terminated, truncated, _ = self.core.step(actions)
        self._obs = self._pack(obs)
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
            "version": INTERFACE,
            "course": self.course.state_dict(),
            "reset_counters": self.core.identified_dr.episodes.detach().cpu().clone(),
            "physical_resume": False,
        }

    def load_runtime_state(self, state):
        counter = state["reset_counters"]
        if (
            state["version"] != INTERFACE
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

    def close(self):
        try:
            self.core.close()
        finally:
            self.app.close()


class StairAdapter(GenericPPOAdapter):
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
        seed = context.job.runtime.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        payload = getattr(resume_from, "payload", None)
        self.first_optimization_verified = False
        continuation = tread_continuation(context.job)
        if resume_from is not None and (
            not payload
            or payload.get("interface_version") != INTERFACE
            or payload.get("action_version") != ACTION
            or "runtime_state" not in payload
        ):
            raise ValueError("Only a complete same-run Stair learner can resume")
        try:
            super().build(context, stage, resume_from)
        except StairStepFault as fault:
            self.write_fault(context, fault)
            raise
        self.ppo.critic_control_only = True
        self.binding = json_digest(
            {
                "output": self.env.output_contract,
                "dependencies": {name: ref["sha256"] for name, ref in self.env.references.items()},
                "actor_fields": ACTOR_FIELDS,
                "crit": CRITIC,
                "privileged_fields": PRIVILEGED_FIELDS,
            }
        )
        if resume_from is not None and payload.get("stair_contract_sha256") != self.binding:
            raise ValueError("Stair resume physical/observation/approach policy identity differs")
        refs = self.env.references
        ancestry = {}
        if continuation is not None:
            _, previous, evidence = continuation
            if resume_from is None:
                source = self._loaded_payload
                validate_tread_source(continuation, source, refs)
                if source.get("stair_contract_sha256") != self.binding:
                    raise ValueError("Stair continuation output or observation contract differs")
            ancestry = {
                "reward_continuation": {
                    **evidence,
                    "mode": context.job.assets[CONTINUATION_KEY].get("mode", "reward_transition"),
                    "previous_checkpoint": previous["latest_model"],
                    "previous_updates_charged": previous["updates_used"],
                    "charged_without_checkpoint": previous["updates_used"]
                    - previous["latest_model"]["update"],
                    "allocated_updates": context.job.limits.formal_updates,
                    "source_course_restored": False,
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
                "actor_input": ACTOR_DIM,
                "actor_fields": ACTOR_FIELDS,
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
            with self.measurement.section("stair_approach_catchup"):
                prime_steps = self.env.prepare_rollout()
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
        return metrics

    def after_update(self, context, index, metrics):
        env = self.env
        rows = env.skill.progress.drain_counts()
        env.course.record(rows)
        if not self.first_optimization_verified:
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
            action_version=ACTION,
            interface_version=INTERFACE,
            critic_privileged_version=CRITIC,
            output_contract=self.env.output_contract,
            required_dependencies=self.env.references,
        )
        return state
