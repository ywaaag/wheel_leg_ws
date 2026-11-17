"""Recovery uses the common PPO loop; only ended training episodes drive nominees."""

from __future__ import annotations

import copy
import os
from contextlib import nullcontext
from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, write_json
from native_stand.simulation.engine import GenericPPOAdapter


class RecoveryAdapter(GenericPPOAdapter):
    def __init__(self, backend):
        super().__init__(backend)
        self.readback = None
        self.leg_driven = False

    def build(self, context, stage, resume_from):
        super().build(context, stage, resume_from)
        adaptation = context.job.assets.get("reward_critic_adaptation")
        self._adaptation_done = 0
        self._adaptation_start = context.updates_used
        if adaptation:
            from .recovery_isaac.settle_lifecycle import VERSION

            if context.job.reward.version != VERSION or adaptation != {
                "version": VERSION,
                "updates": 5,
            }:
                raise ValueError("Explicit v9 five-update reward Critic adaptation")
            prior = self._loaded_payload.get("reward_critic_adaptation")
            if resume_from is not None and prior is None:
                raise ValueError("v9 resume missing reward Critic adaptation state")
            if prior is not None:
                if prior["version"] != VERSION or not 0 <= prior["completed"] <= 5:
                    raise ValueError("Reward Critic adaptation identity/progress")
                self._adaptation_done = prior["completed"]
            self._warmup = max(self._warmup, context.updates_used + 5 - self._adaptation_done)
        self.selection = context.job.diagnostics["training_candidate_selection"]
        self.leg_driven = context.job.reward.version == "recovery_leg_driven_low_wheel_v1"
        payload0 = self._loaded_payload
        self.readback = None
        if self.leg_driven:
            from native_stand.simulation.recovery_isaac.training_readback import TrainingReadback

            self.readback = TrainingReadback(context, self.env, self.ppo.actor)
        self.leg_review_history = copy.deepcopy(payload0.get("leg_driven_review_history", []))
        recipe = context.job.as_run_record()
        self.domain = json_digest(
            dict(
                contracts={
                    k: recipe[k]
                    for k in (
                        "model",
                        "observation",
                        "action",
                        "control",
                        "reward",
                        "curriculum",
                        "ppo",
                    )
                },
                course=recipe["assets"].get("recovery_standalone_course"),
                selection=self.selection,
                dependencies={
                    key: recipe["assets"][key]["sha256"]
                    for key in (
                        "recovery_training_contract",
                        "recovery_isaac_runtime",
                        "qualified_physical_BC_anchor",
                        "old_Recovery_action_prior",
                    )
                    if key in recipe["assets"]
                },
            )
        )
        self.recipe_transition = copy.deepcopy(payload0.get("recovery_recipe_transition"))
        old_candidates = payload0.get("training_candidates")
        if old_candidates and old_candidates.get("comparison_sha256") != self.domain:
            if resume_from is not None or context.job.initialization.mode != "full":
                raise ValueError(
                    "Recovery comparison-domain change requires explicit new-run full initialization"
                )
            ref = context.job.assets.get("recovery_recipe_transition")
            if not ref or file_sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("Recovery recipe transition identity required")
            from native_stand.artifacts.io import read_json

            transition = read_json(ref["path"])
            source = transition["source_checkpoint"]
            if (
                transition.get("version") != "recovery_full_recipe_transition_v1"
                or Path(source["path"]).resolve()
                != Path(context.job.initialization.checkpoint).resolve()
                or source["sha256"] != context.job.initialization.sha256
                or file_sha256(source["path"]) != source["sha256"]
                or transition["from_comparison_sha256"] != old_candidates["comparison_sha256"]
                or transition["to_reward_sha256"] != json_digest(recipe["reward"])
                or transition["to_curriculum_sha256"] != json_digest(recipe["curriculum"])
                or transition.get("fresh_physical_reset") is not True
            ):
                raise ValueError("Recovery recipe transition does not bind source and target")
            self.recipe_transition = copy.deepcopy(transition)
        if resume_from is None:
            # A new run initializes learning/course state, but its world starts
            # with no ended episodes. Source candidates/windows keep their
            # original run identity even when the recipe did not change.
            payload0 = dict(payload0)
            for key in (
                "training_candidates",
                "recovery_training_window",
                "recovery_pending_publication",
                "leg_driven_review_history",
                "recovery_episode_cursor",
            ):
                payload0.pop(key, None)
            self.leg_review_history = []
        payload = payload0
        self.legacy_unscoped = copy.deepcopy(
            payload.get("legacy_unscoped_completed_statistics", [])
        )
        if resume_from is not None and "recovery_episode_cursor" not in payload:
            # The old schema has no window boundaries. Preserve its ended rows
            # as UNKNOWN history, never silently assign them to a new window.
            self.legacy_unscoped = copy.deepcopy(self.env.env.completed)
            self.cursor = self.env.env.completed_count
        else:
            self.cursor = payload.get("recovery_episode_cursor", 0)
        self.window = copy.deepcopy(payload.get("recovery_training_window", {}))
        self.pending = copy.deepcopy(payload.get("recovery_pending_publication"))
        indexed = context.refs.candidate_index(context.run_dir.name)
        restored = payload.get("training_candidates")
        self.candidates = (
            indexed
            or copy.deepcopy(restored)
            or dict(
                version="recovery_own_hold_training_candidates_v1",
                comparison_sha256=self.domain,
                label="训练统计候选",
                independent_certificate=False,
                extra_simulation_steps=0,
                candidates_by_objective={"Swing": {}, "standing": {}},
                best_candidate=None,
                best_standing_candidate=None,
            )
        )
        if self.candidates["comparison_sha256"] != self.domain:
            raise ValueError("Recovery同run候选比较域不一致")
        for pool in self.candidates["candidates_by_objective"].values():
            for row in pool.values():
                if file_sha256(row["checkpoint"]) != row["sha256"]:
                    raise ValueError("Recovery候选身份不同")
        if (
            indexed is None
            and restored is not None
            and self.pending is None
            and any(self.candidates["candidates_by_objective"].values())
        ):
            # A relocated checkpoint carries its mapped candidate paths. Acquire
            # their references before any later checkpoint rotation can run.
            self.candidates = context.refs.publish_candidates(context.run_dir.name, self.candidates)
        if self.pending is not None:
            self.after_save(
                context,
                dict(
                    checkpoint=str(resume_from.path),
                    sha256=resume_from.sha256,
                    update=self.pending["end_update"],
                ),
            )

    def observe_transition(self, outcome):
        if self.readback is not None:
            self.readback.step(outcome)

    def update_once(self, context, index):
        if self.readback is not None:
            self.readback.before_update(
                self.ppo, allow_actor=context.updates_used + 1 > self._warmup
            )
        return super().update_once(context, index)

    def after_update(self, context, index, metrics):
        if self.readback is not None:
            self.readback.after_update(self.ppo)
        timer = getattr(self, "measurement", None)
        with timer.section("course_statistics", synchronize=False) if timer else nullcontext():
            return self._consume_completed(context, index, metrics)

    def _consume_completed(self, context, index, metrics):
        env = self.env.env
        first = env.completed_count - len(env.completed)
        if self.cursor < first or self.cursor > env.completed_count:
            raise ValueError("Recovery结束统计游标越界；不能丢失行为证据")
        for row in env.completed[self.cursor - first :]:
            import math

            if (
                any(
                    not math.isfinite(row[k]) or row[k] < 0
                    for k in ("student_seconds", "teacher_seconds", "DR_strength")
                )
                or row["steps"] <= 0
            ):
                raise ValueError("Recovery训练回合统计损坏")
            objective = "Swing" if row["group"] == "full_Swing" else "standing"
            key = json_digest(
                [
                    objective,
                    row["group"],
                    row["nominal_anchor"],
                    row["command_height_m"],
                    row["height_dynamic"],
                    row["DR_strength"],
                ]
            )
            if self.leg_driven:
                key = json_digest(
                    [key, row["leg_driven"]["course_level"], row["leg_driven"]["initial_phase"]]
                )
            aggregate = self.window.setdefault(
                key,
                dict(
                    objective=objective,
                    ended=0,
                    student_success=0,
                    student_seconds=0.0,
                    teacher_seconds=0.0,
                    quality=0,
                    condition={
                        k: row[k]
                        for k in (
                            "group",
                            "nominal_anchor",
                            "command_height_m",
                            "height_dynamic",
                            "DR_strength",
                        )
                    },
                ),
            )
            if self.leg_driven:
                info = row["leg_driven"]
                aggregate["condition"].update(
                    course_level=info["course_level"], initial_phase=info["initial_phase"]
                )
                aggregate["phase_progress_sum"] = aggregate.get("phase_progress_sum", 0.0) + max(
                    0, info["final_phase"] - info["initial_phase"]
                )
                aggregate["continuous_progress_sum"] = (
                    aggregate.get("continuous_progress_sum", 0.0)
                    + max(0, info["final_phase"] - info["initial_phase"])
                    + info.get("progress", 0.0)
                )
                aggregate["phase_reached"] = aggregate.get("phase_reached", [0, 0, 0, 0])
                aggregate["phase_reached"][info["final_phase"]] += 1
                aggregate["wheel_rms_sum"] = aggregate.get("wheel_rms_sum", 0.0) + max(
                    info["wheel_rms"]
                )
                aggregate["sequence_applicable"] = (
                    info.get("coordination") != "overlap_short_turn_v1"
                )
                aggregate["sequence_valid"] = aggregate.get("sequence_valid", 0) + int(
                    info["sequence_valid"] is True
                )
                aggregate["reconfiguration_completed"] = aggregate.get(
                    "reconfiguration_completed", 0
                ) + int(info.get("reconfiguration_completed", False))
                aggregate["wheel_peak_max"] = max(
                    aggregate.get("wheel_peak_max", 0.0), max(info["wheel_peak"])
                )
                aggregate["wheel_rms_max"] = max(
                    aggregate.get("wheel_rms_max", 0.0), max(info["wheel_rms"])
                )
                aggregate["tilt_peak_max_rad"] = max(
                    aggregate.get("tilt_peak_max_rad", 0.0), info["tilt_peak_rad"]
                )
            aggregate["ended"] += 1
            aggregate["student_success"] += int(
                row["success"] is True and row["teacher_seconds"] == 0
            )
            aggregate["student_seconds"] += row["student_seconds"]
            aggregate["teacher_seconds"] += row["teacher_seconds"]
            aggregate["quality"] += int(
                row["leg_driven"]["quality"] if self.leg_driven else row["physical_quality"] is True
            )
        self.cursor = env.completed_count
        if context.updates_used % self.selection["every_updates"] == 0:
            self.pending = dict(
                end_update=context.updates_used,
                episode_cursor=self.cursor,
                comparison_sha256=self.domain,
                rows=copy.deepcopy(self.window),
            )
            if self.leg_driven:
                from native_stand.tasks.recovery.leg_driven import review_window

                level = env.courses[0].stage
                record, advance, plateau = review_window(
                    list(self.window.values()), level, self.leg_review_history
                )
                record["through_update"] = context.updates_used
                self.leg_review_history.append(record)
                metrics["leg_driven_review"] = record
                write_json(
                    context.run_dir / "leg_driven_course.json",
                    dict(history=self.leg_review_history, level=level + int(advance)),
                )
                if advance:
                    for course in env.courses:
                        course.stage = level + 1
                if plateau:
                    from native_stand.experiments.state import write_stop_request

                    write_stop_request(
                        context.run_dir,
                        reason="leg_driven_five_windows_without_improvement",
                        requester="Recovery course",
                    )
            self.window = {}

    def capture(self, context, counters):
        result = super().capture(context, counters)
        from .recovery_isaac.bindings import training_dependencies

        result["required_dependencies"] = training_dependencies(self.job)
        if self.job.assets.get("reward_critic_adaptation"):
            from .recovery_isaac.settle_lifecycle import VERSION

            result["reward_critic_adaptation"] = dict(
                version=VERSION,
                completed=min(
                    5, self._adaptation_done + int(counters["updates"]) - self._adaptation_start
                ),
            )
        result.update(
            recovery_recipe_transition=copy.deepcopy(self.recipe_transition),
            legacy_unscoped_completed_statistics=copy.deepcopy(self.legacy_unscoped),
            recovery_episode_cursor=self.cursor,
            recovery_training_window=copy.deepcopy(self.window),
            recovery_pending_publication=copy.deepcopy(self.pending),
            training_candidates=copy.deepcopy(self.candidates),
            leg_driven_review_history=copy.deepcopy(self.leg_review_history),
        )
        return result

    def after_save(self, context, reference):
        timer = getattr(self, "measurement", None)
        with (
            timer.section("candidate_references_views", synchronize=False)
            if timer
            else nullcontext()
        ):
            return self._publish_candidates(context, reference)

    def _publish_candidates(self, context, reference):
        if self.pending is None:
            return
        if reference["update"] != self.pending["end_update"]:
            raise ValueError("Recovery窗口与checkpoint更新不同")
        current = context.refs.candidate_index(context.run_dir.name) or self.candidates
        if current.get("last_review", {}).get("window") != self.pending:
            result = copy.deepcopy(current)
            for key, row in self.pending["rows"].items():
                if (
                    row["ended"] < self.selection["minimum_ended"]
                    or not row["student_success"]
                    or row["teacher_seconds"]
                ):
                    continue
                if self.leg_driven and (
                    row["objective"] != "Swing"
                    or row["student_success"] / row["ended"] < 0.95
                    or row["quality"] / row["ended"] < 0.9
                    or (
                        row.get("sequence_applicable") is not False
                        and row.get("sequence_valid", 0) / row["ended"] < 0.98
                    )
                ):
                    continue
                rank = [row["student_success"] / row["ended"], row["quality"] / row["ended"]]
                if self.leg_driven:
                    rank = [row["condition"]["course_level"], *rank]
                pool = result["candidates_by_objective"][row["objective"]]
                if key not in pool or rank > pool[key]["evidence"]["rank"]:
                    pool[key] = dict(
                        reference,
                        objective=row["objective"],
                        label="训练统计候选",
                        independent_certificate=False,
                        evidence=dict(row, rank=rank, window=self.pending),
                    )
            for objective, field in [
                ("Swing", "best_candidate"),
                ("standing", "best_standing_candidate"),
            ]:
                pool = result["candidates_by_objective"][objective]
                result[field] = (
                    max(pool.values(), key=lambda x: x["evidence"]["rank"]) if pool else None
                )
            result["last_review"] = dict(
                through_update=self.pending["end_update"], window=self.pending, checkpoint=reference
            )
            current = context.refs.publish_candidates(context.run_dir.name, result)
        self.candidates = current
        write_json(context.run_dir / "training_candidates.json", current)
        context.store.update(writer_pid=os.getpid(), training_candidates=current)
        self.pending = None
