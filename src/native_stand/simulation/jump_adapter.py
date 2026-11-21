"""Jump post-update evidence and publication; rollout/math stay in common adapter."""

import copy
import os
import resource
from dataclasses import asdict
from functools import partial
from inspect import signature
from pathlib import Path

from native_stand.artifacts.io import json_digest, write_json
from native_stand.simulation.engine import GenericPPOAdapter
from native_stand.tasks.jump.skill_course import COMPLETE
from native_stand.tasks.jump.unified import VERSION

BOUNDED_STATISTICS = "cohort_sufficient_statistics_v1"


class JumpAdapter(GenericPPOAdapter):
    def build(self, context, stage, resume_from):
        from .jump_backend import make_measured_env

        # The public driver owns measurement. Inject through its existing
        # optional factory boundary; custom/script factories retain their API.
        if "measurement" in signature(self.backend.make_env).parameters:
            self.backend.make_measured_env = partial(
                make_measured_env, factory=self.backend.make_env
            )
        self.pending = None
        self.bounded_statistics = context.job.assets.get("jump_statistics") == BOUNDED_STATISTICS
        course = context.job.assets.get("jump_course", {}).get("config", {})
        self.track_complete = bool(course.get("landing_complete_every"))
        self.accumulator = {}
        super().build(context, stage, resume_from)
        from native_stand.artifacts.io import file_sha256
        from native_stand.artifacts.model_refs import ModelReference

        registered = set()
        references = []
        for env in self.env.envs:
            binding = env.plant.binding
            key = (binding["path"], binding["sha256"])
            if key in registered:
                continue
            registered.add(key)
            for path, sha in binding["sources"].items():
                references.append(
                    ModelReference(sha, path, ("control",), context.run_dir.name, kind="C_source")
                )
            references.append(
                ModelReference(
                    binding["sha256"],
                    binding["path"],
                    ("control",),
                    context.run_dir.name,
                    kind="C_library",
                )
            )
            manifest = str(Path(binding["path"]).with_suffix(".json"))
            references.append(
                ModelReference(
                    file_sha256(manifest),
                    manifest,
                    ("control",),
                    context.run_dir.name,
                    kind="C_build",
                )
            )
        context.refs.register_many(references)
        domain = dict(
            contract=context.job.assets["jump_contract_data"],
            schema=context.job.assets["jump_critic_schema"],
            execution=context.job.assets["jump_bindings"],
            course=context.job.assets["jump_course"],
            reward=context.job.reward.version,
        )
        from native_stand.tasks.jump.outcome import attempt_entry, controller_record

        if attempt_entry(context.job):
            domain["controller"] = controller_record(context.job)
        self.domain = json_digest(domain)
        self.candidates = context.refs.candidate_index(context.run_dir.name) or dict(
            version=VERSION,
            comparison_sha256=self.domain,
            label="训练统计候选",
            independent_certificate=False,
            extra_simulation_steps=0,
            candidates_by_objective={"balance": {}, "landing_only": {}, "active_jump": {}},
            best_candidate=None,
            best_standing_candidate=None,
        )
        if self.candidates["comparison_sha256"] != self.domain:
            raise ValueError("Jump候选比较域不同")
        for pool in self.candidates["candidates_by_objective"].values():
            for row in pool.values():
                if file_sha256(row["checkpoint"]) != row["sha256"]:
                    raise ValueError("Jump候选文件身份不同")
        write_json(context.run_dir / "training_candidates.json", self.candidates)
        context.store.update(writer_pid=os.getpid(), training_candidates=self.candidates)
        self.cursor = 0
        self.metrics_cursor = 0
        payload = getattr(resume_from, "payload", resume_from) or {}
        if resume_from is not None:
            if self.bounded_statistics:
                if payload.get("jump_statistics_version") != BOUNDED_STATISTICS:
                    raise ValueError("Jump bounded statistics resume version differs")
                self.accumulator = copy.deepcopy(payload["jump_candidate_accumulator"])
                self.window_start = payload["jump_candidate_window_start"]
            self.cursor = payload["jump_consumed_episode"]
            self.metrics_cursor = self.env.serial
            self.pending = payload.get("jump_pending_publication")
            if self.pending is not None:
                self.after_save(
                    context,
                    dict(
                        checkpoint=str(resume_from.path),
                        sha256=resume_from.sha256,
                        update=self.pending["end_update"],
                    ),
                )

    def after_update(self, context, index, metrics):
        rows = [r for r in self.env.completed if r["id"] > self.metrics_cursor]
        self.metrics_cursor = self.env.serial
        metrics["jump_episode_window"] = episode_metrics(
            rows, track_complete=getattr(self, "track_complete", False)
        )
        if hasattr(self.env, "device_phase_seconds"):
            metrics["jump_phase_seconds"] = dict(
                zip(
                    (
                        "IDLE",
                        "CROUCH",
                        "PUSH",
                        "FLIGHT",
                        "LAND",
                        "SETTLE",
                        "CONFIRM",
                        "COOLDOWN",
                        "FAULT",
                        "BALANCE",
                    ),
                    self.env.device_phase_seconds.sum(0).cpu().tolist(),
                    strict=True,
                )
            )
            self.env.device_phase_seconds.zero_()
        if self.measurement.enabled:
            # Linux runtime: ru_maxrss is KiB. Report once per update, never
            # read process files or synchronize the physical hot path.
            self.measurement.count(
                "jump_host_peak_rss_bytes",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            )
            for name in ("valid_actor_samples", "invalid_actor_samples"):
                self.measurement.count("jump_" + name, self.ppo.mask_summary.get(name, 0))
            if self.job.runtime.device.startswith("cuda"):
                import torch

                # Allocator counters are host metadata; no GPU synchronization.
                # This is Torch memory, not the PhysX/NVML process total.
                metrics.update(
                    peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(
                        self.job.runtime.device
                    ),
                    peak_memory_reserved_bytes=torch.cuda.max_memory_reserved(
                        self.job.runtime.device
                    ),
                )
        with self.measurement.section("jump_candidate_summary", synchronize=False):
            self._after_update(context, index, metrics)

    def _after_update(self, context, index, metrics):
        if getattr(self, "bounded_statistics", False):
            rows = [r for r in self.env.completed if r["id"] > self.cursor]
            accumulate_cohorts(
                self.accumulator, rows, track_complete=getattr(self, "track_complete", False)
            )
            first = self.cursor + 1
            self.cursor = self.env.serial
            # Only sufficient statistics enter checkpoints and the shared model
            # index. Every failed episode remains in exact denominators; retain
            # bounded examples instead of copying a million full rows per save.
            self.env.completed[:] = [r for r in self.env.completed if r["id"] > self.cursor]
            if not hasattr(self, "window_start"):
                self.window_start = first
            if context.updates_used % 100:
                return
            self.pending = dict(
                start_episode=self.window_start,
                end_episode=self.env.serial,
                end_update=context.updates_used,
                cohorts=copy.deepcopy(self.accumulator),
                comparison_sha256=self.domain,
                selection=self.env.envs[0].course.config.record(),
                statistics=BOUNDED_STATISTICS,
            )
            self.accumulator.clear()
            self.window_start = self.cursor + 1
            return
        if context.updates_used % 100:
            return
        rows = [r for r in self.env.completed if r["id"] > self.cursor]
        self.pending = dict(
            start_episode=self.cursor + 1,
            end_episode=self.env.serial,
            end_update=context.updates_used,
            rows=copy.deepcopy(rows),
            comparison_sha256=self.domain,
            selection=asdict(self.env.envs[0].course.config),
        )
        self.cursor = self.env.serial
        # Pending publication now owns the consumed summaries; unconsumed rows
        # remain in the batch until this exact window has been captured.
        self.env.completed[:] = [r for r in self.env.completed if r["id"] > self.cursor]

    def capture(self, context, counters):
        value = super().capture(context, counters)
        value.update(
            jump_consumed_episode=self.cursor,
            jump_pending_publication=copy.deepcopy(self.pending),
            training_candidates=copy.deepcopy(self.candidates),
        )
        if getattr(self, "bounded_statistics", False):
            value.update(
                jump_statistics_version=BOUNDED_STATISTICS,
                jump_candidate_accumulator=copy.deepcopy(self.accumulator),
                jump_candidate_window_start=getattr(self, "window_start", self.cursor + 1),
            )
        return value

    def after_save(self, context, reference):
        with self.measurement.section("jump_candidate_publication", synchronize=False):
            self._after_save(context, reference)

    def _after_save(self, context, reference):
        if self.pending is not None:
            candidates = _publish_window(
                reference, context.run_dir, context.refs, self.pending, self.candidates
            )
            self.accept_checkpoint_publication(context, reference, candidates)

    def checkpoint_publication(self, context, state):
        pending = state["jump_pending_publication"]
        if pending is None:
            return None, ()
        previous = state["training_candidates"]
        publish = partial(
            _publish_window,
            run=context.run_dir,
            refs=context.refs,
            pending=pending,
            fallback=previous,
        )
        still_visible = {
            row["checkpoint"]
            for pool in previous["candidates_by_objective"].values()
            for row in pool.values()
        }
        return publish, still_visible

    def accept_checkpoint_publication(self, context, reference, candidates):
        if self.pending is None or self.pending["end_update"] != reference["update"]:
            raise ValueError("Jump统计窗口/保存点不同")
        context.store.update(writer_pid=os.getpid(), training_candidates=candidates)
        self.candidates, self.pending = candidates, None


def _publish_window(reference, run, refs, pending, fallback):
    if pending["end_update"] != reference["update"]:
        raise ValueError("Jump统计窗口/保存点不同")
    current = refs.candidate_index(run.name) or fallback
    if (current.get("last_review") or {}).get("window") != pending:
        current = refs.publish_candidates(run.name, consider(current, pending, reference))
    write_json(run / "training_candidates.json", current)
    return current


def consider(index, window, reference):
    if window.get("statistics") == BOUNDED_STATISTICS:
        return consider_cohorts(index, window, reference)
    result = copy.deepcopy(index)
    config = window["selection"]
    groups = {
        tuple(r["request"][key] for key in ("plant_id", "DR_id", "level", "generation"))
        for r in window["rows"]
    }
    for group in groups:
        grouped = [
            r
            for r in window["rows"]
            if tuple(r["request"][key] for key in ("plant_id", "DR_id", "level", "generation"))
            == group
        ]
        for kind, objective in [
            ("landing_only", "landing_only"),
            ("ground_active_jump", "active_jump"),
            (None, "balance"),
        ]:
            rows = [r for r in grouped if kind is None or r["request"]["kind"] == kind]
            if len(rows) < config["window_episodes"]:
                continue
            if objective == "balance":
                known = [r for r in rows if r["balance_seconds"] >= 1.0 or r["fault"]]
                if len(known) < config["window_episodes"]:
                    continue
                fraction = sum(
                    r["balance_good_seconds"] / r["balance_seconds"]
                    if r["balance_seconds"] >= 1.0 and not r["fault"]
                    else 0.0
                    for r in known
                ) / len(known)
                rows = known
            else:
                fraction = sum(r["success"] for r in rows) / len(rows)
            fault = sum(r["fault"] for r in rows) / len(rows)
            threshold = (
                config["pass_fraction"]
                if objective == "active_jump"
                else config["landing_pass_fraction"]
            )
            if fraction < threshold or fault >= config["maximum_fault_fraction"]:
                continue
            rank = [fraction, -fault]
            key = json_digest(group)
            pool = result["candidates_by_objective"][objective]
            if key not in pool or rank > pool[key]["rank"]:
                pool[key] = dict(
                    reference,
                    rank=rank,
                    window=window,
                    cohort=list(group),
                    label="训练统计候选",
                    independent_certificate=False,
                    extra_simulation_steps=0,
                )
    result["last_review"] = dict(
        through_update=reference["update"], checkpoint=reference, window=window
    )
    return result


def accumulate_cohorts(accumulator, rows, *, track_complete=False):
    """Exact counts and balance mean contributions, grouped by the same domain."""
    for row in rows:
        group = [row["request"][key] for key in ("plant_id", "DR_id", "level", "generation")]
        cohort = accumulator.setdefault(
            json_digest(group), dict(cohort=group, pools={}, examples=[])
        )
        if len(cohort["examples"]) < 3:
            cohort["examples"].append(copy.deepcopy(row))
        kind = row["request"]["kind"]
        objectives = (kind, "balance")
        if track_complete and kind == "ground_active_jump" and row["objective"] == COMPLETE:
            objectives += ("complete_active",)
        for objective in objectives:
            if objective == "balance":
                if row["balance_seconds"] < 1 and not row["fault"]:
                    continue
                success = (
                    row["balance_good_seconds"] / row["balance_seconds"]
                    if row["balance_seconds"] >= 1 and not row["fault"]
                    else 0.0
                )
            else:
                success = int(row["success"])
            pool = cohort["pools"].setdefault(
                objective, dict(episodes=0, success_sum=0.0, faults=0)
            )
            pool["episodes"] += 1
            pool["success_sum"] += success
            pool["faults"] += int(row["fault"])


def consider_cohorts(index, window, reference):
    result = copy.deepcopy(index)
    config = window["selection"]
    active = "complete_active" if config.get("landing_complete_every") else "ground_active_jump"
    for key, group in window["cohorts"].items():
        for kind, objective in (
            (active, "active_jump"),
            ("landing_only", "landing_only"),
            ("balance", "balance"),
        ):
            pool = group["pools"].get(kind)
            if pool is None or pool["episodes"] < config["window_episodes"]:
                continue
            fraction = pool["success_sum"] / pool["episodes"]
            fault = pool["faults"] / pool["episodes"]
            threshold = (
                config["pass_fraction"]
                if objective == "active_jump"
                else config["landing_pass_fraction"]
            )
            if fraction < threshold or fault >= config["maximum_fault_fraction"]:
                continue
            rank = [fraction, -fault]
            candidates = result["candidates_by_objective"][objective]
            if key not in candidates or rank > candidates[key]["rank"]:
                candidates[key] = dict(
                    reference,
                    rank=rank,
                    window=window,
                    cohort=group["cohort"],
                    label="训练统计候选",
                    independent_certificate=False,
                    extra_simulation_steps=0,
                )
    result["last_review"] = dict(
        through_update=reference["update"], checkpoint=reference, window=window
    )
    return result


def episode_metrics(rows, *, track_complete=False):
    """Normal PPO completed episodes only; early failures stay in denominators."""
    result = {}
    for kind in ("ground_active_jump", "landing_only"):
        group = [row for row in rows if row["request"]["kind"] == kind]
        count = len(group)
        result[kind] = dict(
            episodes=count,
            successes=sum(r["success"] for r in group),
            course_successes=sum(r.get("course_success", r["success"]) for r in group),
            objectives=dict(
                (str(k), sum(r.get("objective", 2) == k for r in group)) for k in (0, 1, 2)
            ),
            faults=sum(r["fault"] for r in group),
            requested=sum(r.get("C_requests", 0) > 0 for r in group),
            accepted=sum(r.get("C_accepted_jumps", 0) > 0 for r in group),
            actual_takeoffs=sum(r.get("actual_takeoff", False) for r in group),
            push_seen=sum(r.get("push_seen", False) for r in group),
            apex_seen=sum(r.get("apex_seen", False) for r in group),
            landing_stable=sum(r.get("landing_stable", False) for r in group),
            maximum_COM_rise_m=max((r.get("COM_rise_m", 0.0) for r in group), default=0.0),
            mean_control_s=sum(r["jump_control_s"] for r in group) / count if count else None,
        )
        if track_complete and kind == "ground_active_jump":
            complete = [r for r in group if r["objective"] == COMPLETE]
            result[kind]["complete_trials"] = dict(
                episodes=len(complete),
                practice=sum(bool(r["request"].get("complete_practice")) for r in complete),
                actual_takeoffs=sum(r.get("actual_takeoff", False) for r in complete),
                landing_stable=sum(r.get("landing_stable", False) for r in complete),
                successes=sum(r["success"] for r in complete),
                faults=sum(r["fault"] for r in complete),
                timeouts=sum(r.get("reason") == "task_timeout" for r in complete),
            )
        if any("terminal_motion" in r for r in group):
            from collections import Counter

            result[kind]["failure_kinds"] = dict(
                Counter(r.get("failure_kind") for r in group if r.get("failure_kind"))
            )
            result[kind]["C_fault_codes"] = dict(
                Counter(str(r["C_fault_code"]) for r in group if r.get("C_fault_code"))
            )
            result[kind]["terminal_motion_maximum"] = {
                key: max((r["terminal_motion"][key] for r in group), default=0.0)
                for key in ("horizontal_speed_m_s", "body_omega_rad_s")
            }
        landing = [r for r in group if "landing_training" in r and r.get("objective") != 0]
        if landing:
            result[kind]["landing_training"] = dict(
                episodes=len(landing),
                takeoff_level_practice=sum(
                    r["request"].get("landing_practice", False) for r in landing
                ),
                touchdowns=sum(r["landing_training"]["touched"] for r in landing),
                stable=sum(r["landing_stable"] for r in landing),
                maximum_settle_score=max(
                    r["landing_training"]["best_settle_score"] for r in landing
                ),
                actor_usable_failures=sum(
                    r["fault"] and r["landing_training"]["actor_transition_valid"] for r in landing
                ),
            )
        shape_rows = [r for r in group if "compressed_before_takeoff" in r]
        if shape_rows:
            launches = [
                r["bilateral_launch_effort_fraction"]
                for r in shape_rows
                if r["bilateral_launch_effort_fraction"] is not None
            ]
            gaps = [
                r["closest_main_guide_gap_m"]
                for r in shape_rows
                if r["closest_main_guide_gap_m"] is not None
            ]
            result[kind]["launch_shape_training"] = dict(
                episodes=len(shape_rows),
                supported_compressions=sum(r["compressed_before_takeoff"] for r in shape_rows),
                confirmed_launches=len(launches),
                maximum_bilateral_launch_effort_fraction=max(launches, default=None),
                mean_bilateral_launch_effort_fraction=sum(launches) / len(launches)
                if launches
                else None,
                eligible_air_shapes=len(gaps),
                smallest_main_guide_gap_m=min(gaps, default=None),
                within_10mm_of_guides=sum(gap <= 0.01 for gap in gaps),
                mean_episode_peak_leg_length_difference_m=sum(
                    r["peak_leg_length_difference_m"] for r in shape_rows
                )
                / len(shape_rows),
                mean_episode_peak_leg_swing_difference_rad=sum(
                    r["peak_leg_swing_difference_rad"] for r in shape_rows
                )
                / len(shape_rows),
            )
    return result
