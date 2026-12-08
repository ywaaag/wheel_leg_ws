"""Best-incumbent Motion DAgger inside the shared BC worker, without a watcher."""

from __future__ import annotations

import dataclasses
import math
import shutil
import time
from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json

from .diagnostic_batch import immutable_json, plan_attempt, reference, unfinished_process

VERSION = "motion_iterative_distillation_v1"
RETEACH_FRESH = "motion_closed_loop_reteaching_v1"
TERMINAL = {
    "ACCEPTED_LIMITED_MUJOCO",
    "NOT_ACCEPTED",
    "PLATEAU_REVIEW",
    "BLOCK_LIMIT",
    "SOURCE_GAP",
}
RELATIVE_KEYS = {
    "vx_MAE_additive_mps",
    "yaw_MAE_additive_rad_s",
    "dq_hf_factor",
    "dq_hf_additive_rad_s",
    "dq_full_factor",
    "dq_full_additive_rad_s",
    "recovery_delay_additive_s",
}
# Only evidence from the identical physical/scoring consumer may bypass another
# Teacher rollout. Lifecycle/BC changes are intentionally outside this boundary.
REFERENCE_FILES = (
    "simulation/motion_replication_probe.py",
    "simulation/mujoco_playback.py",
    "simulation/motion_vm1_plant.py",
    "simulation/playback_execution.py",
    "simulation/control_core.py",
    "simulation/control_core_source/manifest.json",
    "simulation/v4_response.py",
    "simulation/playback_terrain.py",
    "simulation/scenes.py",
    "simulation/isaac/sensor_packets.py",
    "students/mujoco_solver.py",
    "tasks/motion/teacher_domain.py",
    "tasks/motion/action_contract.py",
    "tasks/motion/encoding.py",
    "tasks/motion/spec.py",
    "tasks/motion/replication_metrics.py",
    "tasks/motion/capability_matrix.py",
)


def validate_recipe(recipe):
    cfg = recipe.iteration
    required = {
        "version",
        "plant",
        "cases",
        "core_teachers",
        "gates",
        "relative_gates",
        "seeds",
        "max_blocks",
        "patience",
        "resources",
        "sampling",
        "observation_envelopes",
        "export",
    }
    if (
        set(cfg) - {"teacher_selection", "continuation", "min_blocks"} != required
        or cfg["version"] != VERSION
    ):
        raise ValueError("Expected explicit motion_iterative_distillation_v1 recipe")
    if (
        recipe.repetitions != 1
        or [p.operation for p in recipe.phases] != ["label", "fit", "compare"]
        or recipe.initial_student is None
        or recipe.rehearsal
        or recipe.student["input_dim"] != 31
        or recipe.student_labels.get("kind") != "motion_contract"
        or recipe.student["output_contract"]["action_version"]
        != "motion_multiheight020_support_center_050_80_v1"
    ):
        raise ValueError(
            "Iterative Motion uses one label/fit/compare block and an explicit 050 incumbent"
        )
    if any(t.observation_domain is None or t.conditions for t in recipe.teachers):
        raise ValueError("Iteration Teachers must route only from visible 31D observations")
    if cfg["max_blocks"] is not None and (
        type(cfg["max_blocks"]) is not int or cfg["max_blocks"] < 1
    ):
        raise ValueError("max_blocks must be positive or null")
    if type(cfg["patience"]) is not int or cfg["patience"] < 1:
        raise ValueError("Positive no-improvement patience required")
    minimum = cfg.get("min_blocks", 0)
    if (
        type(minimum) is not int
        or minimum < 0
        or (cfg["max_blocks"] is not None and minimum > cfg["max_blocks"])
    ):
        raise ValueError("min_blocks must fit the declared DAgger block budget")
    if not cfg["relative_gates"].keys() >= RELATIVE_KEYS or any(
        not isinstance(cfg["relative_gates"][k], int | float)
        or not math.isfinite(cfg["relative_gates"][k])
        or cfg["relative_gates"][k] < 0
        for k in RELATIVE_KEYS
    ):
        raise ValueError("Explicit finite paired fidelity gates required")
    gates = cfg["gates"]
    if (
        gates.get("dual_support_fraction") != 0.6
        or gates.get("support_fraction_comparison") != "gt"
        or gates.get("support_force_N") != 2
    ):
        raise ValueError("Motion replication requires strict dual-wheel >2N support >60 percent")
    limits = cfg["resources"]
    if set(limits) != {
        "workers",
        "cases_per_probe",
        "diagnostic_wall_s",
        "diagnostic_output_bytes",
        "fit_wall_s",
        "fit_output_bytes",
        "minimum_free_bytes",
    }:
        raise ValueError("Explicit per-block diagnostic/fit resource limits required")
    for key in ("workers", "cases_per_probe"):
        if type(limits[key]) is not int or not 1 <= limits[key] <= 64:
            raise ValueError("Bounded diagnostic workers/cases required")
    for key in ("diagnostic_wall_s", "fit_wall_s"):
        if not isinstance(limits[key], int | float) or not 1 <= limits[key] <= 1800:
            raise ValueError("Per-block wall limit must be 1..1800s")
    for key in ("diagnostic_output_bytes", "fit_output_bytes", "minimum_free_bytes"):
        if type(limits[key]) is not int or limits[key] < 1:
            raise ValueError("Positive block storage/free-space limits required")
    if limits["diagnostic_output_bytes"] > 512 * 2**20:
        raise ValueError("Diagnostic output limit exceeds supported probe")
    seeds = cfg["seeds"]
    if set(seeds) != {"train_start", "fit_start", "development", "final", "stress", "sealed"}:
        raise ValueError("Explicit train/development/final/stress/sealed seeds required")
    values = [
        seeds["train_start"],
        seeds["fit_start"],
        seeds["development"],
        *seeds["final"],
        seeds["stress"]["seed"],
        *seeds["sealed"],
    ]
    if (
        len(seeds["final"]) < 2
        or any(type(v) is not int or v < 0 for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("Distinct explicit seeds and at least two final seeds required")
    stress = seeds["stress"]
    if (
        set(stress) != {"seed", "ages_ms", "scenarios"}
        or stress["ages_ms"] != [0, 30]
        or not stress["scenarios"]
    ):
        raise ValueError("Explicit separate 0/30ms Actor-age stress required")
    names = {t.name for t in recipe.teachers}
    if (
        not set(cfg["core_teachers"]) <= names
        or not cfg["core_teachers"]
        or not names <= cfg["observation_envelopes"].keys()
    ):
        raise ValueError("Named core Teachers and their observation envelopes required")
    for box in cfg["observation_envelopes"].values():
        if (
            box["version"] != "teacher_observation_box_v1"
            or len(box["lower"]) != 31
            or len(box["upper"]) != 31
            or any(
                not math.isfinite(a) or not math.isfinite(b) or a > b
                for a, b in zip(box["lower"], box["upper"], strict=True)
            )
        ):
            raise ValueError("Finite 31D Teacher envelope required")
    if not cfg["plant"].get("motion_vm1_contract"):
        raise ValueError("Frozen vM1 MuJoCo plant required")
    scope = cfg["relative_gates"].get("acceptance_scope")
    if scope is not None and (
        scope != "teacher_qualified_only_v1"
        or not 0 < cfg["relative_gates"].get("minimum_teacher_coverage_fraction", 0) <= 1
    ):
        raise ValueError("Explicit qualified-only scope and positive minimum coverage required")
    selection = cfg.get("teacher_selection")
    if selection is not None:
        from native_stand.tasks.motion.teacher_domain import validate

        if (
            set(selection) != {"version", "seed", "scenarios", "mandatory", "routes"}
            or selection["version"] != "motion_teacher_route_qualification_v1"
        ):
            raise ValueError("Explicit Teacher-only route qualification required")
        if (
            type(selection["seed"]) is not int
            or selection["seed"] < 0
            or selection["seed"] in values
            or not selection["scenarios"]
            or not set(selection["mandatory"]) <= set(selection["scenarios"])
            or not selection["routes"]
            or len(selection["routes"]) > 8
            or len({r["name"] for r in selection["routes"]}) != len(selection["routes"])
        ):
            raise ValueError("Distinct qualification seed and bounded named routes required")
        for route in selection["routes"]:
            if set(route) != {"name", "domains"} or set(route["domains"]) != names:
                raise ValueError("Each route must partition every declared Teacher")
            for domain in route["domains"].values():
                validate(domain)
            domains = list(route["domains"].values())
            if (
                {d["role"] for d in domains} != {"quiet_c0", "core_vm1", "new_u2200"}
                or len(domains) != 3
                or any(d["version"] != "motion_replication_teacher_domain_v3" for d in domains)
                or len({json_digest({k: v for k, v in d.items() if k != "role"}) for d in domains})
                != 1
            ):
                raise ValueError(
                    "Route must be one complete, mutually exclusive three-Teacher partition"
                )
    continuation = cfg.get("continuation")
    if continuation is not None:
        common = {"version", "actor", "profiles", "max_adaptations"}
        version = continuation.get("version")
        fresh = version == RETEACH_FRESH and set(continuation) == common
        replay = (
            version == "motion_adaptive_reteaching_v1"
            and set(continuation) == common | {"evidence"}
            and selection is not None
        )
        if (
            not (fresh or replay)
            or scope != "teacher_qualified_only_v1"
            or recipe.objective is not None
        ):
            raise ValueError(
                "Adaptive reteaching requires fresh or explicitly bound Teacher evidence"
            )
        maximum = continuation["max_adaptations"]
        if maximum is not None and (type(maximum) is not int or maximum < 1):
            raise ValueError("max_adaptations must be positive or null")
        profiles = continuation["profiles"]
        if not 2 <= len(profiles) <= 8 or len({json_digest(p) for p in profiles}) != len(profiles):
            raise ValueError("At least two distinct bounded reteaching profiles required")
        for profile in profiles:
            if (
                set(profile) != {"rounds", "failed_episode_mass", "learning_rate"}
                or type(profile["rounds"]) is not int
                or not 1 <= profile["rounds"] <= 64
                or any(
                    not isinstance(profile[k], int | float)
                    or not math.isfinite(profile[k])
                    or profile[k] <= 0
                    for k in ("failed_episode_mass", "learning_rate")
                )
            ):
                raise ValueError("Bounded rounds, positive failure mass and learning rate required")


def _bound(ref):
    if file_sha256(ref["path"]) != ref["sha256"]:
        raise ValueError("Workflow dependency SHA differs: " + ref["path"])
    return read_json(ref["path"])


def continuation_evidence(recipe):
    """Read-only import: whole-episode development evidence, never final feedback."""
    cfg = recipe.iteration
    option = cfg.get("continuation")
    if not option or option["version"] == RETEACH_FRESH:
        return None
    from .config import job_from_record
    from .supervision import semantic_identity

    evidence = _bound(option["evidence"])
    if (
        set(evidence)
        != {"version", "run", "budget", "qualification", "comparison", "engine_sha256"}
        or evidence["version"] != "motion_replication_development_reuse_v1"
        or set(evidence["engine_sha256"]) != set(REFERENCE_FILES)
    ):
        raise ValueError("Explicit frozen development reuse provenance required")
    source = _bound(evidence["run"])
    budget = _bound(evidence["budget"])
    if Path(evidence["budget"]["path"]).resolve().parent != Path(
        evidence["run"]["path"]
    ).resolve().parent or any(
        a["status"] in ("RESERVED", "RUNNING") for a in budget["attempts"].values()
    ):
        raise ValueError("Reused source budget must be settled in its original run")
    old = job_from_record(source["config"]).supervision
    qualification = _bound(evidence["qualification"])
    comparison = _bound(evidence["comparison"])
    if (
        qualification["identity"] != semantic_identity(old)
        or qualification.get("student_scores_used") is not False
        or qualification.get("final_feedback_used") is not False
        or comparison.get("role") != "development"
        or comparison.get("final_feedback") is not False
        or comparison.get("actor_age_ms") is not None
        or comparison["seed"] != cfg["seeds"]["development"]
        or any(
            old.iteration[k] != cfg[k]
            for k in ("plant", "cases", "gates", "relative_gates", "teacher_selection")
        )
        or json_digest(old.student) != json_digest(recipe.student)
        or old.student_labels != recipe.student_labels
        or json_digest([dataclasses.asdict(t) for t in old.teachers])
        != json_digest([dataclasses.asdict(t) for t in recipe.teachers])
    ):
        raise ValueError("Teacher evidence contract/route/development identity differs")
    expected = {
        c["scenario"]: {**c, "seed": comparison["seed"], "role": "development"}
        for c in _bound(cfg["cases"])["cases"]
    }
    if {r["scenario"] for r in comparison["rows"]} != set(expected) or any(
        r["teacher"]["case"] != expected[r["scenario"]] for r in comparison["rows"]
    ):
        raise ValueError("Reused reference must cover the identical whole development matrix")
    current_root = Path(__file__).resolve().parents[1]
    source_root = Path(source["source"]["root"]) / "native_stand"
    for name, sha in evidence["engine_sha256"].items():
        if file_sha256(current_root / name) != sha or file_sha256(source_root / name) != sha:
            raise ValueError("Frozen reference consumer changed: " + name)
    rows = [r["teacher"] for r in comparison["rows"]]
    rows += [r for source in qualification["sources"].values() for r in source.values()]
    rows += [r for route in qualification["routes"] for r in route["rows"].values()]
    for row in rows:
        if file_sha256(row["trace"]) != row["trace_sha256"]:
            raise ValueError("Reused Teacher trace identity differs")
    return dict(manifest=evidence, qualification=qualification, comparison=comparison)


def _manifest(recipe):
    data = _bound(recipe.iteration["cases"])
    cases, owners = data["cases"], data["teacher_by_scenario"]
    names = [c["scenario"] for c in cases]
    if not names or len(set(names)) != len(names) or set(names) != set(owners):
        raise ValueError("Unique scenario/Teacher mapping required")
    if not set(names) <= recipe.iteration["sampling"].keys():
        raise ValueError("Every declared scenario requires explicit DAgger sampling windows")
    if not set(owners.values()) <= {t.name for t in recipe.teachers}:
        raise ValueError("Unknown scenario reference Teacher")
    if not set(recipe.iteration["seeds"]["stress"]["scenarios"]) <= set(names):
        raise ValueError("Stress scenarios must be part of declared qualification")
    selection = recipe.iteration.get("teacher_selection")
    if selection and not set(selection["scenarios"]) <= set(names):
        raise ValueError("Teacher qualification scenarios must be declared cases")
    if "stages" in data:
        stage_names = [s["name"] for s in data["stages"]]
        flattened = [c for s in data["stages"] for c in s["scenarios"]]
        if (
            not stage_names
            or len(stage_names) != len(set(stage_names))
            or len(flattened) != len(set(flattened))
            or set(flattened) != set(names)
        ):
            raise ValueError("Capability stages must cover every scenario exactly once")
        if any("capability" not in c for c in cases):
            raise ValueError("Every staged scenario requires explicit capability acceptance")
    return cases, owners


def plan(recipe):
    cases, owners = _manifest(recipe)
    cfg = recipe.iteration
    return dict(
        version=VERSION,
        scenarios=len(cases),
        core_scenarios=sum(t in cfg["core_teachers"] for t in owners.values()),
        rounds_per_block=sum(p.rounds for p in recipe.phases),
        physics_steps_per_student_collection=sum(round(c["duration_s"] * 1000) for c in cases),
        max_blocks=cfg["max_blocks"],
        **({"min_blocks": cfg["min_blocks"]} if "min_blocks" in cfg else {}),
        patience=cfg["patience"],
        candidates=["offline_best", "latest_full"],
        selection="no new core task loss; rank core task/core fidelity/new task/new fidelity; ties retain incumbent",
        freeze_before_final=True,
        final_feedback_for_selection=False,
        seeds=cfg["seeds"],
        resources=cfg["resources"],
        automatic_export=cfg["export"],
        capability_stages=_bound(cfg["cases"]).get("stages", []),
        lifecycle="existing owner/worker; completion events, no watcher",
        requires_manual_resume_after_stop=True,
        **(
            dict(continuation=cfg["continuation"], full_matrix_each_block=True)
            if cfg.get("continuation")
            else {}
        ),
        **(
            dict(teacher_selection=cfg["teacher_selection"]) if cfg.get("teacher_selection") else {}
        ),
    )


def preflight(job):
    import os

    from native_stand.artifacts.dataset import expand_sources, read_source
    from native_stand.simulation.motion_replication_probe import validate
    from native_stand.simulation.motion_vm1_plant import load_contract

    cfg, recipe = job.supervision.iteration, job.supervision
    continuation_evidence(recipe)
    if cfg.get("continuation"):
        from native_stand.artifacts.checkpoint import load_actor_source
        from native_stand.learning.inference import InferenceSpec, from_source

        actor = cfg["continuation"]["actor"]
        loaded = load_actor_source(actor["path"])
        if loaded.sha256 != actor["sha256"]:
            raise ValueError("Continuation Actor SHA differs")
        from_source(loaded, InferenceSpec.from_record(recipe.student))
    if cfg["resources"]["workers"] > len(os.sched_getaffinity(0)):
        raise ValueError("Diagnostic worker count exceeds this process CPU affinity")
    if job.runtime.device != "cpu":
        import torch

        expected = job.assets.get("physical_gpu_uuid")
        if job.runtime.device != "cuda:0" or not expected:
            raise ValueError(
                "Iterative CUDA BC requires logical cuda:0 and an explicit physical_gpu_uuid"
            )
        actual = str(torch.cuda.get_device_properties(0).uuid)
        if actual.removeprefix("GPU-").lower() != expected.removeprefix("GPU-").lower():
            raise ValueError("CUDA mapping differs from the explicitly bound GPU UUID")
    cases, _ = _manifest(recipe)
    load_contract(cfg["plant"]["motion_vm1_contract"])
    if job.task != "motion" or job.limits.smoke_updates or job.limits.formal_updates:
        raise ValueError("Iterative supervision has zero PPO authorization")
    partitions = set()
    for ref in expand_sources(recipe.dataset):
        data = read_source(ref)
        roles = set(data["roles"].tolist()) if data["roles"] is not None else {ref.get("role")}
        if not roles <= {"train", "development", "holdout"}:
            raise ValueError("Initial dataset requires persisted whole-episode roles")
        partitions.update(roles)
    if partitions != {"train", "development", "holdout"}:
        raise ValueError("Iteration requires train/development/holdout before physical collection")
    resources = cfg["resources"]
    for case in cases:
        validate(
            dict(
                version="motion_replication_probe_v2",
                plant=cfg["plant"],
                cases=[{**case, "role": "train", "seed": cfg["seeds"]["train_start"]}],
                wall_s=resources["diagnostic_wall_s"],
                max_physics_steps=round(case["duration_s"] * 1000),
                max_output_bytes=resources["diagnostic_output_bytes"],
            )
        )
    export = cfg["export"]
    if export == {"kind": "actor_initialization"}:
        if tuple(recipe.student["hidden_dims"]) != (2048, 1024, 512):
            raise ValueError("Actor initialization delivery requires the wide Motion Actor")
        return
    if (
        set(export) != {"onnx", "golden_per_scenario", "converter", "C_template"}
        or export["onnx"] is not True
        or type(export["golden_per_scenario"]) is not int
        or export["golden_per_scenario"] < 1
    ):
        raise ValueError("Explicit ONNX/C/real-state golden export required")
    for ref in (export["converter"], export["C_template"]):
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Deployment converter/template SHA differs")


def pending(directory):
    state = read_json(Path(directory) / "iteration/state.json", {})
    return state.get("status") not in TERMINAL


def resume_preflight(job, directory, used, logical_run_id):
    """One explicit current block, never scan arbitrary checkpoints for a fallback."""
    from native_stand.artifacts.checkpoint import load_actor_source

    from .supervision import semantic_identity

    root = Path(directory) / "iteration"
    for path in root.glob("diagnostics/*/*/attempt_*.json"):
        if unfinished_process(path):
            raise ValueError("Diagnostic child remains active; refusing duplicate workflow")
    state = read_json(root / "state.json", {})
    if state and state["identity"] != semantic_identity(job.supervision):
        raise ValueError("Iteration semantics changed on resume")
    if not pending(directory):
        raise ValueError("Workflow already terminal; final feedback cannot restart training")
    if job.runtime.device != "cpu":
        # Resume reuses the same explicit device; no resource discovery or fallback.
        import torch

        actual = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
        if actual != job.assets["physical_gpu_uuid"].removeprefix("GPU-").lower():
            raise ValueError("CUDA mapping differs on workflow resume")
    if used == 0:
        return None
    block_dir = root / f"block_{state['active_block']:03d}"
    record = read_json(block_dir / "job.json")
    from .config import job_from_record

    block_job = job_from_record(record) if record else None
    flow = read_json(block_dir / "supervision/supervision_state.json", {})
    cursor = min(flow.get("phase_cursor", 1), 1)
    path = block_dir / "supervision" / f"phase_{cursor:03d}_fit/distillation_latest.pt"
    if not path.exists():
        # A new block may have collected before its first fit; the last charged
        # complete state remains the authoritative recovery boundary.
        ref = read_json(Path(directory) / "state.json", {}).get("latest_model") or {}
        path = Path(ref.get("checkpoint", ""))
    loaded = load_actor_source(path)
    if (
        loaded.payload.get("round") != used
        or loaded.payload.get("logical_run_id") != logical_run_id
    ):
        raise ValueError("Charged rounds differ from the saved full BC boundary; no refund/replay")
    if (
        block_job is not None
        and path.is_relative_to(block_dir)
        and loaded.payload.get("supervision_identity") != semantic_identity(block_job.supervision)
    ):
        raise ValueError("Current BC block identity differs")
    return dict(checkpoint=str(path.resolve()), sha256=loaded.sha256)


class Stopped(Exception):
    pass


class Iteration:
    def __init__(self, job, context, stop_requested, on_round_complete, on_round_saved, runner):
        from .supervision import semantic_identity

        self.job, self.context, self.runner = job, context, runner
        self.recipe, self.cfg = job.supervision, job.supervision.iteration
        self.continuation = self.cfg.get("continuation")
        self.reused_evidence = continuation_evidence(self.recipe)
        self.stop_requested = stop_requested
        self.on_round_complete, self.on_round_saved = on_round_complete, on_round_saved
        self.root = context.run_dir / "iteration"
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_file = self.root / "state.json"
        self.all_cases, self.owners = _manifest(self.recipe)
        manifest = _bound(self.cfg["cases"])
        self.stages = manifest.get("stages", [])
        self.routed_reference = manifest.get("reference_policy") == "observable_teacher_router_v1"
        self.groups = {
            s: "core" if t in self.cfg["core_teachers"] else "new" for s, t in self.owners.items()
        }
        if self.stages:
            self.groups = {
                c["scenario"]: "core"
                if c["capability"]["ability"] in ("M01", "M02", "M03", "M04")
                else "new"
                for c in self.all_cases
            }
        self.identity = semantic_identity(self.recipe)
        self.state = read_json(self.state_file) or dict(
            version=VERSION,
            identity=self.identity,
            status="DEVELOPMENT",
            completed_blocks=0,
            active_block=0,
            no_improvement=0,
            best={**self.recipe.initial_student, "inference": self.recipe.student},
            aggregate=self.recipe.dataset,
            best_comparison=None,
            decisions=[],
        )
        if self.state["identity"] != self.identity:
            raise ValueError("Workflow semantics changed on resume")
        if self.continuation:
            self.state.setdefault("adaptations", 0)
            self.state.setdefault(
                "learner", {**self.continuation["actor"], "inference": self.recipe.student}
            )
            self.state.setdefault("learner_comparison", None)
        if self.reused_evidence:
            prior_budget = _bound(self.reused_evidence["manifest"]["budget"])
            self.state.setdefault(
                "prior_consumption",
                dict(
                    budget=self.reused_evidence["manifest"]["budget"],
                    used=prior_budget["used"],
                    resources_used=prior_budget.get("resources_used", {}),
                    recharged_to_this_run=False,
                ),
            )
        self.activate_stage()
        from native_stand.artifacts.model_refs import ModelReference

        self.context.refs.register_many(
            [
                ModelReference(
                    t.sha256, t.path, ("teacher", "distillation"), run=context.run_dir.name
                )
                for t in self.recipe.teachers
            ]
            + [
                ModelReference(r["sha256"], r["path"], ("distillation",), run=context.run_dir.name)
                for r in (
                    self.recipe.dataset,
                    self.recipe.initial_student,
                    self.cfg["cases"],
                    *(
                        [self.cfg["export"]["converter"], self.cfg["export"]["C_template"]]
                        if self.cfg["export"].get("kind") != "actor_initialization"
                        else []
                    ),
                    *([self.continuation["actor"]] if self.continuation else []),
                    *([self.continuation["evidence"]] if self.reused_evidence else []),
                )
            ]
        )
        if self.reused_evidence:
            evidence = self.reused_evidence["manifest"]
            refs = [evidence[k] for k in ("run", "budget", "qualification", "comparison")]
            refs += [
                dict(path=r["teacher"]["trace"], sha256=r["teacher"]["trace_sha256"])
                for r in self.reused_evidence["comparison"]["rows"]
            ]
            self.context.refs.register_many(
                [
                    ModelReference(
                        r["sha256"],
                        r["path"],
                        ("distillation",),
                        run=context.run_dir.name,
                        kind="reused_teacher_evidence",
                    )
                    for r in refs
                ]
            )

    def save(self, stage):
        write_json(self.state_file, self.state)
        self.context.store.update(
            iteration=dict(
                stage=stage,
                completed_blocks=self.state["completed_blocks"],
                no_improvement=self.state["no_improvement"],
                best=self.state["best"],
                capability_status=self.state["status"],
                state=str(self.state_file),
                matrix_stage=self.state.get("matrix_stage", 0),
                active_scenarios=len(self.cases),
                required_scenarios=len(self.all_cases),
                **(
                    dict(adaptations=self.state["adaptations"], learner=self.state["learner"])
                    if self.continuation
                    else {}
                ),
            )
        )

    def activate_stage(self):
        """Expand cumulative acceptance only after all earlier abilities pass."""
        if not self.stages:
            self.cases = self.all_cases
            return
        if self.continuation:
            # The curriculum changes data mass, never hides unlearned stages.
            self.state["matrix_stage"] = len(self.stages) - 1
            self.cases = self.all_cases
            return
        position = self.state.setdefault("matrix_stage", 0)
        allowed = {s for stage in self.stages[: position + 1] for s in stage["scenarios"]}
        self.cases = [c for c in self.all_cases if c["scenario"] in allowed]

    def guard(self):
        if self.stop_requested():
            raise Stopped()
        if shutil.disk_usage(self.root).free < self.cfg["resources"]["minimum_free_bytes"]:
            self.context.store.update(iteration_stop_reason="minimum_free_bytes")
            raise Stopped()

    def account(self, receipt, steps):
        self.context.budget.account_resources(
            self.context.attempt_id, self.context.output, receipt, physical_steps=int(steps)
        )

    def batch(self, tag, actor, cases, seed, role, age=None):
        self.guard()
        resources = self.cfg["resources"]
        waiting, configs = [], []
        for part in range(0, len(cases), resources["cases_per_probe"]):
            group = [
                {**c, "seed": seed, "role": role}
                for c in cases[part : part + resources["cases_per_probe"]]
            ]
            protocol = dict(
                version="motion_replication_probe_v2",
                plant=self.cfg["plant"],
                actor=actor,
                cases=group,
                gates=self.cfg["gates"],
                wall_s=resources["diagnostic_wall_s"],
                max_output_bytes=resources["diagnostic_output_bytes"],
                max_physics_steps=sum(round(c["duration_s"] * 1000) for c in group),
            )
            if age is not None:
                protocol["actor_packet_age_ms"] = age
            path, result = plan_attempt(
                self.root / "diagnostics" / tag, f"part_{part:03d}", protocol, account=self.account
            )
            configs.append(path)
            if result is None:
                waiting.append(path)
        self.save(tag)

        def result_received(path, result):
            self.account(str(Path(path).resolve()), result.get("physics_steps", 0))

        self.runner.run(
            waiting,
            stop_requested=self.stop_requested,
            stop_file=self.context.run_dir / "stop_request.json",
            on_result=result_received,
        )
        self.guard()
        rows = {}
        for path in configs:
            output = Path(read_json(path)["output"])
            result = read_json(output / "result.json")
            if not result or not result["all_cases_executed"]:
                raise ValueError("Diagnostic block did not complete: " + str(path))
            for row in result["results"]:
                if row.get("termination") in ("stop_requested", "wall_limit"):
                    raise Stopped()
                rows[row["case"]["scenario"]] = {
                    **row,
                    "trace": str(output / row["case"]["name"] / "trace.npz"),
                }
        return rows

    def comparison(self, tag, actor, seed, role, *, cases=None, age=None):
        from native_stand.tasks.motion.replication_selection import compare

        cases = self.cases if cases is None else cases
        path = self.root / "comparisons" / (tag + ".json")
        if path.exists():
            result = read_json(path)
            if json_digest(result["actor"]) != json_digest(actor) or result["seed"] != seed:
                raise ValueError("Existing closed-loop comparison belongs to another actor/seed")
            return result
        references = {}
        reuse = self.reused_evidence
        if reuse and role == "development" and age is None and seed == reuse["comparison"]["seed"]:
            wanted = {c["scenario"] for c in cases}
            references = {
                r["scenario"]: r["teacher"]
                for r in reuse["comparison"]["rows"]
                if r["scenario"] in wanted
            }
        if self.routed_reference and not references:
            ref = {
                **self.recipe.initial_student,
                "inference": self.recipe.student,
                "routing_teachers": [dataclasses.asdict(t) for t in self.recipe.teachers],
            }
            key = f"reference_{role}_{seed}_{age}_observable_{json_digest(cases)[:12]}"
            references.update(self.batch(key, ref, cases, seed, role, age))
        for teacher in self.recipe.teachers:
            if self.routed_reference or references and reuse:
                break
            subset = [c for c in cases if self.owners[c["scenario"]] == teacher.name]
            if not subset:
                continue
            ref = dict(path=teacher.path, sha256=teacher.sha256, inference=teacher.inference)
            key = f"reference_{role}_{seed}_{age}_{teacher.name}"
            if self.stages:
                key += "_" + json_digest(subset)[:12]
            references.update(self.batch(key, ref, subset, seed, role, age))
        if (
            reuse
            and role == "development"
            and age is None
            and seed == reuse["comparison"]["seed"]
            and actor["sha256"] == reuse["comparison"]["actor"]["sha256"]
        ):
            wanted = {c["scenario"] for c in cases}
            student = {
                r["scenario"]: r["student"]
                for r in reuse["comparison"]["rows"]
                if r["scenario"] in wanted
            }
        else:
            student = self.batch(tag, actor, cases, seed, role, age)
        groups = {c["scenario"]: self.groups[c["scenario"]] for c in cases}
        value = compare(student, references, groups, self.cfg["relative_gates"])
        value.update(
            actor=actor, seed=seed, role=role, actor_age_ms=age, final_feedback=role == "holdout"
        )
        immutable_json(path, value)
        return value

    def seed(self, key, number):
        seeds = self.cfg["seeds"]
        forbidden = {
            seeds["development"],
            *seeds["final"],
            seeds["stress"]["seed"],
            *seeds["sealed"],
            *([self.cfg["teacher_selection"]["seed"]] if self.cfg.get("teacher_selection") else []),
        }
        value = seeds[key]
        for _ in range(number):
            value += 1
            while value in forbidden:
                value += 1
        return value

    def select_teacher_route(self):
        """Qualify sources and whole closed-loop routers before any Student fitting."""
        from native_stand.artifacts.model_refs import ModelReference
        from native_stand.tasks.motion.replication_selection import route_score, teacher_qualified

        selection = self.cfg.get("teacher_selection")
        if not selection:
            return True
        path = self.root / "teacher_selection.json"
        record = read_json(path)
        if record is None and self.reused_evidence:
            source = self.reused_evidence["qualification"]
            record = {
                **source,
                "identity": self.identity,
                "source_identity": source["identity"],
                "imported_from": self.reused_evidence["manifest"]["qualification"],
            }
            immutable_json(path, record)
        if record is None:
            cases = [c for c in self.all_cases if c["scenario"] in selection["scenarios"]]
            sources = {}
            for teacher in self.recipe.teachers:
                sources[teacher.name] = self.batch(
                    "qualify_source_" + teacher.name,
                    dict(path=teacher.path, sha256=teacher.sha256, inference=teacher.inference),
                    cases,
                    selection["seed"],
                    "development",
                )
            routes = []
            core = {s for s, group in self.groups.items() if group == "core"}
            for route in selection["routes"]:
                teachers = [
                    dataclasses.replace(t, observation_domain=route["domains"][t.name])
                    for t in self.recipe.teachers
                ]
                actor = {
                    **self.recipe.initial_student,
                    "inference": self.recipe.student,
                    "routing_teachers": [dataclasses.asdict(t) for t in teachers],
                }
                rows = self.batch(
                    "qualify_route_" + route["name"], actor, cases, selection["seed"], "development"
                )
                routes.append(
                    dict(
                        name=route["name"],
                        score=route_score(rows, core, selection["mandatory"]),
                        rows=rows,
                    )
                )
            selected = max(routes, key=lambda r: r["score"])

            def compact(rows):
                return {
                    name: {
                        k: row[k]
                        for k in (
                            "teacher_eligible",
                            "full_episode_dual_support_fraction",
                            "termination",
                            "capability",
                            "vx_MAE_mps",
                            "yaw_MAE_rad_s",
                            "trace",
                            "trace_sha256",
                        )
                        if k in row
                    }
                    for name, row in rows.items()
                }

            record = dict(
                version=selection["version"],
                identity=self.identity,
                selected=selected["name"],
                sources={name: compact(rows) for name, rows in sources.items()},
                routes=[{**r, "rows": compact(r["rows"])} for r in routes],
                mandatory_passed=all(
                    teacher_qualified(selected["rows"][s]) for s in selection["mandatory"]
                ),
                student_scores_used=False,
                final_feedback_used=False,
            )
            immutable_json(path, record)
        if record["identity"] != self.identity:
            raise ValueError("Teacher route qualification identity changed")
        prior = self.state.get("teacher_route", {}).get("qualification")
        if prior and prior["sha256"] != file_sha256(path):
            raise ValueError("Frozen Teacher qualification changed on resume")
        traces = {
            row["trace"]: row["trace_sha256"]
            for rows in [*record["sources"].values(), *[r["rows"] for r in record["routes"]]]
            for row in rows.values()
        }
        self.context.refs.register_many(
            [
                ModelReference(
                    file_sha256(path), str(path), ("distillation",), run=self.context.run_dir.name
                )
            ]
            + [
                ModelReference(
                    sha,
                    path,
                    ("distillation",),
                    run=self.context.run_dir.name,
                    kind="teacher_qualification_trace",
                )
                for path, sha in traces.items()
            ]
        )
        if not record["mandatory_passed"]:
            self.finish("SOURCE_GAP", route_qualification=reference(path))
            return False
        route = next(r for r in selection["routes"] if r["name"] == record["selected"])
        self.recipe = dataclasses.replace(
            self.recipe,
            teachers=tuple(
                dataclasses.replace(t, observation_domain=route["domains"][t.name])
                for t in self.recipe.teachers
            ),
        )
        self.state["teacher_route"] = dict(name=route["name"], qualification=reference(path))
        self.save("teacher_route_qualified")
        return True

    def training_cases(self):
        if self.continuation and self.state["active_block"]:
            frozen = read_json(
                self.root / f"block_{self.state['active_block']:03d}/reteaching.json"
            )
            if frozen:
                return [c for c in self.cases if c["scenario"] in frozen["scenarios"]]
        if self.cfg["relative_gates"].get("acceptance_scope") != "teacher_qualified_only_v1":
            return self.cases
        comparison = _bound(self.state["best_comparison"])
        qualified = {r["scenario"] for r in comparison["rows"] if r["checks"]["teacher_qualified"]}
        if self.continuation and self.state["completed_blocks"] > 0:
            focused = qualified & self.failed_scenarios()
            if focused or self.continuation["version"] != RETEACH_FRESH:
                qualified = focused
        return [c for c in self.cases if c["scenario"] in qualified]

    def failed_scenarios(self):
        """Development-only feedback; protect the incumbent and teach the learner."""
        refs = [self.state["best_comparison"], self.state.get("learner_comparison")]
        return {
            r["scenario"]
            for ref in refs
            if ref
            for r in _bound(ref)["rows"]
            if r.get("required", True) and not r["pass_retention"]
        }

    def reteaching_plan(self, block_dir):
        path = block_dir / "reteaching.json"
        if path.exists():
            return read_json(path)
        profiles = self.continuation["profiles"]
        adaptation = self.state["adaptations"]
        failures = self.failed_scenarios()
        # Rotate capabilities after a plateau. Keep the entire aggregate as
        # rehearsal; the focus only changes TRAIN episode mass.
        groups = [s["name"] for s in self.stages if failures.intersection(s["scenarios"])]
        focus = groups[(adaptation // len(profiles)) % len(groups)] if groups else None
        focused = next((set(s["scenarios"]) for s in self.stages if s["name"] == focus), failures)
        comparison = _bound(self.state["best_comparison"])
        qualified = {r["scenario"] for r in comparison["rows"] if r.get("required", True)}
        scenarios = qualified if self.state["completed_blocks"] == 0 else qualified & failures
        fresh = self.continuation["version"] == RETEACH_FRESH
        learner = _bound(self.state["learner_comparison"]) if fresh else None
        learner_fields = {}
        if fresh:
            if not scenarios:
                # A passing learner still owes any predeclared DAgger blocks.
                scenarios = qualified
            retention = {r["scenario"]: r for r in comparison["rows"]}
            learner_fields = dict(
                learner_score=learner["score"],
                regressed_core=sorted(
                    r["scenario"]
                    for r in learner["rows"]
                    if r["group"] == "core"
                    and r.get("required", True)
                    and (
                        retention[r["scenario"]]["pass_retention"]
                        and not r["pass_retention"]
                        or retention[r["scenario"]]["checks"]["task"]
                        and not r["checks"]["task"]
                    )
                ),
            )
        result = dict(
            version=self.continuation["version"],
            adaptation=adaptation,
            profile=profiles[adaptation % len(profiles)],
            failures=sorted(failures),
            focused_failures=sorted(failures & focused),
            focus=focus,
            scenarios=sorted(scenarios),
            learner=self.state["learner"],
            selected=self.state["best"],
            **learner_fields,
            development_only=True,
            final_feedback_used=False,
        )
        immutable_json(path, result)
        return result

    def dataset(self, block_dir, rows, block):
        from native_stand.artifacts.dataset import create_view, read_source

        path = block_dir / "dataset.json"
        if path.exists():
            return {**reference(path), "kind": "episode_dataset_view_v1"}
        previous = _bound(self.state["aggregate"])
        sources = list(previous["sources"])
        run_identity = read_json(self.context.run_dir / "run.json")["logical_run_id"]
        receipt = []
        for scenario, row in rows.items():
            trace = Path(row["trace"])
            if not trace.exists():
                raise ValueError("Student episode has no observed states: " + scenario)
            digest = file_sha256(trace)
            ref = dict(
                path=str(trace),
                sha256=digest,
                # A new rollout can share the same scenario/block as a replayed
                # historical rollout, but it must keep its own sampling mass.
                collection_id=f"{run_identity}:iteration{block}:{digest}:{scenario}",
                scenario=scenario,
                states_key="observation",
                episode_id=0,
                role="train",
                observation_envelope=self.cfg["observation_envelopes"][self.owners[scenario]],
                sampling=dict(
                    time_key="time",
                    eligible_key="policy_sample",
                    windows=self.cfg["sampling"][scenario],
                ),
            )
            data = read_source(ref)
            known = int(data["behavior_valid"].sum())
            receipt.append(
                dict(
                    scenario=scenario,
                    rows=len(data["states"]),
                    known=known,
                    UNKNOWN=len(data["states"]) - known,
                    termination=row.get("termination"),
                    physical_episode_key=f"{ref['collection_id']}:0",
                    trace_sha256=digest,
                    student_success_not_inherited=True,
                )
            )
            sources.append(ref)
        if self.stages:
            # Teacher-owned train seeds add missing successful modes (notably
            # spin) while real student failures still supply all DAgger rows.
            anchor_sources = block_dir / "teacher_anchors.json"
            if not anchor_sources.exists():
                anchors = {}
                if self.routed_reference:
                    ref = {
                        **self.recipe.initial_student,
                        "inference": self.recipe.student,
                        "routing_teachers": [dataclasses.asdict(t) for t in self.recipe.teachers],
                    }
                    anchors.update(
                        self.batch(
                            f"anchor_{block:03d}_observable",
                            ref,
                            self.training_cases(),
                            self.seed("train_start", block + 10000),
                            "train",
                        )
                    )
                for teacher in self.recipe.teachers:
                    if self.routed_reference:
                        break
                    subset = [
                        c
                        for c in self.training_cases()
                        if self.owners[c["scenario"]] == teacher.name
                    ]
                    if subset:
                        anchors.update(
                            self.batch(
                                f"anchor_{block:03d}_{teacher.name}",
                                dict(
                                    path=teacher.path,
                                    sha256=teacher.sha256,
                                    inference=teacher.inference,
                                ),
                                subset,
                                self.seed("train_start", block + 10000),
                                "train",
                            )
                        )
                immutable_json(anchor_sources, anchors)
            for scenario, row in read_json(anchor_sources).items():
                if not row.get("teacher_eligible"):
                    continue
                trace = Path(row["trace"])
                digest = file_sha256(trace)
                sources.append(
                    dict(
                        path=str(trace),
                        sha256=digest,
                        collection_id=f"{run_identity}:teacher_anchor{block}:{digest}:{scenario}",
                        scenario=scenario,
                        states_key="observation",
                        episode_id=0,
                        role="train",
                        observation_envelope=self.cfg["observation_envelopes"][
                            self.owners[scenario]
                        ],
                        sampling=dict(
                            time_key="time",
                            eligible_key="policy_sample",
                            windows=self.cfg["sampling"][scenario],
                        ),
                    )
                )
        if self.continuation:
            teaching = self.reteaching_plan(block_dir)
            failures = set(teaching["failures"])
            focused = set(teaching["focused_failures"])
            mass = teaching["profile"]["failed_episode_mass"]
            regressed = set(teaching.get("regressed_core", ()))

            def episode_mass(row):
                scenario = row.get("scenario", row.get("collection_id", "").split(":")[-1])
                weight = (
                    mass * 2
                    if scenario in regressed
                    else mass
                    if scenario in focused
                    else math.sqrt(mass)
                    if scenario in failures
                    else 1.0
                )
                if self.continuation["version"] != RETEACH_FRESH:
                    return dict(training_weight=weight)
                # Preserve deliberate anchor weights without accumulating the
                # temporary boost when a regression heals in a later block.
                base = row.get("base_training_weight", row.get("training_weight", 1.0))
                return dict(base_training_weight=base, training_weight=max(weight, base))

            sources = [{**r, **episode_mass(r)} for r in sources]
        create_view(path, sources, previous=previous, seed=self.seed("fit_start", block))
        immutable_json(
            block_dir / "admission.json", dict(episodes=receipt, holdout_reused_for_training=False)
        )
        return {**reference(path), "kind": "episode_dataset_view_v1"}

    def fit(self, block_dir, dataset, block):
        from native_stand.artifacts.retention import disk_usage

        from .config import job_from_record
        from .supervision_flow import execute

        record = block_dir / "job.json"
        if record.exists():
            job = job_from_record(read_json(record))
        else:
            teaching = self.reteaching_plan(block_dir) if self.continuation else None
            recipe = dataclasses.replace(
                self.recipe,
                iteration=None,
                dataset=dataset,
                initial_student={
                    k: (teaching["learner"] if teaching else self.state["best"])[k]
                    for k in ("path", "sha256")
                },
                **(
                    dict(
                        phases=tuple(
                            dataclasses.replace(p, rounds=teaching["profile"]["rounds"])
                            if p.operation == "fit"
                            else p
                            for p in self.recipe.phases
                        ),
                        learning_rate=teaching["profile"]["learning_rate"],
                    )
                    if teaching
                    else {}
                ),
            )
            job = dataclasses.replace(
                self.job,
                supervision=recipe,
                runtime=dataclasses.replace(self.job.runtime, seed=self.seed("fit_start", block)),
            )
            immutable_json(record, job.as_run_record())
        metadata_path = block_dir / "fit_progress.json"
        metadata = read_json(metadata_path) or dict(
            round_base=self.context.budget.used()["distill"], wall_s=0.0
        )
        write_json(metadata_path, metadata)
        started = time.monotonic()
        limits = self.cfg["resources"]
        last_check, space = 0.0, False

        def bounded_stop():
            nonlocal last_check, space
            if time.monotonic() - last_check >= 1:
                last_check = time.monotonic()
                space = disk_usage(block_dir) >= limits["fit_output_bytes"]
            return (
                self.stop_requested()
                or space
                or metadata["wall_s"] + time.monotonic() - started >= limits["fit_wall_s"]
            )

        self.save(f"block_{block:03d}_fit")
        try:
            flow, complete = execute(
                job,
                block_dir / "supervision",
                stop_requested=bounded_stop,
                on_round_complete=self.on_round_complete,
                on_round_saved=self.on_round_saved,
                index=self.context.refs,
                logical_run_id=read_json(self.context.run_dir / "run.json")["logical_run_id"],
                round_base=metadata["round_base"],
            )
        finally:
            metadata["wall_s"] += time.monotonic() - started
            write_json(metadata_path, metadata)
        if not complete:
            raise Stopped()
        return flow

    def block(self, number):
        from native_stand.tasks.motion.replication_selection import choose

        folder = self.root / f"block_{number:03d}"
        folder.mkdir(exist_ok=True)
        self.state["active_block"] = number
        self.save("collect_student")
        before = self.root / "comparisons" / f"block_{number:03d}_incumbent.json"
        if not before.exists():
            immutable_json(before, self.state["best_comparison"])
        old_comparison = _bound(read_json(before))
        teaching = self.reteaching_plan(folder) if self.continuation else None
        own = self.batch(
            f"train_{number:03d}",
            teaching["learner"] if teaching else old_comparison["actor"],
            self.training_cases(),
            self.seed("train_start", number - 1),
            "train",
        )
        dataset = self.dataset(folder, own, number)
        flow = self.fit(folder, dataset, number)
        for kind, ref in (("offline_best", flow["selected"]), ("latest_full", flow["latest"])):
            self.guard()
            actor = {**ref, "inference": self.recipe.student}
            tag = f"block_{number:03d}_{kind}"
            candidate = self.comparison(tag, actor, self.cfg["seeds"]["development"], "development")
            incumbent = _bound(self.state["best_comparison"])
            decision = choose(incumbent, candidate)
            decision.update(candidate=actor, incumbent=incumbent["actor"], tag=tag)
            decision_file = folder / (kind + "_decision.json")
            if decision_file.exists():
                decision = read_json(decision_file)
            else:
                immutable_json(decision_file, decision)
            if decision["replaced"]:
                self.state["best"] = actor
                self.state["best_comparison"] = reference(
                    self.root / "comparisons" / (tag + ".json")
                )
            if self.continuation:
                learner = _bound(self.state["learner_comparison"])
                if candidate["score"] > learner["score"]:
                    self.state["learner"] = actor
                    self.state["learner_comparison"] = reference(
                        self.root / "comparisons" / (tag + ".json")
                    )
            self.save(tag)
        better = _bound(self.state["best_comparison"])["score"] > old_comparison["score"]
        fresh = teaching is not None and teaching["version"] == RETEACH_FRESH
        learner_better = (
            fresh and _bound(self.state["learner_comparison"])["score"] > teaching["learner_score"]
        )
        self.state.update(
            completed_blocks=number,
            no_improvement=0 if better or learner_better else self.state["no_improvement"] + 1,
            aggregate=dataset,
        )
        decision = dict(block=number, improved=better, best=self.state["best"])
        if fresh:
            decision.update(learner_improved=learner_better, learner=self.state["learner"])
        self.state["decisions"].append(decision)
        self.save("block_complete")

    def finish(self, status, **fields):
        self.state.update(status=status, **fields)
        self.save("terminal")
        immutable_json(
            self.root / "summary.json",
            dict(
                status=status,
                capability_accepted=status == "ACCEPTED_LIMITED_MUJOCO",
                best=self.state["best"],
                completed_blocks=self.state["completed_blocks"],
                no_improvement=self.state["no_improvement"],
                comparison=self.state["best_comparison"],
                PPO_updates=0,
                hardware="NOT_RUN",
                **fields,
                matrix_stage=self.state.get("matrix_stage", 0),
                required_scenarios=len(self.all_cases),
                covered_scenarios=len(self.cases),
                acceptance_scope=self.cfg["relative_gates"].get("acceptance_scope", "all_declared"),
                **(
                    dict(
                        learner=self.state["learner"],
                        adaptations=self.state["adaptations"],
                        **(
                            dict(prior_consumption=self.state["prior_consumption"])
                            if self.reused_evidence
                            else {}
                        ),
                    )
                    if self.continuation
                    else {}
                ),
            ),
        )
        from native_stand.artifacts.model_refs import ModelReference

        artifacts = [self.root / "summary.json", self.state_file]
        artifacts += [p for p in self.root.glob("*.json") if p not in artifacts]
        artifacts += list((self.root / "deployment_review").glob("*"))
        self.context.refs.register_many(
            [
                ModelReference(
                    file_sha256(p),
                    str(p),
                    ("distillation", "deployment"),
                    run=self.context.run_dir.name,
                    kind="iteration_delivery",
                )
                for p in artifacts
                if p.is_file()
            ]
            + [
                ModelReference(
                    self.state["best"]["sha256"],
                    self.state["best"]["path"],
                    ("selected", "accepted")
                    if status == "ACCEPTED_LIMITED_MUJOCO"
                    else ("selected",),
                    run=self.context.run_dir.name,
                    kind="selected_actor",
                )
            ]
        )
        self.context.store.update(
            capability_accepted=status == "ACCEPTED_LIMITED_MUJOCO",
            capability_status=status,
            selected_model=dict(
                checkpoint=self.state["best"]["path"], sha256=self.state["best"]["sha256"]
            ),
        )

    def adapt(self, comparison):
        """A durable plan change inside this worker, without another submission."""
        if not self.continuation:
            return False
        number = self.state["adaptations"]
        limit = self.continuation["max_adaptations"]
        if limit is not None and number >= limit:
            return False
        path = self.root / f"adaptation_{number + 1:03d}.json"
        immutable_json(
            path,
            dict(
                version=self.continuation["version"],
                completed_blocks=self.state["completed_blocks"],
                selected=self.state["best"],
                learner=self.state["learner"],
                failures=sorted(self.failed_scenarios()),
                previous_profile=number % len(self.continuation["profiles"]),
                next_profile=(number + 1) % len(self.continuation["profiles"]),
                admission_files=[str(p) for p in sorted(self.root.glob("block_*/admission.json"))],
                teacher_qualified=comparison["counts"]["teacher_qualified"],
                new_train_seed=True,
                physical_contract_changed=False,
                acceptance_gates_changed=False,
                final_feedback_used=False,
            ),
        )
        self.state.update(adaptations=number + 1, no_improvement=0)
        self.save("reteaching_adapted")
        return True

    def final(self):
        if self.stages and self.state.get("matrix_stage", 0) != len(self.stages) - 1:
            raise ValueError("Cannot freeze before all capability stages are covered")
        freeze = immutable_json(
            self.root / "candidate_freeze.json",
            dict(
                version=VERSION,
                actor=self.state["best"],
                development=self.state["best_comparison"],
                identity=self.identity,
                final_seeds=self.cfg["seeds"]["final"],
                final_feedback_for_selection=False,
                **(
                    dict(teacher_route=self.state["teacher_route"])
                    if self.state.get("teacher_route")
                    else {}
                ),
            ),
        )
        self.state["status"] = "FINAL"
        self.save("frozen_final")
        comparisons = []
        for seed in self.cfg["seeds"]["final"]:
            comparisons.append(
                self.comparison(f"final_{seed}", self.state["best"], seed, "holdout")
            )
        stress = self.cfg["seeds"]["stress"]
        cases = [c for c in self.cases if c["scenario"] in stress["scenarios"]]
        for age in stress["ages_ms"]:
            comparisons.append(
                self.comparison(
                    f"stress_{age}",
                    self.state["best"],
                    stress["seed"],
                    "holdout",
                    cases=cases,
                    age=age,
                )
            )
        accepted = all(c["all_passed"] for c in comparisons)
        final_ref = immutable_json(
            self.root / "independent_final.json",
            dict(
                frozen_candidate=freeze,
                accepted=accepted,
                nominal=[c["counts"] for c in comparisons[: len(self.cfg["seeds"]["final"])]],
                stress=[c["counts"] for c in comparisons[len(self.cfg["seeds"]["final"]) :]],
                feedback_used_for_training_or_selection=False,
                acceptance_scope=self.cfg["relative_gates"].get("acceptance_scope", "all_declared"),
                source_gaps=[
                    [r["scenario"] for r in c["rows"] if not r["checks"]["teacher_qualified"]]
                    for c in comparisons
                ],
            ),
        )
        from native_stand.artifacts import evaluation

        result = evaluation.build_result(
            model=dict(checkpoint=self.state["best"]["path"], sha256=self.state["best"]["sha256"]),
            protocol=dict(version=VERSION, frozen_candidate=freeze),
            conditions=[
                dict(
                    condition=f"{c['seed']}_{c['actor_age_ms']}_{r['scenario']}",
                    per_env=[
                        dict(
                            status="UNKNOWN"
                            if not r.get("required", True)
                            else "COMPLETED"
                            if r["pass_retention"]
                            else "FAILED",
                            **r,
                        )
                    ],
                )
                for c in comparisons
                for r in c["rows"]
            ],
            notes="Limited frozen vM1 MuJoCo Teacher fidelity; not full DR, Isaac, ARM or hardware acceptance",
        )
        result["capability_accepted"] = accepted
        evaluation_path = self.context.run_dir / "evaluations/iteration_final.json"
        immutable_json(evaluation_path, result)
        evaluation.register(
            self.context.run_dir / "evaluations", kind="final", path=evaluation_path, result=result
        )
        if accepted and self.cfg["export"].get("kind") == "actor_initialization":
            self.finish(
                "ACCEPTED_LIMITED_MUJOCO",
                freeze=freeze,
                final=final_ref,
                actor_initialization=self.state["best"],
            )
        elif accepted:
            self.guard()
            self.save("export")
            from native_stand.artifacts.checkpoint import load_actor_source
            from native_stand.artifacts.deployment import export_package, job_dependencies
            from native_stand.learning.inference import InferenceSpec
            from native_stand.simulation.deployment_golden import export_motion_review

            output = self.context.run_dir / "deployment"
            export_package(
                load_actor_source(self.state["best"]["path"]),
                InferenceSpec.from_record(self.recipe.student),
                output,
                execution=dict(
                    control=self.job.as_run_record()["control"],
                    observation=self.job.as_run_record()["observation"],
                    timing=self.job.assets.get("delayed_execution"),
                    hardware_output="OFF",
                    C_core="rl_policy_core_v1",
                    **(
                        {"acceptance_scope": self.cfg["relative_gates"]["acceptance_scope"]}
                        if "acceptance_scope" in self.cfg["relative_gates"]
                        else {}
                    ),
                ),
                dependencies=job_dependencies(self.job)
                + (
                    [
                        self.continuation["evidence"],
                        *[
                            self.reused_evidence["manifest"][k]
                            for k in ("run", "budget", "qualification", "comparison")
                        ],
                    ]
                    if self.reused_evidence
                    else []
                )
                + (
                    [
                        reference(self.root / "candidate_freeze.json"),
                        reference(self.root / "independent_final.json"),
                        *(
                            [reference(self.root / "teacher_selection.json")]
                            if self.cfg.get("teacher_selection")
                            else []
                        ),
                    ]
                    if "acceptance_scope" in self.cfg["relative_gates"]
                    else []
                ),
                onnx=True,
                index=self.context.refs,
            )
            golden = export_motion_review(
                output,
                self.root / "deployment_review",
                _bound(self.state["best_comparison"])["rows"],
                self.cfg["export"],
            )
            self.finish(
                "ACCEPTED_LIMITED_MUJOCO",
                freeze=freeze,
                final=final_ref,
                deployment=str(output),
                golden=golden,
            )
        else:
            self.finish("NOT_ACCEPTED", freeze=freeze, final=final_ref)

    def run(self):
        if self.state["status"] in TERMINAL:
            return True
        if not self.select_teacher_route():
            return True
        if self.state["best_comparison"] is None:
            tag = (
                "baseline"
                if not self.stages
                else f"stage_{self.state['matrix_stage']:02d}_baseline"
            )
            if self.stages:
                from native_stand.tasks.motion.replication_selection import compare

                full = self.comparison(
                    "initial_all_capabilities",
                    self.state["best"],
                    self.cfg["seeds"]["development"],
                    "development",
                    cases=self.all_cases,
                )
                wanted = {c["scenario"] for c in self.cases}
                rows = [r for r in full["rows"] if r["scenario"] in wanted]
                active = compare(
                    {r["scenario"]: r["student"] for r in rows},
                    {r["scenario"]: r["teacher"] for r in rows},
                    {s: self.groups[s] for s in wanted},
                    self.cfg["relative_gates"],
                )
                active.update(
                    actor=self.state["best"],
                    seed=self.cfg["seeds"]["development"],
                    role="development",
                    actor_age_ms=None,
                    final_feedback=False,
                )
                immutable_json(self.root / f"comparisons/{tag}.json", active)
            else:
                self.comparison(
                    tag, self.state["best"], self.cfg["seeds"]["development"], "development"
                )
            self.state["best_comparison"] = reference(self.root / f"comparisons/{tag}.json")
            self.save("baseline_complete")
        if self.continuation and self.state["learner_comparison"] is None:
            self.comparison(
                "continuation_baseline",
                self.state["learner"],
                self.cfg["seeds"]["development"],
                "development",
            )
            self.state["learner_comparison"] = reference(
                self.root / "comparisons/continuation_baseline.json"
            )
            self.save("continuation_actor_verified")
        while self.state["status"] != "FINAL":
            self.guard()
            comparison = _bound(self.state["best_comparison"])
            source_gaps = [
                dict(
                    scenario=r["scenario"],
                    teacher=r["teacher"].get("capability"),
                    checks=r["checks"],
                )
                for r in comparison["rows"]
                if not r["checks"]["teacher_qualified"]
            ]
            if comparison["counts"]["teacher_qualified"] != len(self.cases):
                qualified_only = (
                    self.cfg["relative_gates"].get("acceptance_scope")
                    == "teacher_qualified_only_v1"
                )
                if not self.stages and not qualified_only:
                    self.finish("SOURCE_GAP", source_failures=source_gaps)
                    return True
                write_json(
                    self.root / "source_gaps.json",
                    dict(
                        source_failures=source_gaps,
                        acceptance_blocked=not qualified_only,
                        policy="qualified Teacher conditions only; source gaps remain reported"
                        if qualified_only
                        else "continue useful core reteaching; never remove failed capabilities or export accepted",
                    ),
                )
                if qualified_only and not comparison["coverage_passed"]:
                    self.finish("SOURCE_GAP", source_failures=source_gaps)
                    return True
            minimum_met = self.state["completed_blocks"] >= self.cfg.get("min_blocks", 0)
            if comparison["all_passed"] and minimum_met:
                if self.stages and self.state["matrix_stage"] + 1 < len(self.stages):
                    self.state["matrix_stage"] += 1
                    self.state["no_improvement"] = 0
                    self.activate_stage()
                    tag = f"stage_{self.state['matrix_stage']:02d}_baseline"
                    self.comparison(
                        tag, self.state["best"], self.cfg["seeds"]["development"], "development"
                    )
                    self.state["best_comparison"] = reference(self.root / f"comparisons/{tag}.json")
                    self.save("capability_stage_unlocked")
                    continue
                break
            if minimum_met and self.state["no_improvement"] >= self.cfg["patience"]:
                if self.adapt(comparison):
                    continue
                if self.stages:
                    self.comparison(
                        "terminal_all_capabilities",
                        self.state["best"],
                        self.cfg["seeds"]["development"],
                        "development",
                        cases=self.all_cases,
                    )
                immutable_json(
                    self.root / "plateau_review.json",
                    dict(
                        reason="No development improvement; offline_best and latest_full both evaluated; stop repeating identical BC",
                        best=self.state["best"],
                        failures=[
                            dict(scenario=r["scenario"], checks=r["checks"])
                            for r in comparison["rows"]
                            if not r["pass_retention"]
                        ],
                        admission_files=[
                            str(p) for p in sorted(self.root.glob("block_*/admission.json"))
                        ],
                        review=[
                            "coverage",
                            "Teacher applicability/UNKNOWN",
                            "physical target errors",
                            "timing",
                            "checkpoint selection",
                        ],
                        final_used=False,
                    ),
                )
                self.finish(
                    "SOURCE_GAP" if source_gaps else "PLATEAU_REVIEW",
                    **(dict(source_failures=source_gaps) if source_gaps else {}),
                )
                return True
            if (
                self.cfg["max_blocks"] is not None
                and self.state["completed_blocks"] >= self.cfg["max_blocks"]
            ):
                self.finish("BLOCK_LIMIT")
                return True
            self.block(self.state["completed_blocks"] + 1)
        self.final()
        return True


def execute(job, context, *, stop_requested, on_round_complete, on_round_saved, runner=None):
    from .owner import DiagnosticPool

    pool = runner or DiagnosticPool(job.supervision.iteration["resources"]["workers"])
    try:
        workflow = Iteration(job, context, stop_requested, on_round_complete, on_round_saved, pool)
        return workflow.run()
    except Stopped:
        return False
    finally:
        if runner is None:
            pool.close()
