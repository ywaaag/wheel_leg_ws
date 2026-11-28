"""Small explicit supervision recipe: ordered phases, bounded repetitions."""

from dataclasses import asdict, dataclass

PRECOMPUTED_LABELS = {
    "precomputed_physical_labels_v1": "stair_atomic_physical",
    "precomputed_jump_relay_labels_v1": "tanh",
    "precomputed_jump_relay_history_labels_v2": "tanh",
}


@dataclass(frozen=True)
class TeacherConfig:
    name: str
    path: str
    sha256: str
    inference: dict
    labels: dict
    priority: int = 0
    conditions: dict | None = None
    qualified: bool = True
    observation_domain: dict | None = None
    observation_adapter: str | None = None
    action_adapter: str | None = None

    def __post_init__(self):
        if self.observation_domain is not None:
            from native_stand.tasks.motion.teacher_domain import validate

            validate(self.observation_domain)
            if (
                self.inference["input_dim"] != 31
                or self.labels.get("kind") != "motion_contract"
                or not self.inference["output_contract"]["action_version"].startswith("motion")
            ):
                raise ValueError("Observable Motion domain requires Motion31 input")


@dataclass(frozen=True)
class PhaseConfig:
    operation: str
    steps: int = 0
    rounds: int = 0
    policy: str = "student"
    final: bool = False

    def __post_init__(self):
        if type(self.final) is not bool or self.final and self.operation != "compare":
            raise ValueError("Final holdout flag only belongs to compare")
        if self.policy != "student" and self.operation != "collect":
            raise ValueError("Explicit behavior policy only belongs to collect")
        if self.operation not in ("collect", "label", "fit", "compare", "export"):
            raise ValueError("Unknown supervision phase")
        if type(self.steps) is not int or type(self.rounds) is not int:
            raise ValueError("Phase counts must be integers")
        if (
            self.operation not in ("collect", "compare")
            and self.steps
            or self.operation != "fit"
            and self.rounds
        ):
            raise ValueError("steps only belongs to collect; rounds only belongs to fit")
        if self.steps < 0 or self.rounds < 0:
            raise ValueError("Negative supervision consumption")
        if self.operation == "collect" and self.steps == 0:
            raise ValueError("Collection requires a bounded physical step budget")
        if self.operation == "fit" and self.rounds == 0:
            raise ValueError("Fit requires supervised rounds")


@dataclass(frozen=True)
class SupervisionConfig:
    teachers: tuple[TeacherConfig, ...]
    phases: tuple[PhaseConfig, ...]
    student: dict
    student_labels: dict
    dataset: dict
    repetitions: int = 1
    batch_size: int = 256
    learning_rate: float = 0.001
    validation_fraction: float = 0.2
    holdout_fraction: float = 0.2
    initial_student: dict | None = None
    rehearsal: tuple[dict, ...] = ()
    objective: dict | None = None
    selection_metrics: tuple[str, ...] = ("continuous_10s_rate", "rise_success_rate")
    loss: dict | None = None
    iteration: dict | None = None

    def __post_init__(self):
        from native_stand.learning.distillation.objective import validate_objective

        validate_objective(self.objective, self.student.get("kind"))
        allowed = (
            {"continuous_10s_rate", "rise_success_rate"},
            {"teacher_rise_retention", "teacher_hold_retention"},
        )
        if len(self.selection_metrics) != 2 or set(self.selection_metrics) not in allowed:
            raise ValueError("Explicit rise/hold closed-loop selection priority required")
        names = {t.name for t in self.teachers}
        if any(p.policy != "student" and p.policy not in names for p in self.phases):
            raise ValueError("Collection policy must name an explicit Teacher")
        if self.iteration is not None:
            from .iterative_supervision import validate_recipe

            validate_recipe(self)
        if self.loss is not None:
            if (
                set(self.loss) - {"sensitivity"} != {"kind", "leg_scale_rad", "wheel_scale_rad_s"}
                or self.loss["kind"] != "motion_physical_huber"
            ):
                raise ValueError("Unknown explicit supervision loss")
            import math

            if any(
                not isinstance(self.loss[k], int | float)
                or not math.isfinite(self.loss[k])
                or self.loss[k] <= 0
                for k in ("leg_scale_rad", "wheel_scale_rad_s")
            ):
                raise ValueError("Positive physical loss scales required")
            if self.student_labels.get("kind") != "motion_contract":
                raise ValueError("Motion physical Huber requires Motion label contract")
            if "sensitivity" in self.loss:
                from native_stand.learning.distillation.sensitivity import validate

                validate(self.loss["sensitivity"])
                if self.student.get("input_dim") != 31 or self.student.get("kind") != "tanh":
                    raise ValueError("Local response requires the explicit Motion31 Tanh Actor")
        if not self.teachers or len({t.name for t in self.teachers}) != len(self.teachers):
            raise ValueError("Unique explicit Teachers required")
        if self.repetitions < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("Invalid bounded supervision settings")
        if not self.phases or not any(p.operation == "fit" for p in self.phases):
            raise ValueError("Supervision requires a real fit phase")
        if (
            self.student.get("kind")
            in (
                "recovery_physical",
                "stair_recovery_physical",
                "stair_autonomous_physical",
                "stair_atomic_physical",
            )
            and self.student_labels.get("kind") != "physical"
        ):
            raise ValueError("Recovery deterministic Actor already emits physical labels")
        for teacher in self.teachers:
            if teacher.observation_adapter not in (
                None,
                "jump37_to_motion31_v1",
                "stair26_to_stair25_v1",
                "stair26_to_recovery31_v1",
                "stair49_to_stair25_v1",
                "stair49_to_recovery31_v1",
            ):
                raise ValueError("Unsupported Teacher observation adapter")
            if teacher.action_adapter not in (None, "motion_no_C_spring_to_jump_C_spring_v1"):
                raise ValueError("Unsupported Teacher executor adapter")
            if (
                teacher.inference.get("kind") == "recovery_physical"
                and teacher.labels.get("kind") != "physical"
            ):
                raise ValueError("Recovery Teacher output must not be cubic-decoded twice")
        final_seen = False
        expected = PRECOMPUTED_LABELS.get(self.dataset.get("kind"))
        labelled = expected is not None
        if (
            type(self.fit_epochs_per_round) is not int
            or not 1 <= self.fit_epochs_per_round <= 64
            or self.fit_epochs_per_round != 1
            and self.dataset.get("kind")
            not in ("precomputed_jump_relay_labels_v1", "precomputed_jump_relay_history_labels_v2")
        ):
            raise ValueError("Batched fit epochs require bounded Jump relay supervision")
        if labelled and (
            self.student.get("kind") != expected
            or tuple(p.operation for p in self.phases) != ("fit",)
            or self.repetitions != 1
            or self.rehearsal
            or self.iteration is not None
        ):
            raise ValueError(
                "Precomputed labels require one bounded fit and explicit source identities"
            )
        fitted = False
        for phase in self.phases:
            if final_seen and phase.operation != "export":
                raise ValueError("Final closed-loop holdout cannot select or feed later fitting")
            final_seen |= phase.final
            if phase.operation == "collect":
                labelled = False
            if phase.operation == "label":
                labelled = True
            if phase.operation == "fit":
                if not labelled:
                    raise ValueError("fit requires a preceding label phase")
                fitted = True
            if phase.operation in ("compare", "export") and not fitted:
                raise ValueError("Postprocessing requires a preceding fit")
        if self.repetitions > 1 and self.phases[0].operation not in ("collect", "label"):
            raise ValueError("Repeated recipe must establish its data domain")

    @classmethod
    def from_record(cls, record):
        return cls(
            **{
                **record,
                "teachers": tuple(TeacherConfig(**r) for r in record["teachers"]),
                "phases": tuple(PhaseConfig(**r) for r in record["phases"]),
                "rehearsal": tuple(record.get("rehearsal", ())),
                "selection_metrics": tuple(
                    record.get("selection_metrics", ("continuous_10s_rate", "rise_success_rate"))
                ),
            }
        )

    def record(self):
        result = asdict(self)
        for teacher in result["teachers"]:
            for key in ("observation_adapter", "action_adapter"):
                if teacher[key] is None:
                    teacher.pop(key)
        if self.selection_metrics == ("continuous_10s_rate", "rise_success_rate"):
            result.pop("selection_metrics")
        if self.objective is None:
            result.pop("objective")
            for phase in result["phases"]:
                if phase["policy"] == "student":
                    phase.pop("policy")
                if not phase["final"]:
                    phase.pop("final")
        elif self.loss is None:
            result.pop("loss")
        if self.iteration is None:
            result.pop("iteration")
        return result

    @property
    def fit_epochs_per_round(self):
        return self.dataset.get("fit_epochs_per_round", 1)

    @property
    def rounds(self):
        count = self.repetitions * sum(p.rounds for p in self.phases)
        if self.iteration is not None:
            blocks = self.iteration["max_blocks"]
            if self.iteration.get("continuation"):
                count = max(p["rounds"] for p in self.iteration["continuation"]["profiles"])
            return None if blocks is None else blocks * count
        return count

    def plan(self):
        result = dict(
            phases=[asdict(p) for p in self.phases],
            repetitions=self.repetitions,
            supervised_rounds=self.rounds,
            collection_policy_steps=self.repetitions
            * sum(p.steps * (2 if p.operation == "compare" else 1) for p in self.phases),
            PPO_updates=0,
            starts_engine=False,
            writes=False,
        )
        if self.iteration is not None:
            from .iterative_supervision import plan

            result["iteration"] = plan(self)
            result["collection_policy_steps"] = None
        if self.fit_epochs_per_round != 1:
            result["fit_epochs_per_round"] = self.fit_epochs_per_round
        return result


def precomputed_validator(job):
    """Resolve the registered task's label contract at both fit boundaries."""
    if job.supervision.dataset.get("kind") not in PRECOMPUTED_LABELS:
        return None
    from importlib import import_module

    from native_stand.tasks.registry import get_task_definition

    path = get_task_definition(job.task).get("supervision_contracts", {}).get(job.action.version)
    module = import_module(path) if path else None
    declared = getattr(module, "LABEL_KINDS", (getattr(module, "LABELS", None),))
    if job.supervision.dataset["kind"] not in declared:
        raise ValueError("Precomputed labels do not belong to the registered task contract")
    return module.validate_label_batch


def preflight(job):
    """Actual submission boundary: verify only resources used by this recipe."""
    from native_stand.artifacts.dataset import expand_sources, rehearsal_sources
    from native_stand.artifacts.io import file_sha256, read_json
    from native_stand.artifacts.runtime_paths import RuntimePaths, execution_job
    from native_stand.learning.distillation.routing import ActionLabels
    from native_stand.learning.inference import InferenceSpec

    paths = RuntimePaths.from_assets(job.assets)
    job = execution_job(job)
    recipe = job.supervision
    refs = [dict(path=t.path, sha256=t.sha256) for t in recipe.teachers]
    refs.append(recipe.dataset)
    refs.extend(recipe.dataset.get("label_sources", ()))
    if recipe.initial_student:
        refs.append(recipe.initial_student)
    for ref in refs:
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Supervision input SHA differs")
    if recipe.dataset.get("kind") == "legacy_episode_index_v1":
        for ref in paths.view(read_json(recipe.dataset["path"])):
            if file_sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("Legacy dataset member SHA differs")
    else:
        expand_sources(recipe.dataset)
    for ref in recipe.rehearsal:
        rehearsal_sources(ref)
    for teacher in recipe.teachers:
        InferenceSpec.from_record(teacher.inference)
        ActionLabels(**teacher.labels)
    ActionLabels(**recipe.student_labels)
    student = InferenceSpec.from_record(recipe.student)
    validate_labels = precomputed_validator(job)
    if validate_labels is not None:
        import numpy as np

        from native_stand.artifacts.checkpoint import load_actor_source
        from native_stand.learning.distillation.loop import load_dataset
        from native_stand.learning.inference import from_source

        with np.load(recipe.dataset["path"], allow_pickle=False) as labels:
            validate_labels(
                job, load_dataset(recipe.dataset["path"]), labels["valid"], labels["roles"]
            )
        if recipe.initial_student:
            previous = load_actor_source(recipe.initial_student["path"])
            if (
                previous.sha256 != recipe.initial_student["sha256"]
                or previous.payload.get("inference_spec") is None
                or "optimizer" in previous.payload
            ):
                raise ValueError(
                    "A new supervision domain starts from an identified Actor-only state"
                )
            from_source(previous, student)
    if student.kind == "stair_autonomous_physical":
        from native_stand.artifacts.checkpoint import load_actor_source
        from native_stand.learning.inference import load_model
        from native_stand.tasks.stair.autonomous_supervision import RECOVERY_VIEW, STAIR_VIEW

        prior = next(t for t in recipe.teachers if t.observation_adapter == STAIR_VIEW)
        model = load_model(
            recipe.initial_student["path"], student, sha256=recipe.initial_student["sha256"]
        )
        model.actor.verify_prior(load_actor_source(prior.path))
        if model.actor.tail_prior is not None:
            recovery = next(t for t in recipe.teachers if t.observation_adapter == RECOVERY_VIEW)
            model.actor.verify_recovery(load_actor_source(recovery.path))
    if recipe.iteration is not None:
        from .iterative_supervision import preflight as iteration_preflight

        iteration_preflight(job)
    if job.assets.get("stair_distillation"):
        from .stair_supervision import validate

        validate(job)
    return dict(status="CPU_SUPERVISION_PREFLIGHT", physical_preflight=False)


def semantic_identity(recipe):
    """Relocation changes paths, not the contract or dependency digest."""

    def identity(value):
        if isinstance(value, dict):
            bound = (
                isinstance(value.get("path"), str)
                and isinstance(value.get("sha256"), str)
                and len(value["sha256"]) == 64
            )
            return {
                k: identity(v)
                for k, v in value.items()
                if not (bound and k == "path") and not (k == "observation_domain" and v is None)
            }
        if isinstance(value, list | tuple):
            return [identity(v) for v in value]
        return value

    from native_stand.artifacts.io import json_digest

    return json_digest(identity(recipe.record()))
