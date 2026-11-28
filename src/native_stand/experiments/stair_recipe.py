"""Derive an executable Stair BC job from qualified and partitioned replay receipts."""

from __future__ import annotations

from pathlib import Path

from native_stand.artifacts.checkpoint import load_source
from native_stand.artifacts.io import file_sha256, read_json, write_json_new
from native_stand.learning.inference import InferenceSpec

from .stair_supervision import make_anchor_dataset, validate


def _ref(path):
    return dict(path=str(Path(path).resolve()), sha256=file_sha256(path))


def anchor_protocol(qualification, plan, output):
    qual = read_json(qualification)
    model = next(
        row["model"] for row in qual["results"] if row["model"]["name"] == qual["ranking"][0]
    )
    return {
        **plan["replay"],
        "partition": "train",
        "groups": plan["anchor_groups"],
        "models": [model],
        "output": str(Path(output).resolve()),
    }


def build_recipe(qualification, anchor_result, design, output):
    plan = read_json(design)
    q, a = _ref(qualification), _ref(anchor_result)
    qual = read_json(qualification)
    teacher = next(r["model"] for r in qual["results"] if r["model"]["name"] == qual["ranking"][0])
    parent = read_json(teacher["run"]["path"])["config"]
    inference = load_source(teacher["checkpoint"]["path"]).payload["inference_spec"]
    policy = InferenceSpec.from_record(inference)
    width = (256, 128, 64)
    student = {**policy.record(), "hidden_dims": list(width)}
    output = Path(output).resolve()
    dataset, envelope = make_anchor_dataset(
        q, a, {int(k): v for k, v in plan["anchor_roles"].items()}, output.parent / "anchor_dataset"
    )
    cohort = {
        **{
            k: plan[k]
            for k in (
                "version",
                "patience",
                "replay",
                "train_groups",
                "development_groups",
                "holdout_groups",
            )
        },
        "qualification": q,
        "envelope": envelope,
        "design": _ref(design),
    }
    job = dict(
        schema_version=1,
        name=output.stem,
        preset="motion48_supported_v1",
        task="stair",
        algorithm="distillation",
        backend="cpu",
        model={**parent["model"], "actor_hidden_dims": list(width)},
        action=parent["action"],
        observation=parent["observation"],
        control=parent["control"],
        runtime=dict(
            envs=1,
            steps_per_env=1,
            seed=2026112405,
            device="cpu",
            headless=True,
            **{
                k: parent["runtime"][k]
                for k in (
                    "source_release_root",
                    "source_release_mount",
                    "source_release_mount_uuid",
                )
            },
        ),
        limits=dict(smoke_updates=0, formal_updates=0, chain_wall_s=10800, evaluation_wall_s=1200),
        storage=dict(
            tensorboard=False, max_output_bytes=768 * 2**20, terminal_reserve_bytes=16 * 2**20
        ),
        assets=dict(
            stair_distillation=cohort,
            delayed_execution=parent["assets"]["delayed_execution"],
        ),
        supervision=dict(
            teachers=[
                dict(
                    name=teacher["name"],
                    **teacher["checkpoint"],
                    inference=inference,
                    labels=dict(kind="physical"),
                )
            ],
            dataset=dataset,
            student=student,
            student_labels=dict(kind="physical"),
            phases=plan["phases"],
            objective=plan["bc_objective"],
            batch_size=256,
            learning_rate=0.0006,
        ),
    )
    write_json_new(output, job)
    from .config import load_job_config

    validate(load_job_config(output))
    return dict(config=_ref(output), dataset=dataset, envelope=envelope, teacher=teacher)
