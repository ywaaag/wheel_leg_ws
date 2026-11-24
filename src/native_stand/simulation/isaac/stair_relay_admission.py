"""Bind a shared-world grant to two settled, immutable parent runs."""

from pathlib import Path

from native_stand.artifacts.io import file_sha256, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.tasks.stair import firmware_relay as relay
from native_stand.tasks.stair.spec import CONTINUATION_KEY, EDGE_CATCH_REWARD

GRANT = "motion_stair_paired_training_grant_v1"


def _read_ref(ref):
    if set(ref) != {"path", "sha256"} or file_sha256(ref["path"]) != ref["sha256"]:
        raise ValueError("Shared-world dependency identity differs")
    return read_json(ref["path"])


def _settled(refs, task, paths):
    if set(refs) != {"source_run", "source_state", "source_budget"}:
        raise ValueError("Shared-world source needs its run, state and budget")
    parent = Path(refs["source_run"]["path"]).resolve().parent
    for key, ref in refs.items():
        if Path(ref["path"]).resolve() != parent / f"{key.removeprefix('source_')}.json":
            raise ValueError("Shared-world source references must identify one run")
    run, state, budget = (_read_ref(refs[f"source_{k}"]) for k in ("run", "state", "budget"))
    latest = state["latest_model"] or {}
    save = Path(paths.resolve(latest.get("checkpoint", ""))).resolve()
    used = budget["used"]["formal"]
    limit = budget["limits"]["formal"]
    if (
        run["run_id"] != state["run_id"]
        or run["config"]["task"] != task
        or state["status"] not in ("COMPLETED", "STOPPED_BOUNDED")
        or state["stage"] != "formal"
        or state["failure"] is not None
        or not budget["authorized"]
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or sum(a["updates"] for a in budget["attempts"].values() if a["stage"] == "formal") != used
        or state["updates_used"] != used
        or not 0 < latest.get("update", 0) <= used <= limit
        or (task == "stair" and latest["update"] != used)
        or latest["stage"] != "formal"
        or save.parent != parent / "checkpoints"
        or not save.is_file()
        or save.stat().st_size != latest["bytes"]
        or file_sha256(save) != latest["sha256"]
    ):
        raise ValueError(f"{task} needs a settled ledger and its complete saved checkpoint")
    return run, state, {"path": str(save), "sha256": latest["sha256"]}, used, limit - used


def validate_runtime(job):
    value = job.assets.get(relay.RUNTIME, {})
    if (
        set(value) != {"device_library", "device_parity", "paired"}
        or value["paired"] != relay.paired_recipe()
        or job.storage.background_checkpoints
        or job.storage.checkpoint_every_updates != relay.REVIEW_UPDATES
        or job.runtime.envs < 2
        or job.runtime.envs > 4096
        or job.runtime.steps_per_env < 16
        or job.limits.chain_wall_s is not None
        or job.limits.sample_limit is not None
    ):
        raise ValueError("Shared-world recipe needs a synchronous save at every course review")
    ref = value["device_library"]
    parity = _read_ref(value["device_parity"])
    if (
        set(ref) != {"path", "sha256"}
        or parity["firmware_commit"] != relay.FIRMWARE
        or parity["torch_cuda_library"]["sha256"] != ref["sha256"]
        or parity["gpu_uuid"] != job.assets["physical_gpu_uuid"]
        or file_sha256(ref["path"]) != ref["sha256"]
    ):
        raise ValueError("Shared-world C device identity or GPU differs from parity")


def continuation(job):
    from .stair_backend import BINDINGS, LEARNER_SECTIONS

    paths = RuntimePaths.from_assets(job.assets)
    bound = paths.view(job.assets[CONTINUATION_KEY])
    required = {"source_run", "source_state", "source_budget"}
    if (
        set(bound) != required | {"mode", "target_run", "new_authorization", "motion"}
        or bound["mode"] != relay.CONTINUATION
        or Path(bound["target_run"]).name != job.name
        or not Path(bound["target_run"]).is_absolute()
    ):
        raise ValueError("Shared-world grant is assigned to one new run")
    refs = {k: bound[k] for k in sorted(required)}
    run, state, save, stair_used, stair_retired = _settled(refs, "stair", paths)
    motion_run, motion_state, motion, motion_used, motion_retired = _settled(
        bound["motion"], "motion", paths
    )
    current = job.as_run_record()
    old = run["config"]
    if (
        old["reward"]["version"] != EDGE_CATCH_REWARD
        or any(paths.view(old[k]) != current[k] for k in LEARNER_SECTIONS)
        or any(
            paths.view(old["assets"][k]) != job.assets[k]
            for k in BINDINGS
            if k not in ("motion_controller", "motion_controller_run")
        )
        or paths.view(old["assets"]["stair_atomic_policy"]) != job.assets["stair_atomic_policy"]
        or paths.view(old["assets"]["stair_impact_solver"]) != job.assets["stair_impact_solver"]
        or paths.view(old["assets"]["motion_execution_optimization"])
        != job.assets["motion_execution_optimization"]
        or save
        != {
            "path": str(job.initialization.checkpoint.resolve()),
            "sha256": job.initialization.sha256,
        }
        or motion != job.assets["motion_controller"]
        or job.assets["motion_controller_run"] != bound["motion"]["source_run"]
        or motion_run["config"]["runtime"]["steps_per_env"] != job.runtime.steps_per_env
        or old["runtime"]["steps_per_env"] != job.runtime.steps_per_env
    ):
        raise ValueError("Shared-world source learner or physical contract differs")
    approval = _read_ref(bound["new_authorization"])
    if approval != {
        "version": GRANT,
        "status": "APPROVED",
        "target_run": bound["target_run"],
        "paired_updates": job.limits.formal_updates,
        "wall_clock_s": None,
        "motion": {
            "source": bound["motion"],
            "checkpoint": motion,
            "saved_updates": motion_state["latest_model"]["update"],
            "charged_updates": motion_used,
            "retired_updates": motion_retired,
        },
        "stair": {
            "source": refs,
            "checkpoint": save,
            "saved_updates": state["latest_model"]["update"],
            "charged_updates": stair_used,
            "retired_updates": stair_retired,
        },
    }:
        raise ValueError("Shared-world authorization differs from the two settled ledgers")
    return (
        run,
        state,
        {
            **refs,
            **{f"motion_{k}": v for k, v in bound["motion"].items()},
            "new_authorization": bound["new_authorization"],
        },
    )
