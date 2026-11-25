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


def _settled(refs, task, paths, *, repair_mode=None):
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
    failure = state["failure"] or ""
    if repair_mode == relay.PAIRED_REPAIR:
        relevant = failure.startswith(
            (
                'RuntimeError("Shared world found insufficient C-adopted rows',
                "PairedCoverageError('Shared world found insufficient C-adopted rows",
            )
        )
    else:
        relevant = failure == "StairStepFault('step safety: runtime fault')"
    if repair_mode is None:
        terminal = state["status"] in ("COMPLETED", "STOPPED_BOUNDED") and not failure
    else:
        terminal = (
            state["status"] == "FAILED"
            and relevant
            and budget["attempts"][state["attempt_id"]]["status"] == "FAILED"
        )
    if (
        run["run_id"] != state["run_id"]
        or run["config"]["task"] != task
        or not terminal
        or state["stage"] != "formal"
        or not budget["authorized"]
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or sum(a["updates"] for a in budget["attempts"].values() if a["stage"] == "formal") != used
        or state["updates_used"] != used
        or not 0 < latest.get("update", 0) <= used <= limit
        or (task == "stair" and repair_mode is None and latest["update"] != used)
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
        or value["paired"] != relay.paired_recipe(value["paired"].get("version"))
        or job.storage.background_checkpoints
        or job.storage.checkpoint_every_updates != relay.REVIEW_UPDATES
        or job.runtime.envs < 2
        or job.runtime.envs > 4096
        or job.runtime.steps_per_env < 16
        or job.limits.chain_wall_s is not None
        or job.limits.sample_limit is not None
    ):
        raise ValueError("Shared-world recipe needs a synchronous save at every course review")
    mode = job.assets[CONTINUATION_KEY]["mode"]
    recipes = {
        relay.CONTINUATION: relay.PAIRED,
        relay.PAIRED_REPAIR: relay.PAIRED_COVERAGE,
        relay.PAIRED_FLAT_REPAIR: relay.PAIRED_FLAT_GUARD,
        relay.PAIRED_PLANE_REPAIR: relay.PAIRED_REHEARSAL_PLANE,
        relay.PAIRED_DETECTION_REPAIR: relay.PAIRED_FLAT_DETECTION,
    }
    if recipes.get(mode) != value["paired"]["version"]:
        raise ValueError("The shared-world continuation must carry its exact recipe")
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
    if bound.get("mode") in relay.PAIRED_REPAIRS:
        return _repair_continuation(job, paths, bound)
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


def _repair_continuation(job, paths, bound):
    required = {"source_run", "source_state", "source_budget"}
    mode = bound["mode"]
    flat_repair = mode != relay.PAIRED_REPAIR
    fault_keys = {"source_fault"} if flat_repair else set()
    if set(bound) != required | {"mode", "target_run"} | fault_keys:
        raise ValueError("Paired repair requires sealed predecessor references")
    target = Path(bound["target_run"])
    if (
        not target.is_absolute()
        or target.name != job.name
        or target.resolve() == Path(bound["source_run"]["path"]).resolve().parent
    ):
        raise ValueError("Paired repair is assigned to one new run")
    refs = {k: bound[k] for k in sorted(required)}
    run, state, save, used, left = _settled(refs, "stair", paths, repair_mode=mode)
    budget = _read_ref(refs["source_budget"])
    prior = run["config"]
    current = job.as_run_record()
    previous_runtime = paths.view(prior["assets"][relay.RUNTIME])
    from_version, to_version = {
        relay.PAIRED_REPAIR: (relay.PAIRED, relay.PAIRED_COVERAGE),
        relay.PAIRED_FLAT_REPAIR: (relay.PAIRED_COVERAGE, relay.PAIRED_FLAT_GUARD),
        relay.PAIRED_PLANE_REPAIR: (relay.PAIRED_FLAT_GUARD, relay.PAIRED_REHEARSAL_PLANE),
        relay.PAIRED_DETECTION_REPAIR: (relay.PAIRED_REHEARSAL_PLANE, relay.PAIRED_FLAT_DETECTION),
    }[mode]
    expected_runtime = {**previous_runtime, "paired": relay.paired_recipe(to_version)}
    mutable_assets = {"source_release", CONTINUATION_KEY, relay.RUNTIME}
    per_policy = {"motion": used, "stair": used}
    if (
        job.limits.formal_updates != left
        or budget.get("ppo_learner_updates") != per_policy
        or {
            name: sum(
                a.get("ppo_learner_updates", {}).get(name, 0) for a in budget["attempts"].values()
            )
            for name in per_policy
        }
        != per_policy
        or budget["used"]["smoke"] != 0
        or save
        != {
            "path": str(job.initialization.checkpoint.resolve()),
            "sha256": job.initialization.sha256,
        }
        or job.assets[relay.RUNTIME] != expected_runtime
        or previous_runtime["paired"] != relay.paired_recipe(from_version)
        or any(
            paths.view(prior[key]) != current[key]
            for key in (
                "task",
                "algorithm",
                "backend",
                "model",
                "observation",
                "action",
                "control",
                "ppo",
                "runtime",
                "curriculum",
                "reward",
                "evaluation",
                "notifications",
                "storage",
            )
        )
        or {k: paths.view(v) for k, v in prior["assets"].items() if k not in mutable_assets}
        != {k: v for k, v in job.assets.items() if k not in mutable_assets}
    ):
        raise ValueError("Paired repair must preserve both learners and the exact remaining grant")
    if flat_repair:
        fault_path = bound["source_fault"]
        attempt = budget["attempts"][state["attempt_id"]]
        if (
            Path(fault_path["path"]).resolve()
            != Path(attempt["output_dir"]).resolve() / "runtime_fault_detail.json"
        ):
            raise ValueError(
                "Paired projection repair needs the failed attempt's pre-reset receipt"
            )
        fault = _read_ref(fault_path)
        _validate_projection_receipt(fault, used)
        if mode == relay.PAIRED_DETECTION_REPAIR:
            _validate_matched_flat_guide_receipt(fault, prior["runtime"]["envs"], previous_runtime)
            if state["latest_model"]["update"] != used:
                raise ValueError("Matched-flat repair requires the incident's final paired save")
        refs["source_fault"] = fault_path
    return run, state, refs


def _validate_projection_receipt(fault, used):
    if (
        fault["update_before_fault"] != used
        or fault["failure"] != "step safety: runtime fault"
        or len(fault["rows"]) != 1
        or fault["impact"] != [False]
        or fault["geometry"]["stair_rows"] != [False]
        or fault["runtime_fault_components"]
        != {
            "closed_chain_error": [False],
            "geometry_clearance": [True],
            "joint_outside": [False],
        }
        or fault["contact_buffer_fault"] != [False]
        or any(v != [False] for k, v in fault["causes"].items() if k != "closure")
    ):
        raise ValueError("Paired repair only accepts a single flat projection fault receipt")


def _validate_matched_flat_guide_receipt(fault, num_envs, runtime):
    from math import isfinite

    stairs, matched, _ = relay.paired_cohort_counts(num_envs, runtime["paired"])
    (row,) = fault["rows"]
    (age,) = fault["stair_age_s"]
    (gaps,) = fault["geometry"]["gaps_m"]
    limit = fault["severe_penetration_m"]
    if not (
        type(row) is int
        and stairs <= row < stairs + matched
        and isfinite(age)
        and age > 0
        and limit == 0.005
        and all(isfinite(g) for g in gaps)
    ):
        raise ValueError("Expected a matched-flat guard fault after actual Stair control")
    affected = [shape for g, shape in zip(gaps, fault["colliders"], strict=True) if g < -limit]
    if not affected or any(
        s["type"] != "Cylinder" or not s["body"].startswith("guide_wheel_") for s in affected
    ):
        raise ValueError("Expected only guide-wheel projection violations on the flat control")


def validate_paired_learner(payload, prior, job):
    from native_stand.learning.ppo.dual_adam import DualAdam

    motion = payload.get("paired_motion", {})
    optimizer = motion.get("optimizer", {})
    if (
        motion.get("counters") != payload["counters"]
        or motion.get("critic_privileged_version") != relay.MOTION_CRITIC
        or motion.get("output_contract") != prior.get("output_contract")
        or motion.get("action_version") != prior.get("action_version")
        or motion.get("interface_version") != prior.get("interface_version")
        or motion.get("execution_timing") != prior.get("execution_timing")
        or motion.get("network_architecture")
        != {**prior["network_architecture"], "critic_input": relay.MOTION_CRITIC_DIM}
        or motion.get("warmup_updates_done") != 0
        or motion.get("source_policy_retention") != prior.get("source_policy_retention")
        or any(
            key not in motion for key in ("actor", "critic", "std", "source_anchor_runtime_state")
        )
        or optimizer.get("version") != DualAdam.VERSION
        or any(not optimizer.get(name, {}).get("state") for name in ("actor", "critic"))
        or optimizer["actor"]["param_groups"][0]["lr"]
        != job.assets[relay.RUNTIME]["paired"]["motion_actor_lr"]
    ):
        raise ValueError("Paired checkpoint lacks the aligned Motion learner and Adam states")
    return motion
