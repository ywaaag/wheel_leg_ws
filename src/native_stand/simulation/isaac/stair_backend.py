"""Standalone Stair entry; the same V4 plant and public PPO lifecycle."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.tasks.stair.spec import (
    ACTION,
    ATOMIC_ACTION,
    ATOMIC_REWARDS,
    ATOMIC_ROLLING_REWARD,
    CONTINUATION_KEY,
    CONTINUOUS_REWARDS,
    COURSE,
    CRITIC,
    FAULT_CONTINUATION,
    GRANT_CONTINUATION,
    INTERFACE,
    MOTION_RECEIVE_DENSE_REWARD,
    MOTION_RECEIVE_DENSE_TRANSFER,
    MOTION_RECEIVE_EARLY_REWARD,
    MOTION_RECEIVE_EARLY_REWARDS,
    MOTION_RECEIVE_EARLY_TRANSFER,
    MOTION_RECEIVE_HOLD_GRANT,
    MOTION_RECEIVE_HOLD_REWARD,
    MOTION_RECEIVE_PURE_SUPPORT_REWARDS,
    MOTION_RECEIVE_QUICK_TUCK_REWARD,
    MOTION_RECEIVE_QUICK_TUCK_TRANSFER,
    MOTION_RECEIVE_REWARD,
    MOTION_RECEIVE_REWARDS,
    MOTION_RECEIVE_SETTLE_GRANT,
    MOTION_RECEIVE_SETTLE_REWARD,
    MOTION_RECEIVE_SYM_REWARD,
    MOTION_RECEIVE_SYM_TRANSFER,
    MOTION_RECEIVE_TRAINING_REWARDS,
    MOTION_RECEIVE_TRANSFER,
    NEW_ACTION,
    NEW_REWARD,
    NEW_STAIR_SECONDS,
    PIPELINED_EXECUTION,
    PIPELINED_REWARDS,
    POST_CLEAR_CONTINUATION,
    RECENTER_REWARD,
    REWARD,
    REWARD_CONTRACTS,
    ROLLING_EXECUTIONS,
    ROLLING_FULL_CONTINUATIONS,
    ROLLING_REWARD_TRANSITIONS,
    ROLLING_REWARDS,
    SERIAL_CONTINUATION,
    SERIAL_EXECUTION,
    SERIAL_EXECUTION_KEY,
    SHORT_TREAD_GRANT_KEY,
    SHORT_TREAD_GRANT_VERSION,
    SHORT_TREAD_STOP_REWARD,
    STAIR_IMPACT_SOLVER,
    TREAD_REWARD,
    build_task,
)

from .model_property_reset import ASSET_KEY as PROPERTY_RESET_KEY
from .model_property_reset import VERSION as PROPERTY_RESET

BINDINGS = (
    "motion_controller",
    "motion_controller_run",
    "runtime_template",
    "legacy_manifest",
    "pose_library",
    "frozen_source_root",
    "frozen_bundle",
    "framework_dependency",
    "stair_scene",
    "delayed_execution",
    "motor_limits",
    "physical_gpu_uuid",
)
LEARNER_SECTIONS = ("model", "observation", "action", "control", "ppo")
AFTER_FAULT = "stair_same_course_after_fault_v1"
REPAIRED_SOURCE = "stair_same_course_source_revision_v1"
RECENTER_TRANSITION = "stair_tuck_recenter_transition_v1"
NEW_BUDGET_KEY = "new_stair_budget_transfer"
ATOMIC_BUDGET_KEY = "stair_atomic_budget_transfer"
NEW_GRANT = "stair_training_grant_v1"
SETTLE_ZERO_UPDATE_REPAIR = "stair_settle_v12_zero_update_repair_v1"


def _settle_repair(job, table, target, grant):
    """Bind a single repaired release to the unchanged, never charged v12 allocation."""

    def checked(ref):
        path = Path(ref["path"]).resolve()
        if set(ref) != {"path", "sha256"} or file_sha256(path) != ref["sha256"]:
            raise ValueError("Stair v12 repair reference differs")
        return path, read_json(path)

    original_ref = target["original_allocation"]
    _, original = checked(original_ref)
    failed_dir = Path(original["new_run"]).resolve()
    replacement = failed_dir.with_name(failed_dir.name + "_r1")
    failed_refs = target["failed_run"]
    expected = {
        "version": SETTLE_ZERO_UPDATE_REPAIR,
        "new_run": str(replacement),
        "original_allocation": original_ref,
        "failed_run": failed_refs,
        "formal_updates": grant["formal_updates"],
        "budget_refreshed": False,
    }
    if (
        target != expected
        or job.name != replacement.name
        or original != {**grant, "new_run": str(failed_dir)}
        or set(failed_refs) != {"run", "state", "budget"}
    ):
        raise ValueError("Stair v12 repair must rebind the exact original allocation once")
    records = {}
    for key, ref in failed_refs.items():
        path, data = checked(ref)
        if path != failed_dir / f"{key}.json":
            raise ValueError("Stair v12 repair records must belong to the original run")
        records[key] = data
    state, book, run = (records[k] for k in ("state", "budget", "run"))
    before, after = run["config"], job.as_run_record()
    old_assets = dict(before["assets"])
    new_assets = dict(after["assets"])
    old_assets.pop("source_release", None)
    new_assets.pop("source_release", None)
    new_assets[ATOMIC_BUDGET_KEY] = {**table, "allocation": original_ref}
    limits = {"smoke": 0, "formal": grant["formal_updates"]}
    failure = state.get("failure")
    attempts = book["attempts"]
    if (
        not failure
        or run["run_id"] != state["run_id"]
        or run["run_id"] != failed_dir.name
        or state["status"] != "FAILED"
        or state["stage"] != "formal"
        or state["updates_used"] != 0
        or state["samples_used"] != 0
        or any(
            state.get(k)
            for k in ("latest_model", "continuation_model", "selected_model", "best_model")
        )
        or book["authorized"] is not True
        or book["limits"] != limits
        or book["used"] != {"smoke": 0, "formal": 0}
        or state.get("attempt_id") not in attempts
        or any(
            (row["stage"], row["status"], row["updates"], row["reason"])
            != ("formal", "FAILED", 0, failure)
            for row in attempts.values()
        )
        or any((failed_dir / "checkpoints").glob("*.pt"))
        or json_digest(old_assets) != json_digest(new_assets)
        or any(
            json_digest(value) != json_digest(after[key])
            for key, value in before.items()
            if key not in ("config_path", "config_sha256", "source_root", "name", "assets")
        )
    ):
        raise ValueError("Stair v12 repair needs a settled zero-update failure and unchanged job")
    return {
        "atomic_stair_original_allocation": original_ref,
        **{f"atomic_stair_failed_{key}": ref for key, ref in failed_refs.items()},
    }


def available(job):
    from native_stand.tasks.stair.firmware_relay import ASSET, RUNTIME
    from native_stand.tasks.stair.short_tread import ASSET as SHORT_TREAD

    if SHORT_TREAD in job.assets:
        return False, "Independent short-tread Stair is zero-update preparation only"
    if ASSET in job.assets and RUNTIME not in job.assets:
        return False, "Prepared Stair firmware relay has no bound CUDA library or allocation"
    if job.assets.get("preparation_only") and ("runtime_template" not in job.assets):
        return False, "Stair preparation has no bound V4 plant"
    if importlib.util.find_spec("isaaclab") is None:
        return False, "Stair needs the bound Isaac Lab Python environment"
    return True, ""


def validate_job(job):
    import re

    from native_stand.tasks.motion.delayed_execution import validate_configuration
    from native_stand.tasks.motion.execution_limits import validate as motor_limits
    from native_stand.tasks.stair import phase2
    from native_stand.tasks.stair.course import REVIEW_EVERY
    from native_stand.tasks.stair.firmware_relay import (
        ASSET as FIRMWARE_RELAY,
    )
    from native_stand.tasks.stair.firmware_relay import (
        CONTINUATION as FIRMWARE_CONTINUATION,
    )
    from native_stand.tasks.stair.firmware_relay import PAIRED_REPAIRS
    from native_stand.tasks.stair.short_tread import ASSET as SHORT_TREAD

    build_task(job)
    if not re.fullmatch(r"cuda:[0-9]+", job.runtime.device) or not job.runtime.headless:
        raise ValueError("Stair requires an explicit headless CUDA device")
    if REVIEW_EVERY % job.storage.metrics_every_updates:
        raise ValueError("Stair review update must also write normal PPO metrics")
    if job.limits.smoke_updates:
        raise ValueError("Stair uses one formal stage; use --max-updates for bounded GPU smoke")
    prepared = job.assets.get("preparation_only") is True
    runnable = job.limits.formal_updates > 0
    if prepared == runnable:
        raise ValueError(
            "Stair preparation must have zero updates; execution needs positive limits"
        )
    serial = job.assets.get(SERIAL_EXECUTION_KEY)
    teacher = job.action.version == phase2.ACTION
    relay = FIRMWARE_RELAY in job.assets or SHORT_TREAD in job.assets
    short_stop = job.reward.version == SHORT_TREAD_STOP_REWARD
    receive = job.reward.version in MOTION_RECEIVE_REWARDS
    if serial is not None and (
        serial not in ROLLING_EXECUTIONS
        or (job.reward.version not in PIPELINED_REWARDS and not relay and not teacher)
    ):
        raise ValueError("Unknown Stair execution optimization or unsupported recipe")
    if job.storage.background_checkpoints != (serial == PIPELINED_EXECUTION):
        raise ValueError("Stair pipe requires its explicit background checkpoint configuration")
    if (receive or teacher) and (
        serial != PIPELINED_EXECUTION
        or job.assets.get(PROPERTY_RESET_KEY) != PROPERTY_RESET
        or job.limits.chain_wall_s is not None
        or (job.runtime.envs, job.runtime.steps_per_env) != (2048, 64)
        or job.storage.checkpoint_every_updates != 100
        or job.storage.keep_recent_checkpoints != 2
        or job.storage.tensorboard
        or job.storage.save_traces
    ):
        raise ValueError("Motion receive Stair must keep the bound pipelined plant and save policy")
    if PROPERTY_RESET_KEY in job.assets and (
        job.assets[PROPERTY_RESET_KEY] != PROPERTY_RESET or serial not in ROLLING_EXECUTIONS
    ):
        raise ValueError(
            "Stair model property reset requires the rolling serial execution contract"
        )
    atomic_full = (
        runnable and job.action.version == ATOMIC_ACTION and job.initialization.mode == "full"
    )
    if (CONTINUATION_KEY in job.assets) != (
        atomic_full or (runnable and job.reward.version in (TREAD_REWARD, RECENTER_REWARD))
    ):
        raise ValueError("Stair tread reward requires an explicit terminal continuation")
    if atomic_full and (
        serial not in ROLLING_EXECUTIONS
        or job.assets[CONTINUATION_KEY].get("mode")
        not in (*ROLLING_FULL_CONTINUATIONS, FIRMWARE_CONTINUATION, *PAIRED_REPAIRS)
    ):
        raise ValueError(
            "Atomic Stair full initialization requires its explicit execution continuation"
        )
    if (NEW_BUDGET_KEY in job.assets) != (runnable and job.reward.version == NEW_REWARD):
        raise ValueError("New Stair requires the previous settled allowance and its BC admission")
    if (SHORT_TREAD_GRANT_KEY in job.assets) != (runnable and short_stop):
        raise ValueError("Short-tread stop Stair requires an explicit SHA-bound new grant record")
    if (ATOMIC_BUDGET_KEY in job.assets) != (
        runnable and ((job.reward.version in ATOMIC_REWARDS and not short_stop) or relay)
    ):
        raise ValueError(
            "Atomic Stair requires the exact unspent allowance of its settled predecessor"
        )
    solver = (
        STAIR_IMPACT_SOLVER
        if job.reward.version in (RECENTER_REWARD, *CONTINUOUS_REWARDS) or relay or teacher
        else None
    )
    if job.assets.get("stair_impact_solver") != solver:
        raise ValueError("Stair impact solver must match the recipe's physical contract")
    if prepared and job.assets.keys() <= {
        "preparation_only",
        "stair_impact_solver",
        SERIAL_EXECUTION_KEY,
        PROPERTY_RESET_KEY,
        FIRMWARE_RELAY,
        SHORT_TREAD,
        phase2.ASSET,
    }:
        return
    missing = set(BINDINGS) - job.assets.keys()
    if missing:
        raise ValueError("Stair missing frozen V4 bindings: " + ", ".join(sorted(missing)))
    if any(
        name in job.assets
        for name in (
            "terrain_scene",
            "branch_course",
            "source_policy_retention",
            "wheel_contact_dr",
        )
    ):
        raise ValueError("Stair uses single-step terrain and its own reward and course")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", job.assets["physical_gpu_uuid"]):
        raise ValueError("Stair must bind the intended physical GPU UUID")
    optimization = job.assets.get("motion_execution_optimization")
    if optimization is not None:
        from .response_acceleration import VERSION

        if (
            set(optimization) != {"version", "compile_tensor_tick"}
            or optimization["version"] != VERSION
            or type(optimization["compile_tensor_tick"]) is not bool
        ):
            raise ValueError("Stair V4 execution acceleration contract differs")
    motor_limits(job.assets["motor_limits"])
    validate_configuration(job.assets["delayed_execution"])
    from native_stand.simulation.stair_scene import load_scene

    load_scene(job.assets["stair_scene"])
    if phase2.BALANCE in job.assets:
        phase2_balance_dependencies(job)
    if phase2.SUPPORT_GRANT in job.assets:
        from .stair_phase2_admission import support_grant_references

        support_grant_references(job)
    if job.reward.version in MOTION_RECEIVE_PURE_SUPPORT_REWARDS and runnable:
        atomic_dependencies(job)
    if relay and not prepared:
        from .stair_relay_admission import validate_runtime

        validate_runtime(job)


def phase2_balance_dependencies(job):
    from .stair_phase2_admission import balance_references

    return balance_references(
        job,
        (
            *BINDINGS,
            "motion_execution_optimization",
            "stair_impact_solver",
            SERIAL_EXECUTION_KEY,
            PROPERTY_RESET_KEY,
            "model_index",
        ),
    )


def new_stair_dependencies(job):
    """Transfer only the remaining allowance; the old learner remains archived."""
    if job.action.version != NEW_ACTION:
        return {}
    from native_stand.learning.inference import InferenceSpec
    from native_stand.learning.ppo.stair_continuous import inference_spec

    spec = InferenceSpec.from_record(job.assets["new_stair_policy"])
    inference_spec(spec)
    table = job.assets[NEW_BUDGET_KEY]
    keys = {"old_run", "old_state", "old_budget", "old_allocation", "seed_evidence"}
    if set(table) != keys:
        raise ValueError("New Stair transfer is missing bound records")
    values = {}
    for k, ref in table.items():
        if set(ref) != {"path", "sha256"} or file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("New Stair input record differs: " + k)
        values[k] = read_json(ref["path"])
    run, state, budget = (values[f"old_{k}"] for k in ("run", "state", "budget"))
    root = Path(table["old_run"]["path"]).resolve().parent
    used = budget["used"]["formal"]
    limit = budget["limits"]["formal"]
    allocation = values["old_allocation"]
    latest = state["latest_model"]
    if (
        any(
            Path(table[f"old_{k}"]["path"]).resolve() != root / f"{k}.json"
            for k in ("run", "state", "budget")
        )
        or Path(allocation["new_run"]).resolve() != root
        or run["run_id"] != state["run_id"]
        or run["config"]["reward"]["version"] != RECENTER_REWARD
        or state["status"] != "STOPPED_BOUNDED"
        or state["failure"] is not None
        or type(used) is not int
        or not 0 < used < limit
        or budget["authorized"] is not True
        or budget["used"]["smoke"] != 0
        or sum(a["updates"] for a in budget["attempts"].values()) != used
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or state["updates_used"] != used
        or latest["update"] != used
        or latest["stage"] != "formal"
        or state["stage"] != "formal"
        or file_sha256(latest["checkpoint"]) != latest["sha256"]
        or limit != run["limits"]["formal_updates"]
        or limit != allocation["new_allocation"]
        or limit + allocation["charged_before_new_run"] != allocation["grant_updates"]
        or job.limits.formal_updates != limit - used
        or job.limits.chain_wall_s is not None
        or allocation["wall_clock_limit_s"] is not None
    ):
        raise ValueError("New Stair must carry exactly the settled remaining online allowance")
    old_assets = RuntimePaths.from_assets(job.assets).view(run["config"]["assets"])
    for k in (*BINDINGS, "motion_execution_optimization", "stair_impact_solver"):
        if job.assets.get(k) != old_assets.get(k):
            raise ValueError("New Stair plant/cohort source differs: " + k)
    seed = values["seed_evidence"]
    proof = seed["proof"]
    if file_sha256(proof["path"]) != proof["sha256"]:
        raise ValueError("New Stair closed-loop qualification receipt differs")
    result = read_json(proof["path"])
    init = job.initialization
    if (
        seed["student"]["sha256"] != init.sha256
        or Path(seed["student"]["path"]).resolve() != init.checkpoint.resolve()
        or result["student"]["sha256"] != init.sha256
        or result["student_spec"] != job.assets["new_stair_policy"]
        or result["PPO"] != 0
        or result["BC"] != 0
        or not any(
            g["behavior"] == "student"
            and g["role"] == "final"
            and g["stood"] > 0
            and not g["coach_recovery"]
            for g in result["groups"]
        )
    ):
        raise ValueError(
            "New Stair admission requires the autonomous fixed Actor that stood in closed loop"
        )
    return {
        **{f"new_stair_{k}": ref for k, ref in table.items()},
        "new_stair_closed_loop": proof,
        "new_stair_seed": {"path": str(init.checkpoint), "sha256": init.sha256},
        "new_stair_old_save": {"path": latest["checkpoint"], "sha256": latest["sha256"]},
    }


def _short_tread_grant_dependencies(job):
    """Validate a fresh independent short-tread stop grant seeded Actor-only from a settled save."""
    paths = RuntimePaths.from_assets(job.assets)
    grant_ref = job.assets[SHORT_TREAD_GRANT_KEY]
    if (
        not isinstance(grant_ref, dict)
        or set(grant_ref) != {"path", "sha256"}
        or file_sha256(grant_ref["path"]) != grant_ref["sha256"]
    ):
        raise ValueError("Short-tread stop Stair grant requires a SHA-bound JSON record")
    grant = paths.read(grant_ref["path"])
    source_keys = ("source_run", "source_state", "source_budget")
    if not isinstance(grant, dict) or not set(source_keys).issubset(grant):
        raise ValueError("Short-tread stop Stair grant is missing settled predecessor references")
    root = Path(grant["source_run"]["path"]).resolve().parent
    values = {}
    for label, name in (("run", "run.json"), ("state", "state.json"), ("budget", "budget.json")):
        ref = grant[f"source_{label}"]
        if (
            not isinstance(ref, dict)
            or set(ref) != {"path", "sha256"}
            or Path(ref["path"]).resolve() != root / name
            or file_sha256(ref["path"]) != ref["sha256"]
        ):
            raise ValueError("Short-tread stop grant source identity differs: " + label)
        values[label] = read_json(ref["path"])
    run, state, budget = values["run"], values["state"], values["budget"]
    used, limit = budget["used"]["formal"], budget["limits"]["formal"]
    latest = state.get("latest_model") or {}
    save_path = Path(paths.resolve(latest.get("checkpoint", ""))).resolve()
    target = grant.get("target_run")
    if (
        grant
        != {
            "version": SHORT_TREAD_GRANT_VERSION,
            "status": "APPROVED",
            "target_run": target,
            **{k: grant[k] for k in source_keys},
            "source_checkpoint_sha256": job.initialization.sha256,
            "source_updates_charged": used,
            "retired_remaining_updates": limit - used,
            "formal_updates": job.limits.formal_updates,
            "wall_clock_s": job.limits.chain_wall_s,
            "initialization_mode": "actor_only",
        }
        or not isinstance(target, str)
        or not Path(target).is_absolute()
        or Path(target).resolve().name != job.name
        or Path(target).resolve() == root
        or job.initialization.mode != "actor_only"
        or type(job.limits.formal_updates) is not int
        or job.limits.formal_updates <= 0
        or not run.get("logical_run_id")
        or run["config"]["action"]["version"] != ATOMIC_ACTION
        or state["run_id"] != run["run_id"]
        or state["stage"] != "formal"
        or state["status"] not in ("STOPPED_BOUNDED", "COMPLETED")
        or state["failure"] is not None
        or budget["authorized"] is not True
        or budget["used"]["smoke"] != 0
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or sum(a["updates"] for a in budget["attempts"].values()) != used
        or not 0 < used <= limit
        or state["updates_used"] != used
        or latest.get("update") != used
        or latest.get("stage") != "formal"
        or save_path != job.initialization.checkpoint.resolve()
        or save_path.parent != root / "checkpoints"
        or save_path.stat().st_size != latest.get("bytes")
        or file_sha256(save_path) != job.initialization.sha256
    ):
        raise ValueError(
            "Short-tread stop grant differs from the settled predecessor or Actor-only seed"
        )
    old_assets = paths.view(run["config"]["assets"])
    for name in (*BINDINGS, "motion_execution_optimization", "stair_impact_solver"):
        if old_assets.get(name) != job.assets.get(name):
            raise ValueError("Short-tread stop plant or frozen controller source differs: " + name)
    return {
        "short_tread_grant": grant_ref,
        **{f"short_tread_{k}": grant[k] for k in source_keys},
        "atomic_stair_seed": {
            "path": str(job.initialization.checkpoint.resolve()),
            "sha256": job.initialization.sha256,
        },
    }


def atomic_dependencies(job):
    """Adopt the settled predecessor's balance for a new 31D Actor-only attempt."""
    if job.action.version != ATOMIC_ACTION:
        return {}
    if SHORT_TREAD_GRANT_KEY in job.assets:
        return _short_tread_grant_dependencies(job)
    if job.initialization.mode == "full":
        # Keep the original actor admission and its physical dependencies. The
        # immediate predecessor's settled budget is separately bound below.
        from native_stand.artifacts.runtime_paths import execution_job
        from native_stand.experiments.config import job_from_record

        previous, _, _ = tread_continuation(job)
        return atomic_dependencies(execution_job(job_from_record(previous["config"])))
    table = job.assets[ATOMIC_BUDGET_KEY]
    names = ("run", "state", "budget")
    if set(table) != {*names, "allocation"}:
        raise ValueError("Atomic Stair transfer requires prior run, terminal state and budget")
    root = Path(table["run"]["path"]).resolve().parent
    for name in names:
        ref = table[name]
        if (
            set(ref) != {"path", "sha256"}
            or Path(ref["path"]).resolve() != root / f"{name}.json"
            or file_sha256(ref["path"]) != ref["sha256"]
        ):
            raise ValueError("Atomic Stair predecessor record differs: " + name)
    run, state, budget = (read_json(table[k]["path"]) for k in names)
    allocation = table["allocation"]
    if (
        set(allocation) != {"path", "sha256"}
        or file_sha256(allocation["path"]) != allocation["sha256"]
    ):
        raise ValueError("Atomic Stair allocation identity differs")
    target = read_json(allocation["path"])
    old = run["config"]
    timed_source = job.reward.version not in MOTION_RECEIVE_REWARDS and (
        old["action"]["version"],
        old["reward"]["version"],
    ) == (NEW_ACTION, NEW_REWARD)
    rolling_reseed = (
        old["action"]["version"] == ATOMIC_ACTION
        and old["reward"]["version"] == job.reward.version == ATOMIC_ROLLING_REWARD
    )
    reseed_receive = job.reward.version in (MOTION_RECEIVE_DENSE_REWARD, MOTION_RECEIVE_SYM_REWARD)
    settle_grant = job.reward.version == MOTION_RECEIVE_SETTLE_REWARD
    hold_grant = job.reward.version == MOTION_RECEIVE_HOLD_REWARD
    fresh_pure_support_grant = hold_grant or settle_grant
    settle_repair = settle_grant and target.get("version") == SETTLE_ZERO_UPDATE_REPAIR
    new_receive_grant = job.reward.version in (
        MOTION_RECEIVE_SYM_REWARD,
        MOTION_RECEIVE_SETTLE_REWARD,
        MOTION_RECEIVE_HOLD_REWARD,
    )
    early_receive = job.reward.version in MOTION_RECEIVE_EARLY_REWARDS
    quick_tuck_receive = job.reward.version == MOTION_RECEIVE_QUICK_TUCK_REWARD
    receive = old["action"]["version"] == ATOMIC_ACTION and (
        old["reward"]["version"],
        job.reward.version,
    ) in (
        (SHORT_TREAD_STOP_REWARD, MOTION_RECEIVE_REWARD),
        (MOTION_RECEIVE_REWARD, MOTION_RECEIVE_DENSE_REWARD),
        (MOTION_RECEIVE_DENSE_REWARD, MOTION_RECEIVE_SYM_REWARD),
        (MOTION_RECEIVE_SYM_REWARD, MOTION_RECEIVE_EARLY_REWARD),
        (MOTION_RECEIVE_EARLY_REWARD, MOTION_RECEIVE_QUICK_TUCK_REWARD),
        (MOTION_RECEIVE_QUICK_TUCK_REWARD, MOTION_RECEIVE_QUICK_TUCK_REWARD),
        (MOTION_RECEIVE_QUICK_TUCK_REWARD, MOTION_RECEIVE_SETTLE_REWARD),
        (MOTION_RECEIVE_QUICK_TUCK_REWARD, MOTION_RECEIVE_HOLD_REWARD),
    )
    used, limit = budget["used"]["formal"], budget["limits"]["formal"]
    latest = state.get("latest_model") or {}
    paths = RuntimePaths.from_assets(job.assets)
    path = Path(paths.resolve(latest.get("checkpoint", ""))).resolve()
    receipt = {
        "predecessor_run": str(root),
        "predecessor_charged_updates": used,
        "new_run": str(Path(target["new_run"]).resolve()),
    }
    if new_receive_grant:
        receipt.update(
            status="APPROVED",
            retired_remaining_updates=limit - used,
            formal_updates=job.limits.formal_updates,
            wall_clock_s=job.limits.chain_wall_s,
        )
    else:
        receipt["remaining_updates"] = limit - used
    if receive:
        receipt.update(
            version=(
                MOTION_RECEIVE_HOLD_GRANT
                if hold_grant
                else MOTION_RECEIVE_SETTLE_GRANT
                if settle_grant
                else MOTION_RECEIVE_SYM_TRANSFER
                if new_receive_grant
                else MOTION_RECEIVE_QUICK_TUCK_TRANSFER
                if quick_tuck_receive
                else MOTION_RECEIVE_EARLY_TRANSFER
                if early_receive
                else MOTION_RECEIVE_DENSE_TRANSFER
                if reseed_receive
                else MOTION_RECEIVE_TRANSFER
            ),
            source_checkpoint_sha256=latest.get("sha256"),
        )
        if reseed_receive:
            receipt["actor_seed_sha256"] = old["initialization"]["sha256"]
    if (
        not (timed_source or rolling_reseed or receive)
        or not run.get("logical_run_id")
        or state["run_id"] != run["run_id"]
        or state["stage"] != "formal"
        or (
            state["status"] != "STOPPED_BOUNDED"
            and not (new_receive_grant and state["status"] == "COMPLETED")
        )
        or state["failure"] is not None
        or budget["authorized"] is not True
        or budget["used"]["smoke"] != 0
        or budget["limits"]["smoke"] != 0
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or sum(a["updates"] for a in budget["attempts"].values()) != used
        or not 0 < used <= limit
        or (used == limit and not new_receive_grant)
        or (
            fresh_pure_support_grant
            and (
                job.limits.formal_updates != 200 or state["status"] != "COMPLETED" or used != limit
            )
        )
        or limit != run["limits"]["formal_updates"]
        or used != state["updates_used"]
        or used != latest.get("update")
        or latest.get("stage") != "formal"
        or path.parent != root / "checkpoints"
        or path.stat().st_size != latest.get("bytes")
        or file_sha256(path) != latest.get("sha256")
        or job.limits.formal_updates <= 0
        or (not new_receive_grant and job.limits.formal_updates != limit - used)
        or job.limits.chain_wall_s is not None
        or (not settle_repair and target != receipt)
        or (
            receive
            and (
                job.initialization.mode != "actor_only"
                or (
                    not reseed_receive
                    and (
                        job.initialization.checkpoint.resolve() != path
                        or job.initialization.sha256 != latest.get("sha256")
                    )
                )
                or Path(target["new_run"]).resolve() == root
                or not Path(target["new_run"]).is_absolute()
            )
        )
        or Path(target["new_run"]).name != job.name
    ):
        raise ValueError(
            "Atomic Stair needs a settled predecessor, its complete save and the exact remaining budget or explicit new grant"
        )
    if new_receive_grant or early_receive:
        # A new Actor-only run still needs the bound complete predecessor save.
        from native_stand.artifacts.checkpoint import load_source
        from native_stand.artifacts.handoff import validate_resume_identity

        predecessor = load_source(path)
        validate_resume_identity(predecessor, root)
        if (
            predecessor.sha256 != latest["sha256"]
            or predecessor.payload["counters"]["updates"] != used
            or predecessor.payload.get("source_identity") != run.get("source")
        ):
            raise ValueError("Motion receive requires its predecessor's full saved state")
    if early_receive:
        attempt = budget["attempts"].get(state.get("attempt_id"), {})
        expected = "COMPLETED" if fresh_pure_support_grant else "STOPPED_BOUNDED"
        if (attempt.get("status"), attempt.get("exit_code")) != (expected, 0):
            raise ValueError("Early handoff requires a normally exited predecessor attempt")
    if receive:
        current = job.as_run_record()
        old_assets = paths.view(old["assets"])
        if any(
            json_digest(old[key]) != json_digest(current[key])
            for key in ("model", "observation", "action", "control")
        ) or any(
            json_digest(old_assets.get(key)) != json_digest(job.assets.get(key))
            for key in (SERIAL_EXECUTION_KEY, PROPERTY_RESET_KEY, "stair_atomic_policy")
        ):
            raise ValueError("Motion receive Stair must keep the predecessor's execution contract")
        if reseed_receive:
            prior_actor = paths.view(old["initialization"])
            init = job.initialization
            if (
                prior_actor["mode"] != "actor_only"
                or Path(prior_actor["checkpoint"]).resolve() != init.checkpoint.resolve()
                or prior_actor["sha256"] != init.sha256
                or file_sha256(init.checkpoint) != init.sha256
            ):
                raise ValueError("Stair must reuse the settled predecessor's original Actor seed")
    if rolling_reseed:
        current = job.as_run_record()
        prior_init = old["initialization"]
        prior_ppo = old["ppo"]
        if (
            prior_init["mode"] != "actor_only"
            or job.initialization.mode != "actor_only"
            or prior_init["sha256"] != job.initialization.sha256
            or any(
                json_digest(old[key]) != json_digest(current[key])
                for key in (
                    "model",
                    "observation",
                    "action",
                    "control",
                    "reward",
                    "curriculum",
                    "runtime",
                )
            )
            or job.ppo.learning_rate > prior_ppo["learning_rate"]
            or json_digest(current["ppo"])
            != json_digest({**prior_ppo, "learning_rate": job.ppo.learning_rate})
            or json_digest(paths.view(old["assets"]["stair_atomic_policy"]))
            != json_digest(job.assets["stair_atomic_policy"])
        ):
            raise ValueError(
                "Stair rolling reseed must keep the original Actor and execution contract"
            )
    for name in (*BINDINGS, "motion_execution_optimization", "stair_impact_solver"):
        if paths.view(old["assets"].get(name)) != job.assets.get(name):
            raise ValueError("Atomic Stair physical or frozen controller source differs: " + name)
    return {
        **{f"atomic_stair_old_{k}": v for k, v in table.items()},
        **(_settle_repair(job, table, target, receipt) if settle_repair else {}),
        "atomic_stair_old_save": {"path": str(path), "sha256": latest["sha256"]},
        "atomic_stair_seed": {
            "path": str(job.initialization.checkpoint),
            "sha256": job.initialization.sha256,
        },
    }


def _validate_new_grant(job, paths, grant_ref, refs, target, used, remaining):
    if (
        not isinstance(grant_ref, dict)
        or set(grant_ref) != {"path", "sha256"}
        or file_sha256(grant_ref["path"]) != grant_ref["sha256"]
    ):
        raise ValueError("Stair new authorization requires its own SHA-bound record")
    grant = paths.read(grant_ref["path"])
    if (
        type(grant.get("formal_updates")) is not int
        or job.limits.formal_updates <= 0
        or grant
        != {
            "version": NEW_GRANT,
            "status": "APPROVED",
            "target_run": str(Path(target).resolve()),
            **refs,
            "source_checkpoint_sha256": job.initialization.sha256,
            "source_updates_charged": used,
            "retired_remaining_updates": remaining,
            "formal_updates": job.limits.formal_updates,
            "wall_clock_s": job.limits.chain_wall_s,
        }
    ):
        raise ValueError("Stair new authorization differs from the settled source or allocation")


def tread_continuation(job):
    """Bind the latest full save and an exact remaining or newly authorized allowance."""
    from native_stand.tasks.stair.firmware_relay import ASSET

    if ASSET in job.assets and not job.assets.get("preparation_only"):
        from .stair_relay_admission import continuation

        return continuation(job)
    if (
        job.reward.version not in (TREAD_REWARD, RECENTER_REWARD, *ROLLING_REWARDS)
        or job.initialization.mode != "full"
    ):
        return None
    paths = RuntimePaths.from_assets(job.assets)
    refs = paths.view(job.assets[CONTINUATION_KEY])
    mode = refs.pop("mode", None)
    if mode not in (
        None,
        AFTER_FAULT,
        REPAIRED_SOURCE,
        RECENTER_TRANSITION,
        *ROLLING_FULL_CONTINUATIONS,
    ):
        raise ValueError("Unknown Stair continuation mode")
    serial = mode in ROLLING_FULL_CONTINUATIONS
    reward_transition = ROLLING_REWARD_TRANSITIONS.get(mode)
    renewed = mode == GRANT_CONTINUATION
    repair_rolling = mode == FAULT_CONTINUATION
    same_course = mode in (AFTER_FAULT, REPAIRED_SOURCE) or serial
    recenter = mode == RECENTER_TRANSITION
    target = refs.pop("target_run", None) if serial else None
    new_grant = refs.pop("new_authorization", None) if renewed else None
    if set(refs) != {"source_run", "source_state", "source_budget"}:
        raise ValueError("Stair continuation needs run, terminal state and budget references")
    root = Path(refs["source_run"]["path"]).resolve().parent
    if serial and (
        not isinstance(target, str)
        or not Path(target).is_absolute()
        or Path(target).resolve().name != job.name
        or Path(target).resolve() == root
    ):
        raise ValueError("Stair full continuation requires a distinct, bound target run")
    values = []
    for label, name in (("run", "run.json"), ("state", "state.json"), ("budget", "budget.json")):
        ref = refs[f"source_{label}"]
        path = Path(ref["path"]).resolve()
        if path != root / name or file_sha256(path) != ref["sha256"]:
            raise ValueError("Stair continuation source identity differs: " + label)
        values.append(read_json(path))
    run, state, budget = values
    used = budget["used"]["formal"]
    limit = budget["limits"]["formal"]
    latest = state["latest_model"] or {}
    model_update = latest.get("update")
    init = job.initialization
    stopped = state["status"] == "STOPPED_BOUNDED" and state["failure"] is None
    completed = renewed and state["status"] == "COMPLETED" and state["failure"] is None
    failed = (
        state["status"] == "FAILED"
        and bool(state["failure"])
        and budget["attempts"].get(state.get("attempt_id"), {}).get("status") == "FAILED"
    )
    if (
        state["run_id"] != run["run_id"]
        or not run.get("logical_run_id")
        or not (
            ((stopped or completed) and mode not in (AFTER_FAULT, FAULT_CONTINUATION))
            or (failed and (repair_rolling or (not serial and (same_course or recenter))))
        )
        or state["stage"] != "formal"
        or budget["authorized"] is not True
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or budget["used"]["smoke"] != 0
        or budget["limits"]["smoke"] != 0
        or limit != run["limits"]["formal_updates"]
        or not 0 < used <= limit
        or (used == limit and not renewed)
        or state["updates_used"] != used
        or latest.get("stage") != "formal"
        or type(model_update) is not int
        or not 0 < model_update <= used
        or ((stopped or completed) and model_update != used)
        or latest.get("sha256") != init.sha256
        or Path(paths.resolve(latest.get("checkpoint", ""))).resolve() != init.checkpoint.resolve()
        or init.checkpoint.resolve().parent != root / "checkpoints"
        or latest.get("bytes") != init.checkpoint.stat().st_size
        or (not renewed and job.limits.formal_updates != limit - used)
    ):
        raise ValueError(
            "Stair continuation requires the latest full save and exact unspent budget or new grant"
        )
    old, current = run["config"], job.as_run_record()
    old_execution = old["assets"].get(SERIAL_EXECUTION_KEY)
    execution = job.assets.get(SERIAL_EXECUTION_KEY)
    pipelined_upgrade = (
        mode == SERIAL_CONTINUATION
        and old_execution == SERIAL_EXECUTION
        and execution == PIPELINED_EXECUTION
    )
    unchanged = (*LEARNER_SECTIONS, "task", "algorithm", "backend", "runtime", "evaluation")
    if same_course and reward_transition is None:
        unchanged += ("curriculum", "reward")
    if reward_transition is not None:
        before, after = reward_transition
        source_course, target_course = REWARD_CONTRACTS[before][0], REWARD_CONTRACTS[after][0]
        if (
            old["reward"]["version"] != before
            or current["reward"] != {**old["reward"], "version": after}
            or old["curriculum"]["version"] != source_course
            or current["curriculum"] != {**old["curriculum"], "version": target_course}
            or old_execution not in ROLLING_EXECUTIONS
        ):
            change = (
                "rolling v3 to v4 reward"
                if mode == POST_CLEAR_CONTINUATION
                else "rolling v4 to v5 reward and statistics"
            )
            raise ValueError(f"Stair continuation allows only the {change} change")
    if recenter:
        if old["reward"]["version"] != TREAD_REWARD or job.reward.version != RECENTER_REWARD:
            raise ValueError("Stair recenter requires the previous dual tread recipe")
        if old["model"]["action_version"] != ACTION or old["action"]["version"] != ACTION:
            raise ValueError("Stair recenter requires the unmodified source 050 action contract")
        current = {
            **current,
            "model": {**current["model"], "action_version": ACTION},
            "action": {**current["action"], "version": ACTION},
        }
    mutable_assets = {"source_release", CONTINUATION_KEY}
    if serial:
        old_storage = {"background_checkpoints": False, **old["storage"]}
        if pipelined_upgrade:
            old_storage["background_checkpoints"] = True
        if (
            job.action.version != ATOMIC_ACTION
            or job.reward.version not in ROLLING_REWARDS
            or execution not in ROLLING_EXECUTIONS
            or sum(a["updates"] for a in budget["attempts"].values()) != used
            or budget.get("sample_limit") is not None
            or job.limits.sample_limit is not None
            or job.limits.chain_wall_s is not None
            or job.limits.evaluation_wall_s is not None
            or current["notifications"] != old["notifications"]
            or old_storage != {"background_checkpoints": False, **current["storage"]}
        ):
            raise ValueError(
                "Stair full continuation requires unchanged storage, notice and settled budget"
            )
        if (old_execution is None and execution == SERIAL_EXECUTION) or pipelined_upgrade:
            mutable_assets.add(SERIAL_EXECUTION_KEY)
        if (
            mode == SERIAL_CONTINUATION
            and PROPERTY_RESET_KEY not in old["assets"]
            and job.assets.get(PROPERTY_RESET_KEY) == PROPERTY_RESET
        ):
            mutable_assets.add(PROPERTY_RESET_KEY)
    if recenter:
        if (
            "stair_impact_solver" in old["assets"]
            or job.assets.get("stair_impact_solver") != STAIR_IMPACT_SOLVER
        ):
            raise ValueError("Stair recenter requires the declared impact solver transition")
        mutable_assets.add("stair_impact_solver")
    if (
        (
            not same_course
            and not recenter
            and (old["reward"]["version"], old["curriculum"]["version"]) != (REWARD, COURSE)
        )
        or any(paths.view(old[k]) != current[k] for k in unchanged)
        or {k: paths.view(v) for k, v in old["assets"].items() if k not in mutable_assets}
        != {k: v for k, v in current["assets"].items() if k not in mutable_assets}
    ):
        raise ValueError(
            "Stair continuation differs from the declared reward/course transition or changes the learner or plant"
        )
    if renewed:
        _validate_new_grant(job, paths, new_grant, refs, target, used, limit - used)
        refs["new_authorization"] = new_grant
    return run, state, refs


def validate_tread_source(continuation, payload, dependencies):
    run, state, refs = continuation
    config = run["config"]
    optimizer = payload["optimizer"]
    groups = optimizer["param_groups"]
    saved = state["latest_model"]["update"]
    samples_per_update = config["runtime"]["envs"] * config["runtime"]["steps_per_env"]
    atomic = config["action"]["version"] == ATOMIC_ACTION
    if (
        payload.get("run_identity") != str(Path(refs["source_run"]["path"]).resolve().parent)
        or payload.get("logical_run_id") != run["logical_run_id"]
        or payload.get("config_contract_sha256")
        != json_digest({k: config[k] for k in (*LEARNER_SECTIONS, "reward", "curriculum")})
        or (
            payload.get("interface_version"),
            payload.get("action_version"),
            payload.get("critic_privileged_version"),
        )
        != (
            config["model"]["interface"] if atomic else INTERFACE,
            config["action"]["version"],
            CRITIC,
        )
        or payload["counters"].get("updates") != saved
        or payload["counters"].get("samples") != saved * samples_per_update
        or state["samples_used"] != state["updates_used"] * samples_per_update
        or payload.get("update") != saved
        or payload.get("stage") != "formal"
        or payload.get("warmup_updates_done")
        != (config["ppo"]["critic_warmup_updates"] if atomic else 0)
        or payload.get("source_identity") != run["source"]
        or payload.get("runtime_state", {}).get("course", {}).get("version")
        != config["curriculum"]["version"]
        or not payload.get("training_rng")
        or payload.get("std") is None
        or len(groups) != 2
        or any(not any(i in optimizer["state"] for i in group["params"]) for group in groups)
        or {k: v["sha256"] for k, v in payload.get("required_dependencies", {}).items()}
        != {k: v["sha256"] for k, v in dependencies.items()}
    ):
        raise ValueError("Stair continuation source is not the bound complete learner")
    if atomic:
        import torch

        from native_stand.learning.inference import InferenceSpec
        from native_stand.tasks.stair.course import Course

        spec = InferenceSpec.from_record(config["assets"]["stair_atomic_policy"])
        runtime = payload["runtime_state"]
        resets = runtime.get("reset_counters")
        if (
            payload.get("inference_spec") != spec.record()
            or payload.get("output_contract") != spec.output_contract
            or runtime.get("version") != spec.input_contract["version"]
            or runtime.get("physical_resume") is not False
            or not torch.is_tensor(resets)
            or resets.shape != (config["runtime"]["envs"],)
            or resets.dtype != torch.long
            or bool((resets < 0).any())
        ):
            raise ValueError("Stair full continuation has different inference or reset state")
        Course(config["curriculum"]["version"]).restore(runtime["course"])


def _inputs(job):
    from .stair_phase2_admission import support_grant_references

    assets = job.assets
    paths = RuntimePaths.from_assets(assets)
    if file_sha256(assets["runtime_template"]["path"]) != assets["runtime_template"]["sha256"]:
        raise ValueError("Stair frozen V4 template differs")
    template = paths.read(assets["runtime_template"]["path"])
    response = template["motion_identified_response"]
    references = {
        **{
            key: assets[key]
            for key in (
                "motion_controller",
                "motion_controller_run",
                "runtime_template",
                "legacy_manifest",
                "pose_library",
            )
        },
        **{f"stair_{key}": assets["stair_scene"][key] for key in ("usd", "mjcf", "metadata")},
        "framework_manifest": assets["framework_dependency"]["manifest"],
        **{
            key: {"path": template[key + "_path"], "sha256": template[key + "_sha256"]}
            for key in ("asset", "colleague_config", "asset_module")
        },
        "V4": {"path": response["contract"], "sha256": response["contract_sha256"]},
        **new_stair_dependencies(job),
        **atomic_dependencies(job),
        **phase2_balance_dependencies(job),
        **support_grant_references(job),
    }
    from native_stand.tasks.stair.firmware_relay import RUNTIME

    if RUNTIME in assets:
        references["stair_cuda_firmware"] = assets[RUNTIME]["device_library"]
        references["stair_cuda_parity"] = assets[RUNTIME]["device_parity"]
    for key, ref in references.items():
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Stair frozen dependency differs: " + key)
    if (
        Path(references["pose_library"]["path"]).resolve()
        != Path(template["recovery"]["pose_library"]).resolve()
    ):
        raise ValueError("Stair plant does not consume the bound pose library")
    manifest = paths.read(assets["legacy_manifest"]["path"])
    roots = tuple(Path(assets[key]).resolve() for key in ("frozen_source_root", "frozen_bundle"))
    if not manifest or not all(
        any(Path(paths.resolve(path)).resolve().is_relative_to(root) for root in roots)
        and file_sha256(paths.resolve(path)) == digest
        for path, digest in manifest.items()
    ):
        raise ValueError("Stair V4 frozen environment manifest differs")
    return template, references


def preflight(job):
    from native_stand.tasks.stair import phase2

    validate_job(job)
    if job.assets.get("preparation_only"):
        raise ValueError("Stair preparation has no execution allocation")
    _, references = _inputs(job)
    continuation = tread_continuation(job)
    if continuation is not None:
        from native_stand.simulation.engine import initialization_payload

        validate_training_source(job, continuation, initialization_payload(job).payload, references)
    if phase2.from_settled_placement(job):
        from native_stand.simulation.engine import initialization_payload

        from .stair_phase2_admission import validate_full_source

        validate_full_source(job, initialization_payload(job), references)
    if job.action.version == NEW_ACTION:
        from native_stand.artifacts.checkpoint import load_actor_source
        from native_stand.learning.ppo.stair_continuous import build_actor

        build_actor(job, load_actor_source(references["new_stair_seed"]["path"]))
    if job.action.version == ATOMIC_ACTION:
        from native_stand.artifacts.checkpoint import load_actor_source
        from native_stand.learning.ppo.stair_atomic import build_actor

        if continuation is None:
            build_actor(job, load_actor_source(references["atomic_stair_seed"]["path"]))
        else:
            build_actor(job, initialization_payload(job))
    from .motion_backend import v4_resource_preflight

    card = job.runtime.device.rsplit(":", 1)[1]
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (
        None,
        card,
        job.assets["physical_gpu_uuid"] if card == "0" else card,
    ):
        raise ValueError("Stair CUDA mapping differs from the declared physical device")
    return v4_resource_preflight(job)


def validate_submission_target(job, runs_root, run_id):
    from native_stand.tasks.stair import phase2
    from native_stand.tasks.stair.firmware_relay import RUNTIME

    for key in (phase2.BALANCE, phase2.SUPPORT_GRANT):
        allocation = job.assets.get(key)
        if allocation is not None and (
            not run_id
            or (Path(runs_root) / run_id).resolve() != Path(allocation["target_run"]).resolve()
        ):
            raise ValueError("Stair 2A allocation is bound to this exact --run-id and --runs-root")
    if RUNTIME in job.assets and (
        not run_id
        or (Path(runs_root) / run_id).resolve()
        != Path(job.assets[CONTINUATION_KEY]["target_run"]).resolve()
    ):
        raise ValueError("Shared-world grant is bound to this exact --run-id and --runs-root")
    if SHORT_TREAD_GRANT_KEY in job.assets:
        grant = RuntimePaths.from_assets(job.assets).read(job.assets[SHORT_TREAD_GRANT_KEY]["path"])
        if (
            not run_id
            or (Path(runs_root) / run_id).resolve() != Path(grant["target_run"]).resolve()
        ):
            raise ValueError(
                "Short-tread stop grant is bound to this exact --run-id and --runs-root"
            )
    if job.reward.version in MOTION_RECEIVE_REWARDS and job.limits.formal_updates:
        allocation = RuntimePaths.from_assets(job.assets).read(
            job.assets[ATOMIC_BUDGET_KEY]["allocation"]["path"]
        )
        if not run_id or (Path(runs_root) / run_id).resolve() != Path(allocation["new_run"]):
            raise ValueError(
                "Motion receive balance is bound to this exact --run-id and --runs-root"
            )


def validate_training_source(job, continuation, source, references):
    from native_stand.artifacts.runtime_paths import execution_job
    from native_stand.experiments.config import job_from_record
    from native_stand.tasks.stair.firmware_relay import PAIRED_REPAIRS, RUNTIME

    paired = RUNTIME in job.assets
    if paired:
        old_job = execution_job(job_from_record(continuation[0]["config"]))
        _, references = _inputs(old_job)
    validate_tread_source(continuation, source, references)
    if paired and job.assets[CONTINUATION_KEY]["mode"] in PAIRED_REPAIRS:
        from native_stand.artifacts.checkpoint import load_source

        from .stair_relay_admission import validate_paired_learner

        prior = load_source(references["motion_controller"]["path"])
        if prior.sha256 != references["motion_controller"]["sha256"]:
            raise ValueError("Frozen approach source SHA differs")
        validate_paired_learner(source, prior.payload, job)


def plant_spec(template, job, motion_source, *, relay_level=0, probe_flat_rows=None):
    """Only the plant survives; no Motion optimizer, counters, course or rewards are installed."""
    from native_stand.tasks.motion.legacy_spec_adapter import physical_environment_spec
    from native_stand.tasks.motion.progressive_course import stage_from_rows
    from native_stand.tasks.stair.course import COURSES
    from native_stand.tasks.stair.firmware_relay import RUNTIME, STAGES, paired_cohort_counts
    from native_stand.tasks.stair.spec import (
        APPROACH_SECONDS,
        APPROACH_SPEED,
        STAIR_SECONDS,
    )

    spec = physical_environment_spec(template, job)
    size = job.runtime.envs
    relay = RUNTIME in job.assets
    stage_lesson = STAGES[relay_level] if relay else None
    targets = [([APPROACH_SPEED, 0.0], size, 0, 0.0, "stair020")]
    if relay:
        settings = job.assets[RUNTIME]["paired"]
        n_stair, flat, rehearsal = (
            paired_cohort_counts(size, settings)
            if probe_flat_rows is None
            else (size - probe_flat_rows, probe_flat_rows, 0)
        )
        amp = stage_lesson.max_dr_strength
        targets = [
            ([APPROACH_SPEED, 0.0], n_stair, 0, amp, "stair020"),
            ([APPROACH_SPEED, 0.0], flat, 0, amp, "flat_match"),
        ]
        xy = settings["motion_rehearsal_xy"]
        targets += [
            (cmd, count, -1, 0.0, "flat_rehearsal")
            for i, cmd in enumerate(xy)
            if (count := rehearsal // len(xy) + int(i < rehearsal % len(xy)))
        ]
    rows = [
        dict(
            target=target,
            count=count,
            profile=profile,
            amplitude=amplitude,
            purpose="motion",  # V4 disables standing push injection on these rows.
            dq_amplitude=0.0,
            mode=-1,
            sign=0,
            axis=axis,
            endpoint=0,
        )
        for target, count, profile, amplitude, axis in targets
    ]
    stage = stage_from_rows(relay_level, size, rows, job.curriculum.version)
    stage.update(
        terrain_families=["stair020" if axis == "stair020" else "flat" for *_, axis in targets],
        stair_rise_m=0.20,
        stair_support_phase={
            "name": "contact_handoff_stand",
            "spawn_edge_distance_m": list(COURSES[job.curriculum.version][0][relay_level][1]),
        },
    )
    if relay:
        stage["stair_relay_geometry"] = {
            "level": relay_level,
            "risers": stage_lesson.risers,
            "first_tread_m": stage_lesson.first_tread_m,
        }
        if job.assets[RUNTIME]["paired"].get("rehearsal_ground") == "native_plane":
            stage["stair_relay_geometry"]["rehearsal_ground"] = "native_plane"
    state = {"DR_episode_counters": [0] * job.runtime.envs}
    spec["student_training"]["height_dr_state"] = state
    spec["motion_height_dr"]["state"] = state
    timeout = NEW_STAIR_SECONDS if job.reward.version in CONTINUOUS_REWARDS else STAIR_SECONDS
    spec["curriculum"].update(episode_length_s=APPROACH_SECONDS + timeout + 2, stages=[stage])
    spec["curriculum"].pop("episode_curriculum", None)
    spec["action_output"] = motion_source["output_contract"]
    spec.update(
        experiment=job.name,
        seed=job.runtime.seed,
        ppo={"envs": job.runtime.envs, "steps_per_env": job.runtime.steps_per_env},
    )
    return spec


def make_env(job, *, resume_from=None):
    if resume_from is not None:
        raise ValueError("Stair full learner state must enter through the stage adapter")
    return make_measured_env(job, None)


def make_measured_env(
    job,
    measurement,
    *,
    skill_factory=None,
    probe_envs=None,
    relay_level=0,
    probe_flat_rows=None,
    probe_seed=None,
):
    import signal

    from native_stand.artifacts.checkpoint import load_actor_source
    from native_stand.tasks.stair import phase2
    from native_stand.tasks.stair.firmware_relay import RUNTIME

    from .legacy_support import activate_view

    validate_job(job)
    if job.assets.get("preparation_only"):
        raise ValueError("Prepared Stair config cannot open PhysX")
    teacher = job.action.version == phase2.ACTION
    if probe_flat_rows is not None and (
        RUNTIME not in job.assets
        or skill_factory is None
        or type(probe_envs) is not int
        or type(probe_flat_rows) is not int
        or not 0 < probe_flat_rows < probe_envs
    ):
        raise ValueError("A matched Stair calibration needs a bounded paired diagnostic")
    if probe_seed is not None and (probe_flat_rows is None or type(probe_seed) is not int):
        raise ValueError("A Stair calibration seed is only valid in a matched probe")
    template, references = _inputs(job)
    if skill_factory is not None or probe_envs is not None:
        from dataclasses import replace

        from native_stand.tasks.stair.firmware_relay import (
            PAIRED_FLAT_DETECTION,
            PAIRED_FLAT_GUARD,
            PAIRED_REHEARSAL_PLANE,
        )

        # The flat fault probe also needs one representative spin rehearsal row.
        paired_version = job.assets.get(RUNTIME, {}).get("paired", {}).get("version")
        probe_limit = (
            96
            if probe_flat_rows is not None
            else 32
            if paired_version in (PAIRED_FLAT_GUARD, PAIRED_REHEARSAL_PLANE, PAIRED_FLAT_DETECTION)
            else 128
            if job.reward.version in MOTION_RECEIVE_REWARDS or teacher
            else 4
        )
        if (
            (skill_factory is None and RUNTIME not in job.assets and not teacher)
            or type(probe_envs) is not int
            or not (2 if RUNTIME in job.assets else 1) <= probe_envs <= probe_limit
        ):
            raise ValueError("Stair diagnostic control injection needs a bounded physical probe")
        # Resolve and validate the original continued learner before using a
        # small plant for a zero-PPO check. No checkpoint is rebased to this layout.
        job = replace(
            job,
            runtime=replace(
                job.runtime,
                envs=probe_envs,
                seed=job.runtime.seed if probe_seed is None else probe_seed,
            ),
        )
    motion = references["motion_controller"]
    loaded = load_actor_source(motion["path"])
    if loaded.sha256 != motion["sha256"]:
        raise ValueError("Stair Motion controller SHA differs")
    motion_run = read_json(references["motion_controller_run"]["path"])
    actor, decoder = load_motion_controller(loaded.payload, motion_run, template, job)
    if job.action.version == ATOMIC_ACTION:
        import torch

        from native_stand.learning.ppo.stair_atomic import inference_spec

        center = decoder.center.centers(torch.tensor([job.control.height_command_m]))[0].tolist()
        if center != inference_spec(job).output_contract["center_rad"]:
            raise ValueError(
                "Atomic Stair decoder center must match the frozen 0.25 m support center"
            )
    paired = RUNTIME in job.assets
    if paired:
        from .stair_relay_skill import FirmwareStairSkill

        if skill_factory is not None and probe_flat_rows is None:
            raise ValueError("Paired training uses the formal firmware skill, not a probe override")
        from functools import partial

        if skill_factory is None:
            skill_factory = partial(
                FirmwareStairSkill,
                binding=references["stair_cuda_firmware"],
                paired_settings=job.assets[RUNTIME]["paired"],
            )
    if teacher:
        from .stair_phase2 import StairPhase2Skill

        if skill_factory is None:
            skill_factory = StairPhase2Skill
        elif probe_envs is None or not issubclass(skill_factory, StairPhase2Skill):
            raise ValueError("Stair 2A diagnostic factory must extend the versioned skill")
    activate_view(job.assets["frozen_source_root"], job.assets["frozen_bundle"])
    import sys

    sys.path.insert(0, template["asset_module_root"])
    from isaaclab.app import AppLauncher

    from .motion_backend import framework_binding

    framework = framework_binding(job, AppLauncher)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        app = AppLauncher(
            dict(
                headless=True,
                device=job.runtime.device,
                multi_gpu=False,
                fast_shutdown=probe_flat_rows is not None
                or (
                    (teacher or job.reward.version in MOTION_RECEIVE_TRAINING_REWARDS)
                    and probe_envs is not None
                ),
            )
        ).app
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)

    def open_world(level):
        from native_stand.command_v6.runtime.configure import verify_asset_import
        from native_stand.tasks.stair.spec import EDGE_CATCH_REWARD

        from .environment import environment
        from .stair_skill import StairSkill
        from .stair_training import TrainingEnvironment

        spec = plant_spec(
            template, job, loaded.payload, relay_level=level, probe_flat_rows=probe_flat_rows
        )
        skill = (StairSkill if skill_factory is None else skill_factory)(
            actor,
            decoder,
            decoder,
            reward_version=EDGE_CATCH_REWARD if paired else job.reward.version,
            action_version=job.action.version,
            solver=job.assets.get("stair_impact_solver"),
            compact_execution=job.assets.get(SERIAL_EXECUTION_KEY) in ROLLING_EXECUTIONS,
            fused_geometry=paired or job.assets.get(SERIAL_EXECUTION_KEY) == PIPELINED_EXECUTION,
        )
        core = environment(
            spec,
            "MotionZeroStudent",
            envs=job.runtime.envs,
            job=job,
            source=None,
            prefix=None,
            corrections=None,
            measurement=measurement,
            skill=skill,
        )
        try:
            verify_asset_import(spec)
            env = TrainingEnvironment(
                core, app, skill, framework, references, loaded.payload, job=job
            )
            if paired:
                env.open_world = open_world
                env.motion_source = loaded.payload
                env.motion_source_run = motion_run
            return env
        except BaseException:
            core.close()
            raise

    try:
        return open_world(relay_level)
    except BaseException as primary:
        try:
            app.close()
        except BaseException as close_error:
            primary.add_note("Stair app close failed: " + repr(close_error))
        raise


def load_motion_controller(source, source_run, template, job):
    from native_stand.learning.ppo.networks import StudentNetwork, initial_std
    from native_stand.tasks.motion.action_contract import ActionDecoder
    from native_stand.tasks.motion.encoding import GEOMETRIC_CHANNELS, INPUT_VERSION
    from native_stand.tasks.motion.spec import WIDE_OUTPUT_VERSION

    contract = source["output_contract"]
    layout = source["network_architecture"]
    if (
        source["interface_version"] != INPUT_VERSION
        or source["action_version"] != WIDE_OUTPUT_VERSION
        or contract["action_version"] != WIDE_OUTPUT_VERSION
        or contract["input_version"] != INPUT_VERSION
        or layout["actor_input"] != 31
        or layout["hidden_activation"] != "ELU(alpha=1)"
        or layout["mean_output"] != "Tanh"
        or list(contract["output_order_geometric"]) != list(GEOMETRIC_CHANNELS)
        or contract["input_leg_q_and_previous_scale_rad"] != 1.5
        or contract["input_wheel_previous_scale_rad_s"] != 100.0
        or source_run["config"]["task"] != "motion"
        or not source.get("logical_run_id")
        or source["logical_run_id"] != source_run.get("logical_run_id")
        # Older Motion saves carry asset_sha256=None. The source run still
        # identifies the same exact SHA-bound V4 plant template.
        or source_run["config"]["assets"]["runtime_template_sha256"]
        != job.assets["runtime_template"]["sha256"]
        or source.get("asset_sha256") not in (None, template["asset_sha256"])
        or source["execution_timing"] != job.assets["delayed_execution"]
        or template["interface_version"] != INPUT_VERSION
    ):
        raise ValueError(
            "Stair needs a V4 31D/050/80 Motion controller with the same plant identity"
        )
    decoder = ActionDecoder.from_contract(contract)
    actor = StudentNetwork(
        actor=True,
        input_dim=31,
        hidden_dims=layout["actor_hidden_dims"],
        output_dim=6,
        init_std=initial_std(job),
    )
    actor.load_state_dict(source["actor"], strict=True)
    return actor.eval().requires_grad_(False), decoder


def make_stage_adapter(backend):
    from .stair_training import StairAdapter

    return StairAdapter(backend)
