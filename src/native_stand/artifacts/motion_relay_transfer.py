"""The budget donor and the full learning-state donor are distinct."""

from pathlib import Path

from .io import file_sha256, read_json

ALLOCATION_NAME = "independent_motion_allocation_v1.json"
REPLACEMENT_NAME = "independent_motion_zero_update_replacement_v1.json"
RESOURCE_FAILURE_PREFIX = (
    "RuntimeError('Motion receive conflicts with reserved simulation on RTX 4080: "
)


def allocation_path(parent_run):
    root = Path(parent_run).resolve()
    return root.parent / "history" / root.name / ALLOCATION_NAME


def replacement_path(parent_run):
    return allocation_path(parent_run).with_name(REPLACEMENT_NAME)


def check_motion_replacement(paths, donor, allocation, plan):
    """Preserve both immutable records; only a never-charged allocation may be replaced."""
    previous_path = allocation_path(donor)
    successor = replacement_path(donor)
    if allocation == previous_path:
        if successor.exists():
            raise ValueError("This zero-update Motion allocation was retired")
        return
    previous_ref = plan.get("replaces_allocation", {})
    retired = plan.get("retired_unstarted_runs", [])
    if (
        allocation != successor
        or paths.resolve(previous_ref.get("path", "")) != str(previous_path)
        or len(retired) != 1
    ):
        raise ValueError("Motion replacement is not bound to the settled previous allocation")
    previous_plan = checked_record(paths, previous_ref)
    entries = previous_plan["allocations"]
    entry = entries[0]
    root = Path(entry["run_path"]).resolve()
    refs = retired[0]
    state = checked_record(paths, refs["state"])
    budget = checked_record(paths, refs["budget"])
    if (
        len(entries) != 1
        or previous_plan.get("paired_run") != str(donor)
        or previous_plan.get("policy") != "motion"
        or previous_plan.get("stair_credit_transferred") is not False
        or previous_plan["settlement_sha256"] != plan["settlement_sha256"]
        or previous_plan["already_consumed_updates"] != plan["already_consumed_updates"]
        or previous_plan["remaining_before_allocation"] != plan["remaining_before_allocation"]
        or any(
            Path(paths.resolve(refs[name]["path"])).resolve() != root / f"{name}.json"
            for name in ("state", "budget")
        )
        or state["run_id"] != root.name
        or state["status"] != "FAILED"
        or state["updates_used"]
        or state["samples_used"]
        or state.get("latest_model")
        or not (state["failure"] or "").startswith(RESOURCE_FAILURE_PREFIX)
        or budget["limits"] != {"smoke": entry["smoke_updates"], "formal": entry["formal_updates"]}
        or budget["used"] != {"smoke": 0, "formal": 0}
        or not budget["attempts"]
        or any(
            a["stage"] != "formal"
            or a["status"] != "FAILED"
            or a["updates"] != 0
            or not (a.get("reason") or "").startswith(RESOURCE_FAILURE_PREFIX)
            for a in budget["attempts"].values()
        )
        or any(
            plan["allocations"][0][key] != entry[key]
            for key in (
                "branch",
                "smoke_updates",
                "formal_updates",
                "source_sha256",
                "output_contract_sha256",
            )
        )
        or not isinstance(plan["allocations"][0].get("execution_sha256"), str)
        or len(plan["allocations"][0]["execution_sha256"]) != 64
    ):
        raise ValueError("Old Motion allocation must have failed only admission before learning")


def check_paired_resume(run_dir, record):
    """A split may resume neither half through the former paired worker."""
    if not record["config"].get("assets", {}).get("stair_firmware_runtime", {}).get("paired"):
        return
    previous = read_json(allocation_path(run_dir))
    if previous is not None:
        if previous.get("paired_run") != str(Path(run_dir).resolve()):
            raise ValueError("Inconsistent paired budget settlement")
        raise ValueError("Paired run retired: Motion credit assigned to its independent run")


def checked_record(paths, ref):
    if set(ref) != {"path", "sha256"} or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
        raise ValueError("Motion relay dependency SHA differs")
    return paths.read(ref["path"])


def settled_motion_credit(paths, transfer):
    """Read a sealed shared terminal ledger; never amend either learner's original account."""
    if set(transfer) != {"run", "state", "budget", "settlement", "terminal_receipt"}:
        raise ValueError("Motion transfer needs the shared run, ledger and settlement receipts")
    run, state, budget, historical, terminal = (
        checked_record(paths, transfer[k])
        for k in ("run", "state", "budget", "settlement", "terminal_receipt")
    )
    root = Path(paths.resolve(transfer["run"]["path"])).resolve().parent
    used, limit = budget["used"]["formal"], budget["limits"]["formal"]
    per_learner = dict(motion=used, stair=used)
    attempts = list(budget["attempts"].values())
    original = historical["original_grant_per_policy"]
    before = historical["charged_before_restart_per_policy"]
    charged = before + used
    latest = state.get("latest_model") or {}
    checkpoint = Path(paths.resolve(latest.get("checkpoint", ""))).resolve()
    prior = run["config"]["assets"].get("stair_tread_continuation", {})
    previous = checked_record(paths, historical["previous_settlement"])
    previous_budget = checked_record(paths, historical["source_budget"])
    if (
        any(
            Path(paths.resolve(transfer[k]["path"])).resolve() != root / f"{k}.json"
            or terminal["records"].get(f"{k}.json") != transfer[k]
            for k in ("run", "state", "budget")
        )
        or run["run_id"] != state["run_id"]
        or run["config"]["task"] != "stair"
        or not run["config"]["assets"].get("stair_firmware_runtime", {}).get("paired")
        or run["config"]["limits"]["chain_wall_s"] is not None
        or paths.resolve(prior.get("target_run", "")) != str(root)
        or any(
            prior.get("source_" + k) != historical["source_" + k]
            for k in ("run", "state", "budget")
        )
        or paths.resolve(historical["run"]) != str(root)
        or previous["original_grant_per_policy"] != original
        or previous["remaining_per_policy"]
        != original - previous["charged_before_restart_per_policy"]
        or before
        != previous["charged_before_restart_per_policy"] + previous_budget["used"]["formal"]
        or historical["charged_in_immediate_predecessor_per_policy"]
        != previous_budget["used"]["formal"]
        or historical["remaining_per_policy"] != limit
        or historical["budget_refreshed"] is not False
        or not (0 < used < limit == original - before)
        or state["status"] != "STOPPED_BOUNDED"
        or state["failure"] is not None
        or state["stage"] != "formal"
        or state["updates_used"] != used
        or budget["authorized"] is not True
        or budget["used"]["smoke"] != 0
        or budget["limits"]["smoke"] != 0
        or budget.get("ppo_learner_updates") != per_learner
        or any(a["status"] == "RUNNING" or a["stage"] != "formal" for a in attempts)
        or sum(a["updates"] for a in attempts) != used
        or any(
            sum(a.get("ppo_learner_updates", {}).get(name, 0) for a in attempts) != used
            for name in per_learner
        )
        or latest != state.get("continuation_model")
        or latest.get("update") != used
        or checkpoint.parent != root / "checkpoints"
        or file_sha256(checkpoint) != latest.get("sha256")
        or checkpoint.stat().st_size != latest["bytes"]
        or terminal.get("status") != state["status"]
        or terminal.get("failure") is not None
        or terminal.get("worker_exited") is not True
        or terminal.get("both_full_learners_loaded_cpu") is not True
        or terminal.get("latest_checkpoint") != latest
        or terminal.get("budget_refreshed") is not False
        or terminal.get("original_grant_per_policy") != original
        or terminal.get("charged_cumulative_per_policy") != charged
        or terminal.get("remaining_per_policy") != limit - used
    ):
        raise ValueError("Motion transfer does not match the final settled paired budget")
    return charged, limit - used, original
