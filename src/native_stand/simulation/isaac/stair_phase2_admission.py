"""Bind a scratch 2A reward revision to one settled, unspent allocation."""

from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, read_json
from native_stand.tasks.stair import phase2


def balance_references(job, frozen_assets):
    table = job.assets.get(phase2.BALANCE)
    if table is None:
        return {}
    names = ("run", "state", "budget")
    if set(table) != {*names, "target_run"}:
        raise ValueError("Stair 2A balance requires the three settled source records")
    root = Path(table["run"]["path"]).resolve().parent
    refs = {f"phase2a_predecessor_{name}": table[name] for name in names}
    for name in names:
        ref = table[name]
        if (
            set(ref) != {"path", "sha256"}
            or Path(ref["path"]).resolve() != root / (name + ".json")
            or file_sha256(ref["path"]) != ref["sha256"]
        ):
            raise ValueError("Stair 2A predecessor identity differs: " + name)
    run, state, book = (read_json(table[name]["path"]) for name in names)
    used, limit = book["used"]["formal"], book["limits"]["formal"]
    latest = state.get("latest_model") or {}
    path = Path(latest.get("checkpoint", "")).resolve()
    attempt = book["attempts"].get(state.get("attempt_id"), {})
    target = Path(table["target_run"])
    old = run["config"]
    current = job.as_run_record()
    if (
        not target.is_absolute()
        or target.resolve() == root
        or target.name != job.name
        or old["reward"]["version"] != phase2.REWARD
        or job.reward.version != phase2.PLACEMENT_REWARD
        or not run.get("logical_run_id")
        or state["run_id"] != run["run_id"]
        or state["stage"] != "formal"
        or state["status"] != "STOPPED_BOUNDED"
        or state["failure"] is not None
        or book["authorized"] is not True
        or book["limits"]["smoke"] != 0
        or book["used"]["smoke"] != 0
        or set(book["attempts"]) != {state["attempt_id"]}
        or (
            attempt.get("status"),
            attempt.get("exit_code"),
            attempt.get("reason"),
            attempt.get("updates"),
        )
        != ("STOPPED_BOUNDED", 0, "phase2a_engineering_return_order_unknown", used)
        or used != phase2.ENGINEERING_UPDATES
        or used != state["updates_used"]
        or limit != run["limits"]["formal_updates"]
        or limit != phase2.APPROVED_UPDATES
        or job.limits.formal_updates != limit - used
        or job.limits.chain_wall_s is not None
        or latest != state.get("continuation_model")
        or latest.get("update") != used
        or latest.get("stage") != "formal"
        or path.parent != root / "checkpoints"
        or file_sha256(path) != latest.get("sha256")
        or any(
            json_digest(old[k]) != json_digest(current[k])
            for k in (
                "model",
                "observation",
                "action",
                "control",
                "ppo",
                "curriculum",
                "storage",
                "notifications",
            )
        )
        or any(
            json_digest(old["assets"].get(k)) != json_digest(job.assets.get(k))
            for k in frozen_assets
        )
    ):
        raise ValueError("Stair 2A repair must carry the exact normally settled prior balance")
    refs["phase2a_predecessor_checkpoint"] = {"path": str(path), "sha256": latest["sha256"]}
    return refs
