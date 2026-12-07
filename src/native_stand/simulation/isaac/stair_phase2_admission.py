"""Bind a 2A revision to one settled allocation and, if declared, its full learner."""

from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, read_json
from native_stand.tasks.stair import phase2


def support_grant_references(job):
    grant = job.assets.get(phase2.SUPPORT_GRANT)
    if grant is None:
        return {}
    if set(grant) != {"target_run", "reward_order"}:
        raise ValueError("Stair 2A support grant requires one run and a reward-order receipt")
    target = Path(grant["target_run"])
    ref = grant["reward_order"]
    path = Path(ref["path"])
    if (
        not target.is_absolute()
        or target.name != job.name
        or set(ref) != {"path", "sha256"}
        or not path.is_absolute()
        or file_sha256(path) != ref["sha256"]
    ):
        raise ValueError("Stair 2A support grant identity differs")
    report = read_json(path)
    if (
        report.get("version") != phase2.SUPPORT_REWARD
        or report.get("reward_contract_sha256") != json_digest(job.as_run_record()["reward"])
        or report.get("passed") is not True
        or report.get("old_score_reconstructed") is not True
        or not 3 <= report.get("u200_fixed_cases", 0) <= 6
        or report.get("u200_guide_timeout_cases", 0) < 1
    ):
        raise ValueError("Stair 2A support grant lacks a passing physical reward-order receipt")
    return {"phase2a_reward_order": ref}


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
    advisory = phase2.from_settled_placement(job)
    source_reward = phase2.PLACEMENT_REWARD if advisory else phase2.REWARD
    source_limit = phase2.APPROVED_UPDATES - (phase2.ENGINEERING_UPDATES if advisory else 0)
    if (
        not target.is_absolute()
        or target.resolve() == root
        or target.name != job.name
        or old["reward"]["version"] != source_reward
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
        or limit != source_limit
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
    if advisory and (
        old["initialization"]["mode"] != "scratch"
        or old["assets"].get(phase2.ASSET) != phase2.asset_contract(source_reward)
        or Path(old["assets"].get(phase2.BALANCE, {}).get("target_run", "")).resolve() != root
        or job.initialization.mode != "full"
        or job.initialization.checkpoint.resolve() != path
        or job.initialization.sha256 != latest["sha256"]
        or any(
            json_digest(old[k]) != json_digest(current[k])
            for k in ("reward", "runtime", "evaluation")
        )
    ):
        raise ValueError("Stair 2A advisory continuation requires its unchanged full learner")
    refs["phase2a_predecessor_checkpoint"] = {"path": str(path), "sha256": latest["sha256"]}
    return refs


def validate_full_source(job, source, references):
    """Verify the full initialization without treating lineage refs as plant changes."""
    from native_stand.artifacts.handoff import validate_resume_identity
    from native_stand.tasks.stair.course import Course

    ref = references["phase2a_predecessor_checkpoint"]
    run_path = Path(references["phase2a_predecessor_run"]["path"])
    record = read_json(run_path)
    payload = source.payload
    validate_resume_identity(source, run_path.parent)
    frozen = record["config"]
    counters = payload["counters"]
    runtime = payload["runtime_state"]
    old_refs = payload["required_dependencies"]
    contract_sections = ("model", "observation", "action", "control", "reward", "curriculum", "ppo")

    def physical_sha(refs):
        return {
            name: item["sha256"]
            for name, item in refs.items()
            if not name.startswith("phase2a_predecessor_")
        }

    step = phase2.ENGINEERING_UPDATES
    if (
        source.path != Path(ref["path"])
        or source.sha256 != ref["sha256"]
        or payload["source_identity"] != record["source"]
        or payload["config_contract_sha256"]
        != json_digest({k: frozen[k] for k in contract_sections})
        or payload["interface_version"] != phase2.ACTOR
        or payload["critic_privileged_version"] != phase2.CRITIC
        or payload["action_version"] != phase2.ACTION
        or payload["output_contract"] != phase2.output_contract()
        or payload["stage"] != "formal"
        or payload["update"] != step
        or counters["updates"] != step
        or counters["samples"] != step * job.runtime.samples_per_update
        or not payload.get("training_rng")
        or not payload["optimizer"]["state"]
        or runtime["version"] != phase2.ACTOR
        or runtime["physical_resume"] is not False
        or runtime["reset_counters"].shape != (job.runtime.envs,)
        or physical_sha(old_refs) != physical_sha(references)
    ):
        raise ValueError("Stair 2A full learner, physical dependencies or counters differ")
    course = Course(phase2.COURSE)
    course.restore(runtime["course"])
    if course.level != 0 or course.window_start != 1:
        raise ValueError("Stair 2A continuation must start at the settled engineering window")
