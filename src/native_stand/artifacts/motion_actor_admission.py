"""Content-bound BC Actor admission into a new Motion PPO grant; no state conversion."""

from .io import file_sha256, json_digest
from .runtime_paths import RuntimePaths

VERSION = "motion_wide_BC_actor_new_grant_v1"
PREPARED = "motion_wide_BC_actor_existing_credit_prepared_v1"
VERSIONS = (VERSION, PREPARED)
_V9 = "motion050_full_matrix_branch_v9"
_V10 = "motion050_core_maneuver_branch_v10"


def _bound_json(paths, ref):
    if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
        raise ValueError("Wide Actor handoff dependency SHA differs")
    return paths.read(ref["path"])


def _check_frozen_holdout(record, paths):
    handoff = _bound_json(paths, record["independent_holdout"])
    final = _bound_json(paths, handoff["independent_final"])
    freeze = _bound_json(paths, final["freeze"])

    def same(key, other):
        ref = handoff[key]
        return ref["sha256"] == other["sha256"] and paths.resolve(ref["path"]) == paths.resolve(
            other["path"]
        )

    if (
        handoff["version"] != "motion050_wide_actor_only_handoff_v1"
        or handoff["stage"] != "VERIFIED_ACTOR_SEED_ONLY"
        or handoff["architecture"] != [31, 2048, 1024, 512, 6]
        or not same("actor", record["source"])
        or not same("output_contract", record["output_contract"])
        or handoff["candidate_freeze"] != final["freeze"]
        or handoff["original_student"] != freeze["actor"]
        or final["version"] != "motion050_wide_external_independent_final_v1"
        or final["accepted"] is not True
        or final["full_declared_matrix_passed"] is not True
        or final["successful_pairing"] is not True
        or final["feedback_used_for_training_or_selection"] is not False
        or final["ppo_updates"] != 0
    ):
        raise ValueError("Wide Actor preparation requires a matching accepted independent holdout")
    return handoff


def _check_preparation(job, record, paths):
    expected = {
        "version",
        "branch",
        "source",
        "output_contract",
        "r2_state",
        "r2_budget",
        "remaining_formal_updates",
        "target_course_sha256",
        "source_model_progress_updates",
        "branch_updates",
        "independent_holdout",
    }
    course = job.assets["branch_course"]["version"]
    if set(record) != expected or (course == _V9 and record["independent_holdout"] is not None):
        raise ValueError("Prepared source needs the matching version-specific receipt")
    if record["independent_holdout"] is not None:
        _check_frozen_holdout(record, paths)
    if (
        job.initialization.mode != "actor_only"
        or job.assets.get("preparation_only") is not True
        or job.assets.get("new_independent_authorization") is not False
        or job.limits.smoke_updates != 0
        or job.limits.formal_updates != 0
        or job.limits.chain_wall_s is not None
        or job.ppo.critic_warmup_updates != 50
        or job.ppo.exploration_leg_rad <= 0
        or job.ppo.exploration_wheel_rad_s <= 0
        or job.assets.get("output_contract_sha256") != record["output_contract"]["sha256"]
        or course not in (_V9, _V10)
        or job.assets["source_policy_retention"]["version"]
        != "supported_C0_qualified_nominal_source_KL_v2"
        or {"bank", "bank_metadata"} & job.assets["source_policy_retention"].keys()
        or json_digest(job.assets["branch_course"]) != record["target_course_sha256"]
        or record["source"]["sha256"] != job.initialization.sha256
        or paths.resolve(record["source"]["path"]) != str(job.initialization.checkpoint)
        or record["source"]["sha256"] != job.assets["source_policy_retention"]["source_sha256"]
        or record["branch_updates"] != 0
    ):
        raise ValueError("Existing-credit Motion Actor preparation is strictly zero-budget")
    state = paths.read(record["r2_state"]["path"])
    budget = paths.read(record["r2_budget"]["path"])
    used = budget["used"]["formal"]
    if (
        state["status"] != "STOPPED_BOUNDED"
        or state["failure"] is not None
        or used != state["updates_used"]
        or any(a["status"] in ("RUNNING", "SUBMITTED") for a in budget["attempts"].values())
        or budget["limits"]["formal"] - used != record["remaining_formal_updates"]
        or type(record["remaining_formal_updates"]) is not int
        or record["remaining_formal_updates"] <= 0
        or record["source_model_progress_updates"] != 0
        or job.assets["original_online_limit"] - job.assets["historical_online_updates"]
        != record["remaining_formal_updates"]
    ):
        raise ValueError("Original r2 formal settlement differs")
    return record


def read_admission(job):
    paths = RuntimePaths.from_assets(job.assets)
    reference = job.assets.get("wide_actor_admission")
    if reference != job.assets.get("branch_initialization"):
        raise ValueError("Wide Actor and course admission must be the same record")
    if not reference or file_sha256(paths.resolve(reference["path"])) != reference["sha256"]:
        raise ValueError("Wide Actor admission SHA differs")
    record = paths.read(reference["path"])
    if record.get("version") not in VERSIONS or record.get("branch") != "motion":
        raise ValueError("Unknown wide Actor admission")
    preparing = record["version"] == PREPARED
    keys = ("r2_state", "r2_budget") if preparing else ("authorization", "settlement", "allocation")
    for key in ("source", "output_contract", *keys):
        ref = record[key]
        if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
            raise ValueError("Wide Actor dependency SHA differs: " + key)
    if preparing:
        return _check_preparation(job, record, paths)
    prior_updates = record.get("prior_smoke_updates", 0)
    if prior_updates:
        if type(prior_updates) is not int or prior_updates < 0:
            raise ValueError("Invalid prior smoke consumption")
        evidence = {}
        for key in ("state", "budget"):
            ref = record["prior_smoke"][key]
            if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
                raise ValueError("Prior smoke settlement identity differs")
            evidence[key] = paths.read(ref["path"])
        if (
            evidence["state"]["status"] not in ("COMPLETED", "STOPPED_BOUNDED")
            or evidence["state"]["updates_used"] != prior_updates
            or sum(evidence["budget"]["used"].values()) != prior_updates
            or any(a["status"] == "RUNNING" for a in evidence["budget"]["attempts"].values())
        ):
            raise ValueError("Prior smoke must be settled before formal grant use")
    grant = paths.read(record["authorization"]["path"])
    settled = paths.read(record["settlement"]["path"])
    if (
        type(grant.get("new_online_updates")) is not int
        or grant["new_online_updates"] <= 0
        or grant.get("wall_s") is not None
        or grant.get("old_remaining_retired") != settled["retired_remaining_updates"]
        or settled["historical_online_updates"] + prior_updates
        != job.assets["historical_online_updates"]
        or job.assets["original_online_limit"]
        != settled["historical_online_updates"] + grant["new_online_updates"]
        or job.assets.get("new_independent_authorization") is not True
        or record["target_course_sha256"] != json_digest(job.assets["branch_course"])
        or record["output_contract"]["sha256"] != job.assets["output_contract_sha256"]
        or (
            job.initialization.mode == "actor_only"
            and record["source"]["sha256"] != job.initialization.sha256
        )
        or record["source"]["sha256"] != job.assets["source_policy_retention"]["source_sha256"]
        or record["branch_updates"] != 0
        or job.action.version != "motion_multiheight020_support_center_050_80_v1"
    ):
        raise ValueError("Wide Actor source, grant, course or contract differs")
    return record


def require_allocation(job):
    record = read_admission(job)
    paths = RuntimePaths.from_assets(job.assets)
    if record["version"] == PREPARED:
        raise ValueError("Prepared test Actor has no executable allocation")
    prior = record.get("prior_failed_zero")
    if prior:
        if file_sha256(paths.resolve(prior["path"])) != prior["sha256"]:
            raise ValueError("Failed-attempt settlement identity differs")
        for attempt in paths.read(prior["path"])["attempts"]:
            for key in ("state", "budget"):
                ref = attempt[key]
                if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
                    raise ValueError("Failed-attempt evidence changed")
            state = paths.read(attempt["state"]["path"])
            budget = paths.read(attempt["budget"]["path"])
            if state["status"] != "FAILED" or state["updates_used"] or any(budget["used"].values()):
                raise ValueError("Only zero-consumption failed allocation may be retried")
    plan = paths.read(record["allocation"]["path"])
    entries = plan["entries"]
    if (
        plan["authorization_sha256"] != record["authorization"]["sha256"]
        or len({r["run_id"] for r in entries}) != len(entries)
        or any(type(r[k]) is not int or r[k] < 0 for r in entries for k in ("smoke", "formal"))
        or sum(r["smoke"] + r["formal"] for r in entries)
        != paths.read(record["authorization"]["path"])["new_online_updates"]
    ):
        raise ValueError("Wide Actor grant allocation differs")
    matches = [r for r in entries if r["run_id"] == job.name]
    if len(matches) != 1:
        raise ValueError("No unique wide Actor allocation for this run")
    entry = matches[0]
    if (entry["smoke"], entry["formal"]) != (job.limits.smoke_updates, job.limits.formal_updates):
        raise ValueError("Run limits differ from immutable allocation")
    return entry


def validate_payload(payload, job, contract):
    record = read_admission(job)
    if (
        payload.get("inference_spec", {}).get("kind") != "tanh"
        or payload.get("interface_version") != job.model.interface
        or payload.get("action_version") != job.action.version
        or json_digest(payload.get("output_contract")) != json_digest(contract)
        or payload.get("execution_timing") != job.assets["delayed_execution"]
    ):
        raise ValueError("BC Actor inference, physical output or timing differs")
    if record["version"] == PREPARED and record["independent_holdout"] is not None:
        paths = RuntimePaths.from_assets(job.assets)
        handoff = _bound_json(paths, record["independent_holdout"])
        if (
            payload.get("actor_only") is not True
            or payload.get("source_actor_sha256") != handoff["original_student"]["sha256"]
        ):
            raise ValueError(
                "Delivered Actor must reference the independently tested frozen source"
            )
    retention = job.assets["source_policy_retention"]
    retention_version = (
        "supported_C0_qualified_nominal_source_KL_v2"
        if record["version"] == PREPARED
        else "motion48_per_command_nominal_source_KL_v4"
    )
    if (
        retention.get("version") != retention_version
        or retention.get("physical_output_scales") != [0.5, 0.5, 80.0, 0.5, 0.5, 80.0]
        or retention.get("output_contract_sha256") != record["output_contract"]["sha256"]
    ):
        raise ValueError("Wide Actor protection requires the same frozen output contract")
    return record
