"""Content-bound BC Actor admission into a new Motion PPO grant; no state conversion."""

from pathlib import Path

from .io import file_sha256, json_digest
from .runtime_paths import RuntimePaths

VERSION = "motion_wide_BC_actor_new_grant_v1"
PREPARED = "motion_wide_BC_actor_existing_credit_prepared_v1"
WARM_START = "motion_v10_warm_start_existing_credit_v1"
WARM_START_AUTH = "motion_explicit_user_warm_start_v1"
BASELINE_START_AUTH = "motion_v10_explicit_dr_spin_start_v1"
_DR_SPIN_KEYS = ("anchor_yaw_positive_0", "anchor_yaw_negative_0")
VERSIONS = (VERSION, PREPARED, WARM_START)
_V9 = "motion050_full_matrix_branch_v9"
_V10 = "motion050_core_maneuver_branch_v10"


def _verify_ref(paths, ref):
    if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
        raise ValueError("Wide Actor handoff dependency SHA differs")


def _bound_json(paths, ref):
    _verify_ref(paths, ref)
    return paths.read(ref["path"])


def _identity(ref):
    return {key: ref[key] for key in ("path", "sha256")}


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
        or final["successful_pairing"] is not True
        or final["feedback_used_for_training_or_selection"] is not False
        or final["ppo_updates"] != 0
    ):
        raise ValueError("Wide Actor preparation requires a matching accepted independent holdout")
    warm = record.get("warm_start")
    if warm is None:
        if final["accepted"] is not True or final["full_declared_matrix_passed"] is not True:
            raise ValueError(
                "Wide Actor preparation requires a matching accepted independent holdout"
            )
        return handoff
    if set(warm) != {"status", "authorization"} or warm["status"] != "NOT_ACCEPTED":
        raise ValueError("Warm start must explicitly preserve NOT_ACCEPTED status")

    # A handoff is evidence, not authorization. Independently bind the user's
    # scope to these exact files, including the unstripped original Student.
    grant = _bound_json(paths, warm["authorization"])
    expected = dict(
        version=WARM_START_AUTH,
        decision="USER_EXPLICITLY_AUTHORIZED",
        course=_V10,
        status="NOT_ACCEPTED",
        actor=record["source"],
        original_student=_identity(freeze["actor"]),
        output_contract=record["output_contract"],
        handoff=record["independent_holdout"],
        independent_final=handoff["independent_final"],
        conditional_remaining_formal_updates=record["remaining_formal_updates"],
    )
    if (
        grant != expected
        or final["accepted"] is not False
        or final["full_declared_matrix_passed"] is not False
        or final.get("fixed_checkpoint_closed_loop") is not True
        or final.get("parent_unchanged") is not True
        or final.get("bc_rounds") != 0
        or freeze.get("authorization") != {"PPO_updates": 0, "BC_rounds": 0}
        or freeze.get("final_feedback_for_training") is not False
        or freeze.get("final_feedback_for_selection") is not False
        or handoff.get("ppo_updates") != 0
        or handoff.get("bc_rounds") != 0
        or handoff.get("ppo_authorization") != 0
        or handoff.get("accepted_for_deployment") is not False
        or handoff.get("full_declared_matrix_passed") is not False
    ):
        raise ValueError("Warm start authorization, independent evidence or budget differs")
    for key in ("actor", "original_student", "output_contract"):
        _verify_ref(paths, grant[key])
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
    formal = record["version"] == WARM_START
    warm = "warm_start" in record
    if warm:
        expected.add("warm_start")
    if formal:
        expected.update(("baseline", "run_path"))
        expected.update(
            key for key in ("baseline_start_authorization", "prior_failed_zero") if key in record
        )
    if (
        set(record) != expected
        or (course == _V9 and record["independent_holdout"] is not None)
        or (
            warm
            and (course != _V10 or not record["warm_start"] or not record["independent_holdout"])
        )
        or (formal and not warm)
    ):
        raise ValueError("Prepared source needs the matching version-specific receipt")
    if record["independent_holdout"] is not None:
        _check_frozen_holdout(record, paths)
    if (
        job.initialization.mode != "actor_only"
        or job.assets.get("preparation_only") is not (not formal)
        or job.assets.get("new_independent_authorization") is not False
        or job.limits.smoke_updates != 0
        or job.limits.formal_updates != (record["remaining_formal_updates"] if formal else 0)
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
        raise ValueError("Existing-credit Motion Actor contract or allocation differs")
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
    if formal:
        _check_warm_start_baseline(job, record, paths)
    return record


def _check_warm_start_baseline(job, record, paths):
    receipt = _bound_json(paths, record["baseline"])
    if (
        receipt.get("version") != "motion_v10_warm_start_isaac_baseline_v1"
        or receipt.get("actor_sha256") != record["source"]["sha256"]
        or receipt.get("target_course_sha256") != record["target_course_sha256"]
        or receipt.get("independent_holdout_sha256") != record["independent_holdout"]["sha256"]
        or receipt.get("ppo_updates") != 0
        or receipt.get("budget_unchanged") is not True
        or receipt.get("envs") != 344
        or receipt.get("policy_steps") != 3020
        or receipt.get("wall_cap_hit") is not False
        or receipt.get("observation_dims") != [31, 881]
        or receipt.get("finite") is not True
        or receipt.get("penetration_safe") is not True
        or receipt.get("engine_completed") is not True
        or receipt.get("physical_gpu_uuid") != job.assets["physical_gpu_uuid"]
        or receipt.get("gpu_sharing") != job.assets.get("motion_relay_gpu_sharing")
        or job.runtime.envs != 4096
        or job.runtime.steps_per_env != 64
        or job.limits.sample_limit is not None
        or job.diagnostics.get("startup_wait_for_saved_update") is not True
        or not Path(record["run_path"]).is_absolute()
        or Path(record["run_path"]).name != job.name
    ):
        raise ValueError("Motion v10 formal warm start requires its passed 344-env native baseline")
    gates = receipt["retention"]
    allowed = ()
    if "baseline_start_authorization" in record:
        authorization = _bound_json(paths, record["baseline_start_authorization"])
        if authorization != dict(
            version=BASELINE_START_AUTH,
            decision="USER_EXPLICITLY_AUTHORIZED",
            baseline=record["baseline"],
            source=record["source"],
            run_path=record["run_path"],
            waived_prelaunch_retention=list(_DR_SPIN_KEYS),
        ):
            raise ValueError("Motion v10 baseline start authorization differs")
        allowed = _DR_SPIN_KEYS
    if len(gates) != 18 or any(
        not _baseline_cohort_passes(key, row, allowed) for key, row in gates.items()
    ):
        raise ValueError("Motion v10 baseline did not clear the training retention gate")


def _baseline_cohort_passes(key, row, allowed):
    if row["ended"] != 16 or not 0 <= row["passed"] <= row["full"] <= 16:
        return False
    if key in allowed and row["status"] == "FAILED":
        # Explicit launch decision only: no waiver for incomplete or fallen episodes.
        return row["profile"] == 0 and row["full"] == row["ended"]
    nominal = row["profile"] < 0
    return (
        row["status"] == "PASSED"
        and row["full"] / row["ended"] >= (0.95 if nominal else 0.85)
        and row["passed"] / row["ended"] >= (0.95 if nominal else 0.50)
    )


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
    existing_credit = record["version"] in (PREPARED, WARM_START)
    keys = (
        ("r2_state", "r2_budget")
        if existing_credit
        else ("authorization", "settlement", "allocation")
    )
    for key in ("source", "output_contract", *keys):
        ref = record[key]
        if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
            raise ValueError("Wide Actor dependency SHA differs: " + key)
    if existing_credit:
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
    if record["version"] == WARM_START:
        return dict(
            run_id=job.name, run_path=record["run_path"], smoke=0, formal=job.limits.formal_updates
        )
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


def validate_inference_payload(payload, job, contract):
    if (
        payload.get("inference_spec", {}).get("kind") != "tanh"
        or payload.get("interface_version") != job.model.interface
        or payload.get("action_version") != job.action.version
        or json_digest(payload.get("output_contract")) != json_digest(contract)
        or payload.get("execution_timing") != job.assets["delayed_execution"]
    ):
        raise ValueError("BC Actor inference, physical output or timing differs")


def validate_payload(payload, job, contract):
    record = read_admission(job)
    validate_inference_payload(payload, job, contract)
    if record["version"] in (PREPARED, WARM_START) and record["independent_holdout"] is not None:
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
        if record["version"] in (PREPARED, WARM_START)
        else "motion48_per_command_nominal_source_KL_v4"
    )
    if (
        retention.get("version") != retention_version
        or retention.get("physical_output_scales") != [0.5, 0.5, 80.0, 0.5, 0.5, 80.0]
        or retention.get("output_contract_sha256") != record["output_contract"]["sha256"]
    ):
        raise ValueError("Wide Actor protection requires the same frozen output contract")
    return record
