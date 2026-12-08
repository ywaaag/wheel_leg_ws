"""从已选完整模型创建新分支；不放宽同 run/最终停止点恢复规则。"""

from __future__ import annotations

import copy
from pathlib import Path

from .io import file_sha256, json_digest, read_json
from .runtime_paths import RuntimePaths

VERSION = "selected_full_training_branch_v1"
ALLOCATED = "selected_full_bounded_branch_v2"
ALLOCATED_TRAINING = "selected_full_allocated_branch_v3"
PREPARATION = "full_motion_course_preparation_v1"
ALLOCATED_COURSE = "full_motion_course_allocated_v2"
CONTINUED_COURSE = "full_motion_course_continued_v1"
TRANSFERRED_MOTION_COURSE = "full_motion_course_from_settled_paired_credit_v1"
ALLOCATED_STAIR_COURSE = "full_motion_stair_allocated_v1"
NEW_COURSE_GRANTS = (ALLOCATED_COURSE, ALLOCATED_STAIR_COURSE)
TRAINING_COURSE_RECORDS = (*NEW_COURSE_GRANTS, CONTINUED_COURSE, TRANSFERRED_MOTION_COURSE)
COURSE_RECORDS = (PREPARATION, *TRAINING_COURSE_RECORDS)
FULL_MATRIX_TRANSITION = "motion_v6_to_full_matrix_v8_v1"
RUNOUT_TRANSITION = "motion_v6_to_runout_v7_v1"
M09_TRANSITION = "motion_v10_to_m09_v11"
M09_CONTINUATION = "motion_m09_v11_same_course_v1"
M09_GRADE_REPAIR = "motion_m09_v11_grade_impact_v1"
M09_SHARED_GRADE = "motion_m09_v11_shared_grade_repair_v1"
M09_GRADE_REPAIRS = (M09_GRADE_REPAIR, M09_SHARED_GRADE)
_M09_COURSE = "motion050_core_maneuver_m09_branch_v11"
_MATRIX_SCENE = "motion_full_matrix_scene"


def _matches_checkpoint(reference, update, path, sha):
    return (
        reference["checkpoint"] == path
        and reference["sha256"] == sha
        and reference["update"] == update
    )


def _check_selected_stair_checkpoint(record, paths, state, selected):
    """A same-run reselection leaves the terminal state and full budget untouched."""
    latest = state["latest_model"]
    update, path, sha = (selected[k] for k in ("model_local_update", "path", "sha256"))
    inventory = record.get("selected_checkpoint_inventory")
    if inventory is None:
        if not _matches_checkpoint(latest, update, path, sha):
            raise ValueError("课程准备的模型进度与实际消耗不一致")
        return
    checkpoint_dir = Path(latest["checkpoint"]).resolve().parent
    if (
        record["version"] not in (PREPARATION, CONTINUED_COURSE)
        or (not record.get("reward_transition") and not record.get("downhill_reward_transition"))
        or type(update) is not int
        or not 0 <= update < latest["update"]
        or Path(path).resolve().parent != checkpoint_dir
        or checkpoint_dir.name != "checkpoints"
        or checkpoint_dir.parent.name != state["run_id"]
        or file_sha256(paths.resolve(inventory["path"])) != inventory["sha256"]
    ):
        raise ValueError("Stair回选必须绑定同run更早的完整保存点及其清单SHA")
    rows = paths.read(inventory["path"])["checkpoints"]
    if latest not in rows or sum(_matches_checkpoint(r, update, path, sha) for r in rows) != 1:
        raise ValueError("Stair回选完整保存点或最终保存点与清单不一致")


def _verify_runout_terminal_gap(record, paths, state, budget, selected, interval):
    """Allow only the actual latest full point after a charged, cancelled rollout."""
    missing = state["updates_used"] - selected["model_local_update"]
    gap = record.get("terminal_checkpoint_gap")
    if not missing:
        return gap is None
    if not isinstance(gap, dict) or set(gap) != {"charged_without_checkpoint", "owner_stop"}:
        return False
    ref = gap["owner_stop"]
    if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
        return False
    stop = Path(paths.resolve(ref["path"]))
    if (
        gap["charged_without_checkpoint"] != missing
        or not 0 < missing < interval  # the source run's actual periodic save rate
        or stop.name != "stop_request.json"
        or stop.parent != Path(paths.resolve(record["source_run"]["path"])).parent
        or file_sha256(stop) != ref["sha256"]
    ):
        return False
    request = read_json(stop)
    ended = budget["attempts"].get(state.get("attempt_id"), {})
    return (
        request.get("requester") == "wheel-leg stop"
        and Path(paths.resolve(request["applies_to_run"])) == stop.parent
        and ended.get("status") == "STOPPED_BOUNDED"
        and ended.get("stage") == "formal"
        and ended.get("exit_code") == 0
        and ended.get("reason") == "rollout_incomplete"
        and ended["started_unix_s"] <= request["requested_unix_s"] <= ended["finished_unix_s"]
    )


def _verify_material_failure(record, paths, run, state, budget, selected):
    """Bind the latest v10 full point to the actual failed reset and paid updates."""
    failure = record["material_failure"]
    if set(failure) != {"path", "sha256", "charged_without_checkpoint"}:
        raise ValueError("Motion material failure receipt fields differ")
    run_path = Path(paths.resolve(record["source_run"]["path"])).resolve()
    directory = run_path.parent
    for ref, target in (
        (record["observed_state"], directory / "state.json"),
        (record["observed_budget"], directory / "budget.json"),
        (failure, directory / "engine_failure.json"),
    ):
        if Path(paths.resolve(ref["path"])).resolve() != target:
            raise ValueError("Motion material failure evidence must belong to its source run")
    if file_sha256(paths.resolve(failure["path"])) != failure["sha256"]:
        raise ValueError("Motion material failure receipt SHA differs")
    receipt = paths.read(failure["path"])
    config = run["config"]
    attempts = budget["attempts"]
    attempt = attempts.get(state.get("attempt_id"), {})
    error = "RuntimeError('Final wheel material does not match its verified native assignment')"
    used = state["updates_used"]
    gap = used - selected["model_local_update"]
    if (
        record["version"] != CONTINUED_COURSE
        or record.get("preserve_course") is not True
        or run_path.name != "run.json"
        or run["run_id"] != directory.name
        or not run.get("logical_run_id")
        or (config["task"], config["backend"], config["algorithm"]) != ("motion", "isaac", "ppo")
        or config["curriculum"]["version"] != "motion050_core_maneuver_branch_v10"
        or state["status"] != "FAILED"
        or state["failure"] != error
        or receipt["error"] != error
        or receipt["updates_used"] != used
        or receipt["reported_before_application_shutdown"] is not True
        or not budget["authorized"]
        or budget["limits"] != {k: config["limits"][k + "_updates"] for k in ("smoke", "formal")}
        or budget["used"] != {"smoke": 0, "formal": used}
        or any(a["status"] in ("RUNNING", "SUBMITTED") for a in attempts.values())
        or sum(a["updates"] for a in attempts.values()) != used
        or attempt.get("status") != "FAILED"
        or attempt.get("stage") != "formal"
        or attempt.get("reason") != error
        or failure["charged_without_checkpoint"] != gap
        or not 0 <= gap < config["storage"]["checkpoint_every_updates"]
        or Path(selected["path"]).resolve().parent != directory / "checkpoints"
        or record.get("selected_checkpoint_inventory") is not None
    ):
        raise ValueError("Motion material restart requires its settled latest v10 checkpoint")


def _verify_m09_grade_fault(record, paths, run, state, budget, selected, used):
    transition = record["m09_transition"]
    run_path = Path(paths.resolve(record["source_run"]["path"])).resolve()
    root = run_path.parent
    if (
        run_path.name != "run.json"
        or root.name != run["run_id"]
        or not run.get("logical_run_id")
        or any(
            Path(paths.resolve(record["observed_" + name]["path"])).resolve()
            != root / (name + ".json")
            for name in ("state", "budget")
        )
    ):
        raise ValueError("Motion grade repair requires the original settled run files")
    evidence = {}
    for key, filename in (
        ("engine_failure", "engine_failure.json"),
        ("fault", "runtime_fault_detail.json"),
    ):
        proof = transition[key]
        resolved = Path(paths.resolve(proof["path"])).resolve()
        if resolved != root / filename or file_sha256(resolved) != proof["sha256"]:
            raise ValueError("Motion grade fault evidence identity differs: " + key)
        evidence[key] = paths.read(proof["path"])
    engine, fault = evidence["engine_failure"], evidence["fault"]
    matrix = fault["matrix_contact"]
    old = run["config"]
    attempt = budget["attempts"].get(state.get("attempt_id"), {})
    error = "RuntimeError('step safety: runtime fault')"
    gap = used - selected["model_local_update"]
    if (
        record["version"] != ALLOCATED_COURSE
        or record.get("preserve_course") is not True
        or record.get("selected_checkpoint_inventory") is not None
        or old["curriculum"]["version"] != _M09_COURSE
        or old["task"] != "motion"
        or (state["status"], state["stage"], state["failure"]) != ("FAILED", "formal", error)
        or (attempt.get("status"), attempt.get("stage"), attempt.get("reason"))
        != ("FAILED", "formal", error)
        or attempt.get("finished_unix_s") is None
        or engine["error"] != error
        or engine["reported_before_application_shutdown"] is not True
        or not budget["authorized"]
        or budget["limits"] != {k: old["limits"][k + "_updates"] for k in ("smoke", "formal")}
        or budget["used"] != {"smoke": 0, "formal": used}
        or any(a["status"] in ("SUBMITTED", "RUNNING") for a in budget["attempts"].values())
        or sum(a["updates"] for a in budget["attempts"].values()) != used
        or engine["updates_used"] != used
        or fault["updates_used"] != used
        or fault["physical_tick"] != engine["physical_tick"]
        or transition["charged_without_checkpoint"] != gap
        or not 0 <= gap < old["storage"]["checkpoint_every_updates"]
        or Path(selected["path"]).resolve().parent != root / "checkpoints"
        or matrix["family"] != [1]
        or matrix["grade_deg"] != [10]
        or matrix["invalid_contact_stream"] != [False]
        or matrix["matrix_fault"] != [True]
        or fault["severe_penetration_m"] != 0.005
        or not all(
            len(matrix[key]) == 1 and matrix[key][0] < -fault["severe_penetration_m"]
            for key in ("minimum_native_gap_m", "minimum_protection_gap_m")
        )
    ):
        raise ValueError("Motion grade repair needs the verified slope fault and settled PPO gap")


def _verify_m09_settlement(record, paths, run, state, budget, selected, used):
    mode = record["m09_transition"].get("version")
    if mode in M09_GRADE_REPAIRS:
        _verify_m09_grade_fault(record, paths, run, state, budget, selected, used)
        return
    same_course = mode == M09_CONTINUATION
    directory = Path(paths.resolve(record["source_run"]["path"])).resolve().parent
    normally_stopped = state["status"] == "STOPPED_BOUNDED" and state["failure"] is None
    if (
        record["version"] != CONTINUED_COURSE
        or mode not in (M09_TRANSITION, M09_CONTINUATION)
        or not (
            normally_stopped or (same_course and state["status"] == "FAILED" and state["failure"])
        )
        or not budget["authorized"]
        or budget["used"]["smoke"] != 0
        or selected["model_local_update"] != used
        or sum(a["updates"] for a in budget["attempts"].values()) != used
        or any(a["status"] in ("SUBMITTED", "RUNNING") for a in budget["attempts"].values())
        or record.get("preserve_course") is not same_course
        or any(
            Path(paths.resolve(record[key]["path"])).resolve().parent != directory
            for key in ("observed_budget", "observed_state")
        )
    ):
        raise ValueError("M09 requires its latest complete, settled source with no update gap")
    if same_course:
        attempt = budget["attempts"].get(state.get("attempt_id"), {})
        if (
            state.get("stage") != "formal"
            or attempt.get("stage") != "formal"
            or attempt.get("status") != state["status"]
            or attempt.get("finished_unix_s") is None
            or (not normally_stopped and attempt.get("reason") != state["failure"])
            or Path(selected["path"]).resolve().parent != directory / "checkpoints"
        ):
            raise ValueError("M09 same-course continuation requires the settled formal attempt")


def _read_preparation(record, paths):
    """Bind preparation, a new grant or an explicit remaining-budget course continuation."""
    if (
        record.get("branch") != "motion"
        or record.get("branch_updates") != 0
        or record.get("budget_status")
        != (
            "MOTION_TRAINING"
            if record["version"] in TRAINING_COURSE_RECORDS
            else "PREPARATION_ONLY"
        )
    ):
        raise ValueError("课程准备记录不能分配额度")
    transition = record.get("downhill_transition", {}).get("version")
    full_matrix = transition == FULL_MATRIX_TRANSITION
    runout_transition = transition in (RUNOUT_TRANSITION, FULL_MATRIX_TRANSITION)
    values = {}
    for key in (
        "source_run",
        "observed_state",
        "observed_budget",
        "output_contract",
        "center_binding",
    ):
        ref = record[key]
        if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
            raise ValueError("课程准备来源SHA不同: " + key)
        values[key] = paths.read(ref["path"])
    selected = paths.view(record["source"])
    if file_sha256(selected["path"]) != selected["sha256"] or not selected["full_checkpoint"]:
        raise ValueError("课程准备完整来源SHA不同")
    state, budget, run = (values[k] for k in ("observed_state", "observed_budget", "source_run"))
    used = sum(budget["used"].values())
    historical = run["config"]["assets"]["historical_online_updates"]
    original = run["config"]["assets"]["original_online_limit"]
    if (
        state["run_id"] != run["run_id"]
        or state["updates_used"] != used
        or state["latest_model"]["update"] > used
        or selected["model_local_update"] > used
        or record["source_model_online_updates"] != historical + selected["model_local_update"]
        or record["rolled_back_updates_not_refunded"] is not True
    ):
        raise ValueError("课程准备的模型进度与实际消耗不一致")
    _check_selected_stair_checkpoint(record, paths, state, selected)
    if "m09_transition" in record:
        _verify_m09_settlement(record, paths, run, state, budget, selected, used)
    if "material_failure" in record:
        _verify_material_failure(record, paths, run, state, budget, selected)
    if record["version"] == TRANSFERRED_MOTION_COURSE:
        from .motion_relay_transfer import settled_motion_credit

        charged, remainder, grant = settled_motion_credit(paths, record["paired_credit"])
        if (
            run["config"]["task"] != "motion"
            or state["status"] != "STOPPED_BOUNDED"
            or state["failure"] is not None
            or not budget["authorized"]
            or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
            or sum(a["updates"] for a in budget["attempts"].values()) != used
            or record.get("new_authorization")
            or record.get("preserve_course")
            or record.get("prior_smoke_updates", 0) != 0
            or record.get("adopted_grant_updates") != grant
            or record["authorization_spent_updates"] != charged
            or record["shared_remaining_updates"] != remainder
            or record["settlement"] != record["paired_credit"]["terminal_receipt"]
        ):
            raise ValueError(
                "Motion full source and settled transferred credit must be independent"
            )
    elif (
        record["authorization_spent_updates"] != historical + used
        or record["shared_remaining_updates"] != sum(budget["limits"].values()) - used
        or record["authorization_spent_updates"] + record["shared_remaining_updates"] != original
    ):
        raise ValueError("课程准备的模型进度与实际消耗不一致")
    if record["version"] in (*NEW_COURSE_GRANTS, CONTINUED_COURSE) and (
        state["status"] not in ("FAILED", "STOPPED_BOUNDED", "COMPLETED")
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or (
            record["version"] in NEW_COURSE_GRANTS
            and (
                record.get("retired_remaining_updates")
                != record["shared_remaining_updates"]
                - (record.get("prior_formal_updates", 0) if full_matrix else 0)
                or not record.get("new_authorization")
            )
        )
        or (
            record["version"] == CONTINUED_COURSE
            and (
                bool(record.get("new_authorization"))
                or record.get("retired_remaining_updates", 0) != 0
            )
        )
    ):
        raise ValueError("新课程分配必须绑定已结算旧任务并退役旧余额")
    if (
        runout_transition
        and record["version"] != PREPARATION
        and (
            record["version"] != (ALLOCATED_COURSE if full_matrix else CONTINUED_COURSE)
            or state["status"] != "STOPPED_BOUNDED"
            or state["failure"] is not None
            or not _verify_runout_terminal_gap(
                record,
                paths,
                state,
                budget,
                selected,
                run["config"]["storage"]["checkpoint_every_updates"],
            )
            or record.get("prior_smoke_updates", 0) != 0
        )
    ):
        raise ValueError("Motion v7 requires the latest complete, gracefully settled v6 checkpoint")
    if record["version"] in (*NEW_COURSE_GRANTS, CONTINUED_COURSE):
        ref = record["settlement"]
        if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
            raise ValueError("旧任务结算身份不同")
        settlement = paths.read(ref["path"])
        if (
            settlement["state"] != paths.view(record["observed_state"])
            or settlement["budget"] != paths.view(record["observed_budget"])
            or settlement["consumed_total"] != record["authorization_spent_updates"]
            or settlement["retired_remaining_updates"]
            != (
                record["retired_remaining_updates"] if record["version"] in NEW_COURSE_GRANTS else 0
            )
            or (
                runout_transition
                and settlement.get("terminal_checkpoint_gap")
                != record.get("terminal_checkpoint_gap")
            )
            or settlement.get("material_failure") != record.get("material_failure")
            or (
                record.get("m09_transition", {}).get("version") in M09_GRADE_REPAIRS
                and settlement.get("m09_transition") != record["m09_transition"]
            )
        ):
            raise ValueError("旧结算未绑定实际消耗和退役余额")
    return {
        **record,
        "selected": selected,
        "selection_record": {
            "source_center_binding": paths.view(record["center_binding"]),
            "output_contract_sha256": record["output_contract"]["sha256"],
        },
    }


def read_branch(assets):
    reference = assets.get("branch_initialization")
    if reference is None:
        return None
    paths = RuntimePaths.from_assets(assets)
    path = paths.resolve(reference["path"])
    if file_sha256(path) != reference["sha256"]:
        raise ValueError("分支初始化契约SHA不同")
    record = read_json(path)
    from .motion_actor_admission import VERSIONS as ACTOR_GRANTS

    if record.get("version") in ACTOR_GRANTS:
        return record
    if record.get("version") in COURSE_RECORDS:
        return _read_preparation(record, paths)
    if record.get("preserve_course") is True:
        raise ValueError("保留课程进度需要显式同课程接续")
    if record.get("version") not in (VERSION, ALLOCATED, ALLOCATED_TRAINING) or record.get(
        "branch"
    ) not in (
        "motion",
        "spin",
    ):
        raise ValueError("未知完整分支初始化契约")
    if record.get("branch_updates") != 0 or (
        record["version"] == VERSION and record.get("budget_status") != "UNALLOCATED"
    ):
        raise ValueError("准备阶段不能创建或预留分支额度")
    for key in ("selection", "settlement"):
        ref = record[key]
        if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
            raise ValueError("分支来源证据SHA不同: " + key)
    selection = paths.view(read_json(paths.resolve(record["selection"]["path"])))
    settlement = paths.view(read_json(paths.resolve(record["settlement"]["path"])))
    selected, final = settlement["selected_checkpoint"], settlement["final_checkpoint"]
    if (
        selection["branch"] != record["branch"]
        or selection["source"]["sha256"] != selected["sha256"]
        or settlement["status"] != "STOPPED_BOUNDED"
        or settlement["failure"] is not None
        or settlement["new_budget_created"] is not False
        or settlement["rolled_back_updates_are_not_refunded"] is not True
        or record["source_model_online_updates"] != selected["model_online_updates"]
        or record["authorization_spent_updates"] != settlement["total_online_updates_consumed"]
        or record["shared_remaining_updates"] != settlement["remaining_updates"]
        or record["authorization_spent_updates"] + record["shared_remaining_updates"]
        != settlement["original_limit"]
    ):
        raise ValueError("分支选择、模型进度与停止结算不一致")
    for ref in (selected, final):
        if file_sha256(ref["path"]) != ref["sha256"] or ref["full_checkpoint"] is not True:
            raise ValueError("选中模型或最终完整停止点身份不同")
    for key, sha_key in (
        ("source_center_binding", None),
        ("output_contract", "output_contract_sha256"),
    ):
        ref = (
            selection[key]
            if sha_key is None
            else dict(path=selection[key], sha256=selection[sha_key])
        )
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("分支中心或输出合同身份不同")
    binding = read_json(selection["source_center_binding"]["path"])
    if (
        binding["policy_sha256"] != selected["sha256"]
        or binding["large_contract_sha256"] != selection["output_contract_sha256"]
    ):
        raise ValueError("中心绑定不是本次选中模型/输出合同")
    return {**record, "selected": selected, "selection_record": selection}


def validate_source(job, loaded):
    record = read_branch(job.assets)
    if record is None:
        return None
    source = loaded.payload
    if record["version"] in COURSE_RECORDS:
        if (
            (
                record["version"] == PREPARATION
                and (
                    job.limits.smoke_updates
                    or job.limits.formal_updates
                    or job.assets.get("preparation_only") is not True
                )
            )
            or json_digest(job.assets["branch_course"]) != record["target_course_sha256"]
            or source.get("model_online_updates") != record["source_model_progress_updates"]
        ):
            raise ValueError("课程准备/分配必须绑定明确目标与模型进度；准备只允许零额度")
        paths = RuntimePaths.from_assets(job.assets)
        source_run = paths.read(record["source_run"]["path"])
        original = source_run["config"]
        current = job.as_run_record()
        if record["version"] == CONTINUED_COURSE and (
            current["assets"]["original_online_limit"]
            != original["assets"]["original_online_limit"]
        ):
            raise ValueError("课程接续不能改变累计授权上限")
        stair_continuation = (
            record["version"] in (PREPARATION, CONTINUED_COURSE) and "reward_transition" in record
        )
        downhill = record.get("downhill_transition")
        if downhill is not None:
            target = current["assets"]["branch_course"]
            previous = source["motion_course_state"]
            axis = "downhill020"
            full_matrix = current["curriculum"]["version"] == "motion050_full_matrix_branch_v8"
            v7 = (
                full_matrix
                or current["curriculum"]["version"] == "motion050_runout_downhill_matrix_branch_v7"
            )
            v6 = (
                current["curriculum"]["version"]
                == "motion050_progressive_downhill_matrix_branch_v6"
            )
            expected_transition = {
                "source_reward_sha256": json_digest(original["reward"]),
                "target_reward_sha256": json_digest(current["reward"]),
                "geometry_sha256": json_digest(current["assets"].get("motion_downhill_scene")),
            }
            dr_level = previous["general_DR_frontier"]
            if v7:
                expected_transition["version"] = (
                    FULL_MATRIX_TRANSITION if full_matrix else RUNOUT_TRANSITION
                )
            if v6:
                expected_transition["dr_transition"] = {
                    "version": "motion_downhill_moderate_shared_DR_v1",
                    "from_amplitudes": previous["configuration"]["DR_amplitudes"],
                    "from_level": dr_level,
                    "to_amplitudes": [0.25, 0.50],
                    "to_level": 1,
                }
                dr_level = 1
            if (
                record["version"]
                not in (PREPARATION, ALLOCATED_COURSE if full_matrix else CONTINUED_COURSE)
                or stair_continuation
                or record.get("preserve_course")
                or original["curriculum"]["version"]
                != (
                    "motion050_progressive_downhill_matrix_branch_v6"
                    if v7
                    else "motion040_relay_brake_drop_level_branch_v3"
                )
                or current["curriculum"]["version"]
                not in (
                    "motion040_relay_brake_drop_level_downhill_branch_v4",
                    "motion050_contact_downhill_matrix_branch_v5",
                    "motion050_progressive_downhill_matrix_branch_v6",
                    "motion050_runout_downhill_matrix_branch_v7",
                    "motion050_full_matrix_branch_v8",
                )
                or original["reward"]["version"]
                != (
                    "motion050_progressive_downhill_matrix_reward_v6"
                    if v7
                    else "motion_flat_relay_brake_drop_level_v3"
                )
                or current["reward"]["version"]
                != {
                    "motion040_relay_brake_drop_level_downhill_branch_v4": "motion_flat_relay_brake_drop_level_downhill_v4",
                    "motion050_contact_downhill_matrix_branch_v5": "motion050_contact_downhill_matrix_reward_v5",
                    "motion050_progressive_downhill_matrix_branch_v6": "motion050_progressive_downhill_matrix_reward_v6",
                    "motion050_runout_downhill_matrix_branch_v7": "motion050_runout_downhill_matrix_reward_v7",
                    "motion050_full_matrix_branch_v8": "motion050_full_matrix_reward_v8",
                }.get(current["curriculum"]["version"])
                or downhill != expected_transition
                or target["initial_levels"]
                != {**dict.fromkeys(target["targets"], 0), **previous["levels"], axis: 0}
                or target["initial_DR_level"] != dr_level
                or (v6 and target["DR_amplitudes"] != [0.25, 0.50])
                or (
                    v7
                    and (
                        target["DR_amplitudes"] != [0.25, 0.50]
                        or previous["configuration"]["DR_amplitudes"] != [0.25, 0.50]
                        or dr_level != 1
                        or original["assets"].get("motion_downhill_scene")
                        != current["assets"].get("motion_downhill_scene")
                        or any(
                            original["runtime"][k] != current["runtime"][k]
                            for k in ("envs", "steps_per_env")
                        )
                    )
                )
                or previous["version"] != original["curriculum"]["version"]
                or any(
                    original["assets"]["motion_unified_level"][key]
                    != current["assets"]["motion_unified_level"][key]
                    for key in ("receive", "drop", "solver", "physical_evidence")
                )
            ):
                raise ValueError(
                    "Motion downhill must explicitly bind its source, geometry and course transition"
                )
        preserve_course = record.get("preserve_course") is True
        m09_mode = record.get("m09_transition", {}).get("version")
        m09 = m09_mode == M09_TRANSITION
        m09_grade = m09_mode in M09_GRADE_REPAIRS
        if m09:
            _check_m09_source(
                record["m09_transition"], original, current, source["motion_course_state"]
            )
        if preserve_course and (
            record["version"]
            not in (PREPARATION, CONTINUED_COURSE, *((ALLOCATED_COURSE,) if m09_grade else ()))
            or stair_continuation
            or (not m09_grade and original["curriculum"] != current["curriculum"])
            or source.get("motion_course_state", {}).get("configuration")
            != (original["assets"]["branch_course"] if m09_grade else job.assets["branch_course"])
            or any(
                original["runtime"][k] != current["runtime"][k] for k in ("envs", "steps_per_env")
            )
        ):
            raise ValueError("保留课程进度必须使用同课程、奖励与采样布局的完整接续")
        reselection = record.get("selected_checkpoint_inventory") is not None
        if (
            preserve_course
            or reselection
            or downhill is not None
            or m09
            or record["version"] == TRANSFERRED_MOTION_COURSE
        ) and (
            (
                reselection
                and not stair_continuation
                and not record.get("downhill_reward_transition")
            )
            or not source_run.get("logical_run_id")
            or source.get("logical_run_id") != source_run["logical_run_id"]
            or Path(paths.resolve(source.get("run_identity", ""))).resolve()
            != loaded.path.parent.parent
            or source.get("counters", {}).get("new_run_updates")
            != record["selected"]["model_local_update"]
        ):
            raise ValueError("完整接续的实际逻辑run或模型进度不同")
        for key in ("model", "observation", "action", "control", "reward", "ppo"):
            if key == "reward" and m09:
                continue
            if key == "reward" and downhill is not None:
                expected = copy.deepcopy(original["reward"])
                expected["version"] = current["reward"]["version"]
                expected["fields"]["downhill"] = current["reward"]["fields"]["downhill"]
                if v7:
                    expected["fields"]["outcome_scoring"] = current["reward"]["fields"][
                        "outcome_scoring"
                    ]
                if current["reward"] != expected:
                    raise ValueError(
                        "Motion downhill changed reward fields outside its explicit transition"
                    )
                continue
            if (
                key == "reward"
                and record["version"] in (PREPARATION, TRANSFERRED_MOTION_COURSE)
                and current["curriculum"]["version"]
                in (
                    "motion040_relay_receive_branch_v2",
                    "motion040_relay_brake_drop_level_branch_v3",
                )
            ):
                expected = copy.deepcopy(original["reward"])
                expected["fields"].pop("stair", None)
                if current["curriculum"]["version"] == "motion040_relay_brake_drop_level_branch_v3":
                    expected["version"] = "motion_flat_relay_brake_drop_level_v3"
                    if "unified_level" not in current["reward"]["fields"]:
                        raise ValueError(
                            "Motion v3 transfer requires explicit unified_level reward"
                        )
                    expected["fields"]["unified_level"] = current["reward"]["fields"][
                        "unified_level"
                    ]
                else:
                    expected["version"] = "motion_flat_relay_receive_v2"
                if current["reward"] != expected:
                    raise ValueError("Motion relay transfer may only add receive-specific shaping")
                continue
            if key == "reward" and (
                record["version"] == ALLOCATED_STAIR_COURSE or stair_continuation
            ):
                transition = record["reward_transition"]
                expected = copy.deepcopy(original["reward"])
                expected["version"] = transition["target_version"]
                expected["fields"]["stair"] = current["reward"]["fields"]["stair"]
                if (
                    json_digest(original["reward"]) != transition["source_sha256"]
                    or json_digest(current["reward"]) != transition["target_sha256"]
                    or expected != current["reward"]
                    or not job.assets.get("stair_scene")
                    or (
                        stair_continuation
                        and (
                            original["reward"]["fields"].get("stair", {}).get("version")
                            != transition.get("source_version")
                            or transition.get("source_version") is None
                            or original["reward"]["version"] != transition["source_version"]
                            or transition["source_version"] == transition["target_version"]
                            or expected["fields"]["stair"].get("version")
                            != transition["target_version"]
                            or original["assets"].get("stair_scene") != job.assets["stair_scene"]
                        )
                    )
                ):
                    raise ValueError("显式Stair奖励接续身份或允许差异不一致")
                continue
            if key == "reward" and record.get("downhill_reward_transition"):
                expected = copy.deepcopy(original["reward"])
                downhill_fields = current["reward"].get("fields", {}).get("downhill")
                if not isinstance(downhill_fields, dict) or (
                    downhill_fields.get("version")
                    != "motion_downhill_bidirectional_runout_catch_v5"
                ):
                    raise ValueError(
                        "Motion downhill reward transition requires v5 downhill reward"
                    )
                expected["fields"]["downhill"] = downhill_fields
                if expected != current["reward"]:
                    raise ValueError("Motion downhill reward transition may only update downhill")
                continue
            if json_digest(original[key]) != json_digest(current[key]):
                raise ValueError("课程准备不得改变来源合同: " + key)
        for key in (
            "runtime_template_sha256",
            "output_contract_sha256",
            "delayed_execution",
            "motor_limits",
            "wheel_contact_dr",
            "terrain_scene",
            "source_policy_retention",
            "source_anchor_identity",
            "center_definition_canonical_json_sha256",
            "center",
            "wheel_identification_sha256",
            "motion_execution_optimization",
            "framework_dependency",
            *(
                ("frozen_source_root", "frozen_bundle", "modal_basis", "stair_scene")
                if stair_continuation or preserve_course or downhill is not None or m09
                else ()
            ),
        ):
            if original["assets"].get(key) != job.assets.get(key):
                raise ValueError("课程准备不得改变来源执行或保护: " + key)
    if (
        job.initialization.mode != "full"
        or loaded.sha256 != record["selected"]["sha256"]
        or source.get("online_updates_including_smoke") != record["source_model_online_updates"]
        or source.get("update") != record["selected"]["model_local_update"]
        or job.assets["historical_online_updates"]
        != record["authorization_spent_updates"]
        + record.get("prior_smoke_updates", 0)
        + record.get("prior_formal_updates", 0)
        or job.assets.get("new_independent_authorization")
        is not bool(record.get("new_authorization"))
        or source.get("warmup_updates_done") != job.ppo.critic_warmup_updates
    ):
        raise ValueError("选中完整模型不符合新分支初始化声明")
    extension = job.assets.get("output_contract_extension")
    if extension is None:
        if (
            job.assets["output_contract_sha256"]
            != record["selection_record"]["output_contract_sha256"]
            or job.assets.get("support_center_policy_binding")
            != record["selection_record"]["source_center_binding"]
            or json_digest(source.get("output_contract"))
            != json_digest(read_json(job.assets["output_contract"]))
        ):
            raise ValueError("选中完整模型不符合新分支初始化声明：输出合同与来源不一致")
    elif record["version"] not in (ALLOCATED, ALLOCATED_TRAINING):
        raise ValueError("准备配置不能隐式更换输出合同")
    for name in ("actor", "critic", "optimizer", "std", "training_rng", "source_anchor_actor"):
        if name not in source:
            raise ValueError("分支来源缺少完整训练状态: " + name)
    if set(source["optimizer"]) != {"version", "actor", "critic"}:
        raise ValueError("分支来源必须包含两个Adam的完整状态")
    return record


def _check_m09_source(transition, original, current, previous):
    """Bind new curriculum and scoring while carrying the original plant and learner."""
    old_course, new_course = (c["assets"]["branch_course"] for c in (original, current))
    scene = "motion_full_matrix_scene"
    expected = {
        "version": M09_TRANSITION,
        "source_course_sha256": json_digest(old_course),
        "target_course_sha256": json_digest(new_course),
        "source_reward_sha256": json_digest(original["reward"]),
        "target_reward_sha256": json_digest(current["reward"]),
        "source_scene_sha256": json_digest(original["assets"][scene]),
        "target_scene_sha256": json_digest(current["assets"][scene]),
    }
    expected_reward = copy.deepcopy(original["reward"])
    expected_reward["fields"]["outcome_scoring"] = current["reward"]["fields"]["outcome_scoring"]
    expected_course = copy.deepcopy(old_course)
    for key in ("version", "confirmation_execution_sha256", "basis"):
        expected_course[key] = new_course[key]
    expected_course["targets"]["drop_catch"] = new_course["targets"]["drop_catch"]
    expected_course["initial_levels"] = {**previous["levels"], "drop_catch": 0}
    retained_assets = (
        "motion_unified_level",
        "prefix_onnx",
        "prefix_sha256",
        "prefix_output_contract",
        "prefix_output_contract_sha256",
        "motion_model_property_reset",
        "motion_execution_optimization",
        "wheel_contact_dr",
        "terrain_scene",
    )
    if (
        expected != transition
        or old_course["version"] != "motion050_core_maneuver_branch_v10"
        or new_course["version"] != _M09_COURSE
        or previous["configuration"] != old_course
        or expected_course != new_course
        or expected_reward != current["reward"]
        or any(original["assets"].get(k) != current["assets"].get(k) for k in retained_assets)
        or any(
            original["runtime"][k] != current["runtime"][k]
            for k in ("envs", "steps_per_env", "seed", "device", "headless")
        )
    ):
        raise ValueError("M09 may only change the receiver course, scoring and declared grid")


def require_allocated(job):
    """One immutable allocation plan; actual consumption remains in run Budget."""
    record = read_branch(job.assets)
    if record is None:
        return None
    from .motion_actor_admission import VERSIONS as ACTOR_GRANTS
    from .motion_actor_admission import require_allocation

    if record["version"] in ACTOR_GRANTS:
        return require_allocation(job)
    if record["version"] == PREPARATION:
        raise ValueError("课程准备不是训练分配；必须先完成旧attempt结算和显式接续")
    training = (
        record["version"] in (ALLOCATED_TRAINING, *TRAINING_COURSE_RECORDS)
        and record.get("budget_status") == "MOTION_TRAINING"
    )
    if not training and (
        record["version"] != ALLOCATED or record.get("budget_status") != "BOUNDED_SMOKE"
    ):
        raise ValueError("Motion/Spin共同余额尚未分配；本配方仅供CPU准备，不可提交训练")
    paths = RuntimePaths.from_assets(job.assets)
    alloc_ref = record["allocation"]
    if file_sha256(paths.resolve(alloc_ref["path"])) != alloc_ref["sha256"]:
        raise ValueError("共同额度分配身份改变")
    plan = paths.read(alloc_ref["path"])
    entries = plan["allocations"]
    full_matrix = record.get("downhill_transition", {}).get("version") == FULL_MATRIX_TRANSITION
    if not full_matrix and record.get("prior_formal_updates", 0):
        raise ValueError("Only the explicit Motion matrix replacement consumes earlier formal rows")
    charged = 0
    if full_matrix and len(plan.get("prior_consumed_runs", [])) != 1:
        raise ValueError("Full Motion replacement must settle its one v7 predecessor allocation")
    for previous in plan.get("prior_consumed_runs", []):
        for key in ("state", "budget", "run") if full_matrix else ("state", "budget"):
            ref = previous[key]
            if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
                raise ValueError("前置smoke实际消耗身份改变")
        state = paths.read(previous["state"]["path"])
        budget = paths.read(previous["budget"]["path"])
        used = sum(budget["used"].values())
        if (
            state["status"] not in ("FAILED", "STOPPED_BOUNDED", "COMPLETED")
            or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
            or used != state["updates_used"]
        ):
            raise ValueError("前置smoke尚未准确结算")
        if full_matrix:
            previous_run = paths.read(previous["run"]["path"])
            old = previous_run["config"]
            donor = read_branch(old["assets"])
            terminal = Path(paths.resolve(previous["run"]["path"])).parent
            if (
                terminal == Path(paths.resolve(record["source_run"]["path"])).parent
                or any(
                    Path(paths.resolve(previous[k]["path"])).parent != terminal
                    for k in ("state", "budget")
                )
                or previous_run["run_id"] != state["run_id"]
                or old["curriculum"]["version"] != "motion050_runout_downhill_matrix_branch_v7"
                or donor.get("source_run") != record["source_run"]
                or old["assets"]["historical_online_updates"]
                != record["authorization_spent_updates"]
                or old["assets"].get("new_independent_authorization")
                or budget["limits"] != {"smoke": 0, "formal": record["shared_remaining_updates"]}
                or budget["used"]["smoke"] != 0
                or not 0 <= used <= record["shared_remaining_updates"]
                or sum(a["updates"] for a in budget["attempts"].values()) != used
            ):
                raise ValueError(
                    "Full Motion successor must charge the real settled v7 under the old grant"
                )
        charged += used
    if charged != record.get("prior_smoke_updates", 0) + record.get("prior_formal_updates", 0):
        raise ValueError("前置smoke消耗不能退款或漏计")
    available = record["shared_remaining_updates"] - charged
    grant_ref = record.get("new_authorization")
    m09_mode = record.get("m09_transition", {}).get("version")
    m09_grade = m09_mode in M09_GRADE_REPAIRS
    if grant_ref:
        if not training or file_sha256(paths.resolve(grant_ref["path"])) != grant_ref["sha256"]:
            raise ValueError("独立新授权身份不同")
        grant = paths.read(grant_ref["path"])
        if (
            grant.get("status") != "APPROVED"
            or grant.get("run_id") != job.name
            or grant.get("branch") != record["branch"]
            or type(grant.get("updates")) is not int
            or grant["updates"] <= 0
            or grant.get("preserved_consumption") != record["authorization_spent_updates"] + charged
            or (
                (full_matrix or m09_grade)
                and grant.get("retired_remaining_updates") != record["retired_remaining_updates"]
            )
            or job.assets.get("new_independent_authorization") is not True
        ):
            raise ValueError("独立新授权、来源或历史消耗不一致")
        available = grant["updates"]
    for retired in plan.get("retired_unstarted_runs", []):
        for key in ("state", "budget"):
            ref = retired[key]
            if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
                raise ValueError("未启动失败额度结算身份改变")
        state = paths.read(retired["state"]["path"])
        budget = paths.read(retired["budget"]["path"])
        if (
            state["status"] != "FAILED"
            or state["updates_used"] != 0
            or state["samples_used"] != 0
            or any(
                a.get("status") == "RUNNING" or a.get("updates", 0) != 0
                for a in budget["attempts"].values()
            )
            or any(budget["used"].values())
            or any(e["run_id"] == state["run_id"] for e in entries)
        ):
            raise ValueError("只能结转零已完成更新且全部attempt已结算的失败分配")
    if (
        plan.get("version") != "selected_branch_shared_allocations_v1"
        or plan["settlement_sha256"] != record["settlement"]["sha256"]
        or plan["already_consumed_updates"] != record["authorization_spent_updates"] + charged
        or plan["remaining_before_allocation"] != available
        or len({e["run_id"] for e in entries}) != len(entries)
        or any(
            type(e["smoke_updates"]) is not int
            or not 0 <= e["smoke_updates"] <= 128
            or type(e["formal_updates"]) is not int
            or e["formal_updates"] < 0
            or e["smoke_updates"] + e["formal_updates"] <= 0
            or (not training and e["formal_updates"] != 0)
            for e in entries
        )
        or sum(e["smoke_updates"] + e["formal_updates"] for e in entries) > available
    ):
        raise ValueError("共同smoke额度分配不合法")
    matches = [e for e in entries if e["run_id"] == job.name and e["branch"] == record["branch"]]
    if len(matches) != 1:
        raise ValueError("配方没有唯一smoke分配")
    entry = matches[0]
    if record.get("downhill_transition", {}).get("version") in (
        RUNOUT_TRANSITION,
        FULL_MATRIX_TRANSITION,
    ) and (
        len(entries) != 1
        or entry["smoke_updates"] != 0
        or entry["formal_updates"] != available
        or job.limits.chain_wall_s is not None
        or job.limits.sample_limit is not None
        or bool(record.get("new_authorization")) != full_matrix
        or not Path(entry.get("run_path", "")).is_absolute()
        or Path(entry["run_path"]).name != job.name
    ):
        raise ValueError("Motion v7 must allocate the original remaining balance to one run")
    if full_matrix and (
        available != 10000
        or job.assets["original_online_limit"] != plan["already_consumed_updates"] + 10000
        or not job.notifications.enabled
    ):
        raise ValueError("The full Motion matrix needs one independent notified 10000-update grant")
    if record["version"] == TRANSFERRED_MOTION_COURSE:
        from .motion_relay_transfer import check_motion_replacement

        donor = Path(paths.resolve(record["paired_credit"]["run"]["path"])).resolve().parent
        if (
            plan.get("paired_run") != str(donor)
            or plan.get("policy") != "motion"
            or plan.get("stair_credit_transferred") is not False
        ):
            raise ValueError("Motion transfer must consume one canonical policy allocation")
        check_motion_replacement(
            paths, donor, Path(paths.resolve(alloc_ref["path"])).resolve(), plan
        )
    if record["version"] == TRANSFERRED_MOTION_COURSE and (
        len(entries) != 1
        or not Path(entry.get("run_path", "")).is_absolute()
        or Path(entry["run_path"]).name != job.name
        or not job.notifications.enabled
        or job.limits.chain_wall_s is not None
        or job.limits.sample_limit is not None
        or job.limits.smoke_updates != 0
        or job.limits.formal_updates != available
        or job.assets["original_online_limit"] != record["adopted_grant_updates"]
    ):
        raise ValueError("Transferred Motion credit is bound to one notified and unrefreshed run")
    if "material_failure" in record:
        _require_material_restart(job, record, paths, entries, entry, available)
    if "m09_transition" in record and (
        len(entries) != 1
        or entry["smoke_updates"] != 0
        or entry["formal_updates"] != available
        or job.limits.chain_wall_s is not None
        or job.limits.sample_limit is not None
        or not Path(entry.get("run_path", "")).is_absolute()
        or Path(entry["run_path"]).name != job.name
    ):
        raise ValueError("M09 is bound to one unrefreshed formal budget")
    if m09_grade or record.get("m09_transition", {}).get("version") == M09_CONTINUATION:
        _require_m09_continuation(job, record, paths, entry, grade_repair=m09_grade)
    if m09_mode == M09_SHARED_GRADE:
        _require_m09_zero_update_replacement(record, paths, plan, entry)
    if (
        job.limits.smoke_updates != entry["smoke_updates"]
        or job.limits.formal_updates != entry["formal_updates"]
        or job.assets.get("preparation_only") is not False
        or entry["source_sha256"] != job.initialization.sha256
        or entry["output_contract_sha256"] != job.assets["output_contract_sha256"]
        or entry["execution_sha256"] != job.assets["branch_course"]["confirmation_execution_sha256"]
    ):
        raise ValueError("正式配方与有界分配不一致")
    return entry


def _require_m09_continuation(job, record, paths, entry, *, grade_repair):
    source_run = Path(paths.resolve(record["source_run"]["path"])).resolve().parent
    old = paths.read(record["source_run"]["path"])["config"]
    current = job.as_run_record()
    run = Path(entry["run_path"]).resolve()
    new_run_fields = {
        "name",
        "config_path",
        "config_sha256",
        "source_root",
        "initialization",
        "limits",
        "assets",
    }
    lineage_assets = {"branch_initialization", "source_release", "historical_online_updates"}
    if grade_repair:
        new_run_fields.add("curriculum")
        lineage_assets |= {
            _MATRIX_SCENE,
            "branch_course",
            "motion_relay_gpu_sharing",
            "new_independent_authorization",
            "original_online_limit",
            "source_online_updates",
        }
        _require_m09_grade_repair(job, record, paths, old, current, entry)
    if (
        old["curriculum"]["version"] != _M09_COURSE
        or run == source_run
        or run.parent != source_run.parent
        or job.initialization.mode != "full"
        or job.initialization.sha256 != record["selected"]["sha256"]
        or paths.resolve(job.initialization.checkpoint) != record["selected"]["path"]
        or {k: v for k, v in old.items() if k not in new_run_fields}
        != {k: v for k, v in current.items() if k not in new_run_fields}
        or {k: v for k, v in old["assets"].items() if k not in lineage_assets}
        != {k: v for k, v in current["assets"].items() if k not in lineage_assets}
        or current["limits"] != {**old["limits"], "formal_updates": entry["formal_updates"]}
        or job.assets["historical_online_updates"] != record["authorization_spent_updates"]
    ):
        raise ValueError("M09 same-course continuation must preserve the full execution contract")


def _require_m09_grade_repair(job, record, paths, old, current, entry):
    old_scene = old["assets"][_MATRIX_SCENE]
    new_scene = current["assets"][_MATRIX_SCENE]
    course = current["assets"]["branch_course"]
    execution = course["confirmation_execution_sha256"]
    expected_course = {**old["assets"]["branch_course"], "confirmation_execution_sha256": execution}
    sharing = current["assets"].get("motion_relay_gpu_sharing", {})
    if {k: v for k, v in sharing.items() if k != "approved_stair_runs"} != {
        k: v
        for k, v in old["assets"].get("motion_relay_gpu_sharing", {}).items()
        if k != "approved_stair_runs"
    }:
        raise ValueError("Motion grade repair keeps the same GPU sharing policy")
    for peer in sharing.get("approved_stair_runs", []):
        root = Path(paths.resolve(peer["path"]))
        spec = root / "run.json"
        if (
            not root.is_absolute()
            or peer["session"] not in sharing["excluded_sessions"]
            or file_sha256(spec) != peer["run_sha256"]
        ):
            raise ValueError("Motion shared Stair run is not explicitly identified")
        stair = paths.read(spec)["config"]
        if (
            (stair["task"], stair["backend"], stair["algorithm"]) != ("stair", "isaac", "ppo")
            or stair["assets"].get("stair_firmware_runtime", {}).get("paired")
            or stair["notifications"]["target"] != peer["session"]
        ):
            raise ValueError("Motion shared GPU exception requires independent Stair PPO")
    ref = record["m09_transition"]["probe"]
    if file_sha256(paths.resolve(ref["path"])) != ref["sha256"]:
        raise ValueError("Motion grade repair native probe SHA differs")
    probe = paths.read(ref["path"])
    shared = record["m09_transition"]["version"] == M09_SHARED_GRADE
    collider = "shared_plane_v1" if shared else "native_box_v1"
    scene_version = (
        "motion050_regular_grade_compact_shared_plane_v1"
        if shared
        else "motion050_regular_grade_compact_native_box_v1"
    )
    if (
        old_scene["version"] != "motion050_regular_grade_compact_grid_v1"
        or new_scene
        != {
            **old_scene,
            "version": scene_version,
            "grade_impact_iterations": [128, 8],
            "regular_grade_collider": collider,
        }
        or course != expected_course
        or current["curriculum"] != {**old["curriculum"], "stages": [expected_course]}
        or json_digest(expected_course) != record["target_course_sha256"]
        or not record.get("new_authorization")
        or job.assets.get("new_independent_authorization") is not True
        or job.assets["source_online_updates"] != record["source_model_online_updates"]
        or job.assets["original_online_limit"]
        != record["authorization_spent_updates"] + entry["formal_updates"]
        or job.storage.checkpoint_every_updates != 100
        or not job.notifications.enabled
        or job.notifications.when != "terminal"
        or probe["version"] != "motion_m09_native_grade_recontact_v1"
        or probe["source_sha256"] != record["selected"]["sha256"]
        or probe["source_fault_sha256"] != record["m09_transition"]["fault"]["sha256"]
        or probe["scene_sha256"] != json_digest(new_scene)
        or probe["ppo_updates"] != 0
        or probe["impact_native_ticks"] < 480
        or probe["parking_native_ticks"] < 2000
        or probe["solver_iterations"] != [128, 8]
        or probe["regular_grade_collider"] != collider
        or probe["impact_rows"] < 24
        or probe["parking_complete_rows"] != probe["impact_rows"]
        or probe["reference_fault_rows"] < 1
        or probe["repaired_fault_rows"] != 0
        or probe["parking_fault_rows"] != 0
        or not -0.005 <= probe["minimum_geometry_gap_m"] <= 0
        or (
            shared
            and (
                probe["startup_envs"] != job.runtime.envs
                or probe["startup_policy_steps"] < job.runtime.steps_per_env
                or probe["startup_fault"] is not None
                or probe["startup_invalid_count"] != 0
                or not 0 < probe["startup_slope_rows"] <= job.runtime.envs
                or probe["startup_loaded_slope_rows"] != probe["startup_slope_rows"]
                or not -0.005 <= probe["startup_min_geometry_gap_m"] <= 0
            )
        )
    ):
        raise ValueError(
            "Motion grade repair requires the scoped native collider and zero-PPO evidence"
        )


def _require_m09_zero_update_replacement(record, paths, plan, entry):
    """Carry the single user's grant forward from the failed slab startup."""
    from .motion_relay_transfer import checked_record

    transition = record["m09_transition"]
    previous = transition["zero_update_startup"]
    run, state, budget = (checked_record(paths, previous[k]) for k in ("run", "state", "budget"))
    root = Path(paths.resolve(previous["run"]["path"])).resolve().parent
    source = run["config"]
    earlier = read_branch(source["assets"])
    allocation = checked_record(paths, earlier["allocation"])
    old_grant = checked_record(paths, earlier["new_authorization"])
    grant = checked_record(paths, record["new_authorization"])
    earlier_entry = {
        **entry,
        "run_id": root.name,
        "run_path": str(root),
        "execution_sha256": source["assets"]["branch_course"]["confirmation_execution_sha256"],
    }
    if (
        any(
            Path(paths.resolve(previous[k]["path"])).resolve() != root / f"{k}.json"
            for k in ("run", "state", "budget")
        )
        or root.name != run["run_id"]
        or run["run_id"] != state["run_id"]
        or source["name"] != root.name
        or root.parent != Path(entry["run_path"]).resolve().parent
        or earlier["branch"] != record["branch"]
        or earlier["m09_transition"]["version"] != M09_GRADE_REPAIR
        or earlier["selected"] != record["selected"]
        or earlier["observed_budget"] != record["observed_budget"]
        or source["assets"][_MATRIX_SCENE]["regular_grade_collider"] != "native_box_v1"
        or state["status"] != "FAILED"
        or state.get("latest_model") is not None
        or state.get("actor_parameters_changed") is not False
        or budget["limits"] != {"smoke": 0, "formal": entry["formal_updates"]}
        or not budget["authorized"]
        or not budget["attempts"]
        or any(
            a["status"] != "FAILED" or a["finished_unix_s"] is None
            for a in budget["attempts"].values()
        )
        or allocation["allocations"] != [earlier_entry]
        or grant
        != {**old_grant, "run_id": entry["run_id"], "replaces_grant": earlier["new_authorization"]}
        or plan.get("retired_unstarted_runs") != [{k: previous[k] for k in ("state", "budget")}]
    ):
        raise ValueError("Motion shared grade must replace the same settled zero-update grant")


def _require_material_restart(job, record, paths, entries, entry, available):
    from native_stand.experiments.config import job_from_record

    from .motion_actor_admission import WARM_START, read_admission

    original = job_from_record(paths.read(record["source_run"]["path"])["config"])
    admission = read_admission(original)
    old, current = original.as_run_record(), job.as_run_record()
    allowed_assets = {
        "wide_actor_admission",
        "branch_initialization",
        "source_release",
        "historical_online_updates",
    }
    if (
        admission["version"] != WARM_START
        or Path(paths.resolve(admission["run_path"])).resolve()
        != Path(paths.resolve(record["source_run"]["path"])).resolve().parent
        or any(
            old[k] != current[k]
            for k in (
                "task",
                "backend",
                "algorithm",
                "model",
                "observation",
                "action",
                "control",
                "reward",
                "curriculum",
                "evaluation",
                "ppo",
                "runtime",
                "diagnostics",
            )
        )
        or {k: v for k, v in old["assets"].items() if k not in allowed_assets}
        != {k: v for k, v in current["assets"].items() if k not in allowed_assets}
        or old["storage"]
        != {k: v for k, v in current["storage"].items() if k != "background_checkpoints"}
        or "wide_actor_admission" in job.assets
        or job.initialization.mode != "full"
        or len(entries) != 1
        or not Path(entry.get("run_path", "")).is_absolute()
        or Path(entry["run_path"]).name != job.name
        or Path(entry["run_path"]).resolve() == Path(admission["run_path"]).resolve()
        or entry["smoke_updates"] != 0
        or entry["formal_updates"] != available
        or job.limits.chain_wall_s is not None
        or job.limits.sample_limit is not None
        or not job.notifications.enabled
        or job.notifications.when != "terminal"
    ):
        raise ValueError("Motion material restart must keep the original v10 contract and credit")
