"""Retain original candidate machinery; require real20cm in the Motion objective."""

from . import split_candidates

VERSION = split_candidates.VERSION
configuration = split_candidates.configuration
validate_configuration = split_candidates.validate_configuration
empty_index = split_candidates.empty_index
consider = split_candidates.consider
comparison_context = split_candidates.comparison_context


def summarize(review, *, DR_level, comparison_sha256):
    result = split_candidates.summarize(
        review, DR_level=DR_level, comparison_sha256=comparison_sha256
    )
    rows = [r for r in review["rows"] if r["axis"] == "stair020" and r["slot_count"] > 0]
    covered = bool(rows) and all(
        r.get("full20cm") is True
        and r["ended_episodes"] >= 16
        and r.get("full_stair_pass_fraction") is not None
        for r in rows
    )
    qualified = covered and all(
        r["full_stair_pass_fraction"] >= 0.7
        and r["completed_episodes"] / r["ended_episodes"] >= 0.9
        for r in rows
    )
    result["eligible_by_objective"]["motion"] &= qualified
    result["task_passed_by_objective"]["motion"] &= qualified
    evidence = result["objective_evidence"]["motion"]
    evidence.update(
        covered=evidence["covered"] and covered,
        physical_candidate_eligible=result["eligible_by_objective"]["motion"],
        training_task_passed=result["task_passed_by_objective"]["motion"],
        full20cm_required=True,
        full20cm_passed=qualified,
    )
    evidence["status"] = (
        "UNKNOWN"
        if not evidence["covered"]
        else ("TASK_PASS" if evidence["training_task_passed"] else "TASK_GAP")
    )
    if not qualified:
        reason = dict(
            reason="task_insufficient" if covered else "coverage_insufficient",
            metric="full20cm_onpolicy",
            actual=False if covered else None,
            minimum=True,
            status="BELOW_THRESHOLD" if covered else "UNKNOWN",
        )
        evidence["reasons"].append(reason)
        evidence["unpassed_targets"].extend(
            dict(
                key=r["key"],
                full20cm=r.get("full20cm"),
                pass_fraction=r.get("full_stair_pass_fraction"),
                ended_episodes=r["ended_episodes"],
                completed_episodes=r["completed_episodes"],
            )
            for r in rows
        )
        result["reasons"].append(dict(objective="motion", **reason))
    result["eligible"] = any(result["eligible_by_objective"].values())
    if result["eligible"]:
        result["reason"] = (
            "covered_branch_fixed_review"
            if all(result["task_passed_by_objective"].values())
            else "covered_objective_candidates_with_separate_task_status"
        )
    else:
        result["reason"] = next(
            (
                name
                for name in ("coverage_insufficient", "quality_insufficient", "task_insufficient")
                if any(r["reason"] == name for r in result["reasons"])
            ),
            "no_eligible_objective",
        )
    return result
