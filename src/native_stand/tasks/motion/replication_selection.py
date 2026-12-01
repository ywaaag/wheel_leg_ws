"""Pure paired Teacher fidelity and incumbent selection; no IO or execution."""

from __future__ import annotations

import numpy as np

RANK = ("core_task", "core_retention", "new_task", "new_retention")


def teacher_qualified(row):
    return (
        bool(row.get("teacher_eligible", False))
        and row.get("full_episode_dual_support_fraction", 0) > 0.6
    )


def route_score(rows, core, mandatory):
    """Select a declared observable router using Teacher-only development evidence."""
    qualified = {name for name, row in rows.items() if teacher_qualified(row)}
    error = sum(
        rows[name].get("vx_MAE_mps", 10) + rows[name].get("yaw_MAE_rad_s", 10) for name in qualified
    )
    return [
        len(qualified & set(mandatory)),
        len(qualified & set(core)),
        len(qualified),
        -round(error, 6),
    ]


def compare(student, teacher, groups, relative):
    """Require identical episodes/plant readback, then apply predeclared gates."""
    if set(student) != set(teacher) or set(student) != set(groups):
        raise ValueError("Paired replication scenarios are incomplete")
    rows = []
    qualified_only = relative.get("acceptance_scope") == "teacher_qualified_only_v1"
    counts = dict.fromkeys(RANK, 0)
    counts.update(conditions=len(groups), teacher_qualified=0, task_passes=0, retention_passes=0)
    for scenario, group in groups.items():
        s, t = student[scenario], teacher[scenario]
        checks = dict(
            teacher_qualified=teacher_qualified(t),
            task=bool(s.get("teacher_eligible", False))
            and s.get("full_episode_dual_support_fraction", 0) > 0.6,
            paired=all(
                s["case"].get(k) == t["case"].get(k)
                for k in (
                    "scenario",
                    "seed",
                    "role",
                    "duration_s",
                    "score_window_s",
                    "commands",
                    "command_interpolation",
                    "events",
                    "turn_fidelity",
                    "transition_checks",
                    "capability",
                    "pure_spin_endpoint_rad_s",
                    "terrain",
                    "execution_stress",
                )
            )
            and "initial_state" in s
            and s["initial_state"] == t.get("initial_state"),
        )
        if "turn_fidelity" in t["case"] or "turn_fidelity" in s["case"]:
            checks["signed_turn"] = bool(
                s.get("turn_fidelity", {}).get("passed", False)
                and t.get("turn_fidelity", {}).get("passed", False)
            )
        if "capability" in t["case"] or "capability" in s["case"]:
            checks["capability"] = bool(
                s.get("capability", {}).get("passed", False)
                and t.get("capability", {}).get("passed", False)
            )
        for field, tolerance in (
            ("vx_MAE_mps", "vx_MAE_additive_mps"),
            ("yaw_MAE_rad_s", "yaw_MAE_additive_rad_s"),
        ):
            checks[field] = field in s and field in t and s[field] <= t[field] + relative[tolerance]
        for field, factor, additive in (
            ("dq_band10_40_RMS_rad_s", "dq_hf_factor", "dq_hf_additive_rad_s"),
            ("dq_full_RMS_rad_s", "dq_full_factor", "dq_full_additive_rad_s"),
        ):
            checks[field] = bool(
                s.get(field) is not None
                and t.get(field) is not None
                and np.all(
                    np.asarray(s[field])
                    <= np.asarray(t[field]) * relative[factor] + relative[additive]
                )
            )
        if t.get("events"):
            se, te = s.get("events", []), t["events"]
            checks["recovery"] = len(se) == len(te) and all(
                a.get("quiet_1s_recovery_s") is not None
                and b.get("quiet_1s_recovery_s") is not None
                and a["quiet_1s_recovery_s"]
                <= b["quiet_1s_recovery_s"] + relative["recovery_delay_additive_s"]
                for a, b in zip(se, te, strict=True)
            )
        passed = all(checks.values())
        required = not qualified_only or checks["teacher_qualified"]
        counts["teacher_qualified"] += checks["teacher_qualified"]
        counts["task_passes"] += checks["task"]
        counts["retention_passes"] += passed
        counts[group + "_task"] += required and checks["task"]
        counts[group + "_retention"] += passed
        rows.append(
            dict(
                scenario=scenario,
                group=group,
                checks=checks,
                pass_retention=passed,
                **(dict(required=required) if qualified_only else {}),
                student=s,
                teacher=t,
            )
        )
    score = [counts[k] for k in RANK]
    scored = [r for r in rows if r.get("required", True)]
    if any("capability" in r["student"]["case"] for r in scored):
        # Give partial physical improvement a deterministic rank without
        # substituting offline loss for any hard capability gate.
        partial = sum(
            sum(r["student"].get("capability", {}).get("checks", {}).values()) for r in scored
        )
        error = sum(
            r["student"].get("vx_MAE_mps", 10) + r["student"].get("yaw_MAE_rad_s", 10)
            for r in scored
        )
        score.extend([partial, -round(error, 6)])
    if qualified_only:
        counts["required_conditions"] = len(scored)
        counts["source_gap_conditions"] = len(rows) - len(scored)
    enough = not qualified_only or len(scored) >= max(
        1, int(np.ceil(len(rows) * relative["minimum_teacher_coverage_fraction"]))
    )
    return dict(
        counts=counts,
        score=score,
        rows=rows,
        all_passed=enough and counts["retention_passes"] == len(scored),
        **(
            dict(acceptance_scope="teacher_qualified_only_v1", coverage_passed=enough)
            if qualified_only
            else {}
        ),
    )


def choose(incumbent, candidate):
    """No newly lost core task; lexicographic rank; ties keep incumbent."""
    previous = {r["scenario"]: r for r in incumbent["rows"]}
    if {r["scenario"]: r.get("required", True) for r in candidate["rows"]} != {
        r["scenario"]: r.get("required", True) for r in incumbent["rows"]
    }:
        raise ValueError("Incumbent and candidate Teacher qualification differs")
    core_loss = any(
        r["group"] == "core"
        and r.get("required", True)
        and (
            previous[r["scenario"]]["checks"]["task"]
            and not r["checks"]["task"]
            or "capability" in r["student"]["case"]
            and previous[r["scenario"]]["pass_retention"]
            and not r["pass_retention"]
        )
        for r in candidate["rows"]
    )
    replace = (
        not core_loss
        and candidate.get("coverage_passed", True)
        and (
            candidate["counts"]["teacher_qualified"] == candidate["counts"]["conditions"]
            or candidate.get("acceptance_scope") == "teacher_qualified_only_v1"
            or any("capability" in r["student"]["case"] for r in candidate["rows"])
        )
        and candidate["score"] > incumbent["score"]
    )
    return dict(
        replaced=replace,
        core_task_loss=core_loss,
        candidate_score=candidate["score"],
        incumbent_score=incumbent["score"],
        final_used=False,
    )
