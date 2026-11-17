"""Pure paired Teacher fidelity and incumbent selection; no IO or execution."""

from __future__ import annotations

import numpy as np

RANK = ("core_task", "core_retention", "new_task", "new_retention")


def compare(student, teacher, groups, relative):
    """Require identical episodes/plant readback, then apply predeclared gates."""
    if set(student) != set(teacher) or set(student) != set(groups):
        raise ValueError("Paired replication scenarios are incomplete")
    rows = []
    counts = dict.fromkeys(RANK, 0)
    counts.update(conditions=len(groups), teacher_qualified=0, task_passes=0, retention_passes=0)
    for scenario, group in groups.items():
        s, t = student[scenario], teacher[scenario]
        checks = dict(
            teacher_qualified=bool(t.get("teacher_eligible", False))
            and t.get("full_episode_dual_support_fraction", 0) > 0.6,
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
                    "events",
                    "turn_fidelity",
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
        counts["teacher_qualified"] += checks["teacher_qualified"]
        counts["task_passes"] += checks["task"]
        counts["retention_passes"] += passed
        counts[group + "_task"] += checks["task"]
        counts[group + "_retention"] += passed
        rows.append(
            dict(
                scenario=scenario,
                group=group,
                checks=checks,
                pass_retention=passed,
                student=s,
                teacher=t,
            )
        )
    return dict(
        counts=counts,
        score=[counts[k] for k in RANK],
        rows=rows,
        all_passed=counts["retention_passes"] == counts["conditions"],
    )


def choose(incumbent, candidate):
    """No newly lost core task; lexicographic rank; ties keep incumbent."""
    previous = {r["scenario"]: r for r in incumbent["rows"]}
    core_loss = any(
        r["group"] == "core"
        and previous[r["scenario"]]["checks"]["task"]
        and not r["checks"]["task"]
        for r in candidate["rows"]
    )
    replace = (
        not core_loss
        and candidate["counts"]["teacher_qualified"] == candidate["counts"]["conditions"]
        and candidate["score"] > incumbent["score"]
    )
    return dict(
        replaced=replace,
        core_task_loss=core_loss,
        candidate_score=candidate["score"],
        incumbent_score=incumbent["score"],
        final_used=False,
    )
