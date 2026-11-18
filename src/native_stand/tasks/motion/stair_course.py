"""Single Actor stair curriculum; reuse SplitCourse's accounting and progression."""

from __future__ import annotations

from .split_course import STAIR_QUALIFIED_VERSION as QUALIFIED_VERSION
from .split_course import STAIR_VERSION as VERSION
from .split_course import SplitCourse

RISES = (0.06, 0.10, 0.14, 0.18, 0.20)
QUALIFIED_RISES = (0.02, 0.04, *RISES)


def configuration(execution_sha256, version=VERSION):
    from .split_course import DR_PROGRESSION

    if version not in (VERSION, QUALIFIED_VERSION):
        raise ValueError("Unknown stair course version")
    phased = version == QUALIFIED_VERSION
    rises = QUALIFIED_RISES if phased else RISES
    targets = dict(
        stair020=[[2.0, 0.0, 0.4] for _ in rises],
        stair_approach_cruise=[[2.0, 0.0, 0.4]],
        stair_approach_stand=[[0.0, 0.0, 0.4]],
    )
    shares = (
        dict(stair020=44.0, stair_approach_cruise=8.0, stair_approach_stand=4.0)
        if phased
        else dict(stair020=44.0, stair_approach_cruise=6.0, stair_approach_stand=3.0)
    )
    for axis, vx, yaw in (
        ("turn_fp", 2, 0.5),
        ("turn_fn", 2, -0.5),
        ("turn_bp", -2, 0.5),
        ("turn_bn", -2, -0.5),
    ):
        targets[axis] = [
            [v * (1 if vx > 0 else -1), w * (1 if yaw > 0 else -1), 0.34]
            for v, yaws in (
                (2, (0.5, 0.65, 0.8, 1)),
                (2.5, (0.5, 0.65, 0.8)),
                (3, (0.5, 0.65, 0.8)),
                (3.6, (0.5, 0.65, 0.75)),
            )
            for w in yaws
        ]
        shares[axis] = 1.0 if phased else 1.5
    rough = ("steep_waves_H1", "cobblestones_H1", "broken_rubble_H1", "pitted_road_H1")
    for family in rough:
        targets["rough_" + family] = [
            [v, 0, 0.34] for v in (0.15, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 3.6)
        ]
        shares["rough_" + family] = 0.50 if phased else 0.75
    for cm in (20, 24, 28, 32, 36, 40):
        for name, speed in (("stand", 0), ("forward", 0.25), ("backward", -0.25)):
            axis = f"height_{cm}_{name}"
            targets[axis] = [[speed, 0, cm / 100]]
            # >=9 rows/cohort at4096: two complete31s episodes can cover16
            # ended episodes in the normal100-update window, without extra eval.
            shares[axis] = 8 / 18
    result = dict(
        version=version,
        branch="motion",
        initial_DR_level=1,
        DR_amplitudes=[0.25, 0.5, 0.75, 1.0],
        DR_enabled=True,
        confirmations=2,
        regression_confirmations=3,
        regression_pass_fraction=0.35,
        minimum_ended=16,
        minimum_complete_fraction=0.9,
        task_pass_fraction=0.7,
        review_every_updates=100,
        command_program_version="motion48_height020_rate_limited_schedule_v3",
        teacher_prefix_fraction=0.0,
        old_confirmations_are_history=True,
        rough_terrain="FOUR_STATIC_H1",
        symmetry="flat standing and straight only; banking and stairs may be asymmetric",
        height_range_m=[0.2, 0.4],
        height_020_decoder="EXPLICIT_BC_LOADED_CENTER",
        evidence="normal ended on-policy episodes only; no independent certificate",
        source_retention_scope="unchanged qualified .34 nominal [zero,+3.6,-3.6] bank; no stair/rough/DR pullback",
        fractions=dict(clean=0.05, combined=0.05, modal=0.05, anchors=0.15, focus=0.70),
        anchors=dict(
            forward=[3.6, 0, 0.34],
            backward=[-3.6, 0, 0.34],
            low_forward=[0.25, 0, 0.34],
            low_backward=[-0.25, 0, 0.34],
            medium_forward=[1, 0, 0.34],
            medium_backward=[-1, 0, 0.34],
            yaw_positive=[0, 2, 0.34],
            yaw_negative=[0, -2, 0.34],
        ),
        targets=targets,
        initial_levels={k: 0 for k in targets},
        focus_weights={k: v / 70 for k, v in shares.items()},
        straight_limit_mps=3.6,
        pure_spin_limit_rad_s=2.0,
        minimum_signed_yaw_gain=0.75,
        retention_gate=dict(
            nominal_pass=0.95, nominal_complete=0.95, DR_pass=0.5, DR_complete=0.85
        ),
        DR_progression=DR_PROGRESSION,
        confirmation_execution_sha256=execution_sha256,
        terrain_by_axis={**{"rough_" + f: f for f in rough}, "stair020": "stair020"},
        stair_rises_m=list(rises),
        stair_target_speed_mps=2.0,
        stair_DR="nominal until full20cm accepted twice; then shared independent strength",
    )
    if phased:
        result["stair_approach_timing"] = dict(
            version="motion_stair_fast_approach_v1",
            height_ramp_s=0.50,
            speed_ramp_s=0.75,
            brake_start_s=4.25,
            brake_ramp_s=1.0,
            brake_jitter_s=0.35,
        )
        result["stair_foundation_promotion"] = dict(
            max_target_rise_m=0.06,
            nominal_anchors=["clean_standing", "anchor_forward_-1", "anchor_backward_-1"],
        )
    return result


class StairCourse(SplitCourse):
    def __init__(self, version=VERSION):
        super().__init__(version)

    def rise(self, state):
        return state["configuration"]["stair_rises_m"][state["levels"]["stair020"]]

    def initial_state(self, configuration, previous=None):
        result = super().initial_state(configuration, previous)
        result["stair_nominal_mastered"] = False
        if self.VERSION == QUALIFIED_VERSION and previous and previous.get("version") == VERSION:
            old = previous["configuration"]
            for axis, target in configuration["targets"].items():
                if axis != "stair020" and old["targets"].get(axis) == target:
                    result["levels"][axis] = previous["levels"][axis]
            if old["DR_amplitudes"] == configuration["DR_amplitudes"]:
                frontier = previous["general_DR_frontier"]
                result.update(
                    general_DR_frontier=frontier,
                    standing_DR_frontier=frontier,
                    dq_level=frontier,
                    DR_levels={family: frontier for family in result["DR_levels"]},
                )
            self._rebind_confirmations(result, envs=None)
        return result

    def task_rows(self, state, envs):
        rows = super().task_rows(state, envs)
        if not state.get("stair_nominal_mastered", False):
            for row in rows:
                if row["axis"] == "stair020":
                    row.update(profile=-1, amplitude=0.0, dq_amplitude=0.0)
        return rows

    def _conditions(self, state, envs):
        from native_stand.artifacts.io import json_digest

        result = super()._conditions(state, envs)
        condition = result["stair020"]["conditions"]
        condition["stair_rise_m"] = self.rise(state)
        condition["stair_DR_unlocked"] = state.get("stair_nominal_mastered", False)
        if self.VERSION == QUALIFIED_VERSION:
            config = state["configuration"]
            condition["stair_foundation_promotion"] = config["stair_foundation_promotion"]
            for axis in ("stair020", "stair_approach_cruise", "stair_approach_stand"):
                entry = result[axis]
                entry["conditions"]["stair_approach_timing"] = config["stair_approach_timing"]
                entry["sha256"] = json_digest(entry["conditions"])
        else:
            result["stair020"]["sha256"] = json_digest(condition)
        return result

    def stage_config(self, stage, envs, *, state, families=()):
        result = super().stage_config(stage, envs, state=state, families=families)
        level = state["levels"]["stair020"]
        result.update(
            stair_level=level,
            stair_rise_m=self.rise(state),
            stair_nominal_mastered=state.get("stair_nominal_mastered", False),
        )
        if self.VERSION == QUALIFIED_VERSION:
            result["stair_approach_timing"] = state["configuration"]["stair_approach_timing"]
        return result

    def promotion_allowed(self, axis, state, retention, base_rows):
        cfg = state["configuration"]
        foundation = cfg.get("stair_foundation_promotion")
        if (
            self.VERSION == QUALIFIED_VERSION
            and axis == "stair020"
            and self.rise(state) < foundation["max_target_rise_m"]
        ):
            by_name = {r["purpose"]: r for r in base_rows if r["profile"] < 0}
            limits = cfg["retention_gate"]
            return all(
                (row := by_name.get(name)) is not None
                and row["ended_episodes"] >= cfg["minimum_ended"]
                and row["pass_fraction"] >= limits["nominal_pass"]
                and row["completed_episodes"] / row["ended_episodes"] >= limits["nominal_complete"]
                for name in foundation["nominal_anchors"]
            )
        return super().promotion_allowed(axis, state, retention, base_rows)

    def advance(self, state, report, update, *, envs, families=()):
        result, decision = super().advance(state, report, update, envs=envs, families=families)
        if (
            self.VERSION == QUALIFIED_VERSION
            and self.rise(result) < 0.20
            and result["stair_nominal_mastered"]
        ):
            result["stair_nominal_mastered"] = False
            self._rebind_confirmations(result, envs=envs)
            result["assessment_keys"] = self.stage_config(result["stage"], envs, state=result)[
                "cohort_keys"
            ]
        if (
            self.rise(state) == 0.20
            and state["streaks"]["stair020"] >= 1
            and state["confirmation_conditions"]["stair020"]
            == self._conditions(state, envs)["stair020"]
            and decision["decisions"]["stair020"]["passed"]
            and not decision["decisions"]["stair020"].get("promotion_blocked", False)
            and not decision["DR_promoted"]
            and not result.get("stair_nominal_mastered", False)
        ):
            result["stair_nominal_mastered"] = True
            result["stage"] = (
                state["stage"] + 1 if self.VERSION == QUALIFIED_VERSION else result["stage"] + 1
            )
            result["stage_started_update"] = update
            result["streaks"]["stair020"] = 0
            self._rebind_confirmations(result, envs=envs)
            result["assessment_keys"] = self.stage_config(result["stage"], envs, state=result)[
                "cohort_keys"
            ]
            decision.update(state_revision_changed=True, stair_DR_unlocked=True)
        decision.update(
            stair_rise_m=self.rise(result),
            full20cm_accepted=result.get("stair_nominal_mastered", False),
        )
        return result, decision
