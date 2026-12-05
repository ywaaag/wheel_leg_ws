"""Every level uses a real 20 cm riser; progress comes from ended training episodes."""

from . import firmware_relay, handoff_hold, motion_receive, phase2
from .continuous_support import (
    BODY_LOAD_FIELDS,
    EDGE_CATCH_FIELDS,
    IMPACT_TIMING_FIELDS,
    ROLLING_FINISH_FIELDS,
    SHORT_TREAD_STOP_FIELDS,
)
from .continuous_support import FIELDS as CONTINUOUS_FIELDS
from .spec import (
    ATOMIC_COURSE,
    ATOMIC_FAST_COURSE,
    ATOMIC_ROLLING_COURSE,
    COURSE,
    EDGE_CATCH_COURSE,
    MOTION_RECEIVE_COURSE,
    MOTION_RECEIVE_DENSE_COURSE,
    MOTION_RECEIVE_EARLY_COURSE,
    MOTION_RECEIVE_HOLD_COURSE,
    MOTION_RECEIVE_QUICK_TUCK_COURSE,
    MOTION_RECEIVE_SETTLE_COURSE,
    MOTION_RECEIVE_SYM_COURSE,
    NEW_COURSE,
    RECENTER_COURSE,
    ROLLING_FORWARD_BOUNDS_MPS,
    SHORT_TREAD_STOP_COURSE,
    STOP_FORWARD_BOUNDS_MPS,
    TREAD_COURSE,
)

# Distance is a reset distribution, never an Actor column or a scheduled brake.
LEVELS = (
    ("tuck_lift", (1.65, 2.45), 0.0, 0.55),
    ("crossed", (2.25, 3.65), 0.0, 0.55),
    ("stood", (3.00, 4.60), 0.25, 0.70),
)
FIELDS = ("ended", "impact", "tuck_lift", "crossed", "stood", "impact_speed_sum_mps")
TREAD_FIELDS = (
    *FIELDS,
    "dual_tread_touch",
    "dual_tread_held",
    "sum_peak_dual_tread_s",
    "both_shortened",
    "both_swung_back",
    "both_lifted",
)
TREAD_LEVELS = (
    ("dual_tread_held", (1.65, 2.45), 0.0, 0.55),
    ("stood", (1.65, 2.45), 0.0, 0.55),
    ("stood", (2.25, 4.60), 0.25, 0.70),
)
RECENTER_FIELDS = (
    *TREAD_FIELDS,
    "underbody_held",
    "speed_at_200ms_count",
    "speed_at_200ms_entry_sum_mps",
    "speed_at_200ms_sum_mps",
    "first_cross_time_sum_s",
    "riser_impulse_sum_Ns",
    "stand_peak_sum_s",
)
RECENTER_LEVELS = (
    ("underbody_held", (1.65, 2.45), 0.0, 0.55),
    ("stood", (1.65, 2.45), 0.0, 0.55),
    ("stood", (2.25, 4.60), 0.25, 0.70),
)
NEW_LEVELS = (
    ("stood", (1.65, 2.45), 0.0, 0.75),
    ("quick_stood", (1.65, 2.45), 0.0, 0.70),
    ("quick_stood", (1.65, 2.85), 0.25, 0.70),
)
SHORT_TREAD_STOP_LEVELS = (
    ("stood", (0.70, 2.55), 0.0, 0.75),
    ("stood_in_050m", (0.70, 2.55), 0.10, 0.70),
    ("stood_in_050m", (0.70, 2.65), 0.25, 0.70),
)
ROLLING_COURSES = (ATOMIC_ROLLING_COURSE, EDGE_CATCH_COURSE)
PURE_SUPPORT_COURSES = (MOTION_RECEIVE_SETTLE_COURSE, MOTION_RECEIVE_HOLD_COURSE)
QUICK_TUCK_COURSES = (MOTION_RECEIVE_QUICK_TUCK_COURSE, *PURE_SUPPORT_COURSES)
RECEIVE_EARLY_COURSES = (MOTION_RECEIVE_EARLY_COURSE, *QUICK_TUCK_COURSES)
RECEIVE_SYMMETRIC_COURSES = (MOTION_RECEIVE_SYM_COURSE, *RECEIVE_EARLY_COURSES)
RECEIVE_TRAINING_COURSES = (MOTION_RECEIVE_DENSE_COURSE, *RECEIVE_SYMMETRIC_COURSES)
MOTION_RECEIVE_COURSES = (MOTION_RECEIVE_COURSE, *RECEIVE_TRAINING_COURSES)
EDGE_CATCH_COURSES = (EDGE_CATCH_COURSE, SHORT_TREAD_STOP_COURSE, *MOTION_RECEIVE_COURSES)
IMPACT_TIMED_COURSES = (ATOMIC_FAST_COURSE, ATOMIC_ROLLING_COURSE, *EDGE_CATCH_COURSES)
ATOMIC_COURSES = (ATOMIC_COURSE, *IMPACT_TIMED_COURSES)
ATOMIC_TIMED_FIELDS = (*TREAD_FIELDS, *CONTINUOUS_FIELDS, *BODY_LOAD_FIELDS, *IMPACT_TIMING_FIELDS)
ROLLING_FIELDS = (*ATOMIC_TIMED_FIELDS, *ROLLING_FINISH_FIELDS)
SHORT_TREAD_STOP_ALL_FIELDS = (*ATOMIC_TIMED_FIELDS, *EDGE_CATCH_FIELDS, *SHORT_TREAD_STOP_FIELDS)
RECEIVE_FIELDS = (*ATOMIC_TIMED_FIELDS, *EDGE_CATCH_FIELDS, *motion_receive.FIELDS)
DENSE_RECEIVE_FIELDS = (*RECEIVE_FIELDS, *motion_receive.DENSE_FIELDS)
PURE_SUPPORT_FIELDS = (
    *DENSE_RECEIVE_FIELDS,
    *motion_receive.EARLY_FIELDS,
    *motion_receive.landing_settle.FIELDS,
)
PHASE2_FIELDS = (
    *FIELDS,
    *(f"{bucket}_{name}" for bucket in phase2.SPEED_KEYS for name in phase2.BUCKET_FIELDS),
    *(f"{group}_{suffix}" for group in phase2.RETURN_GROUPS for suffix in ("count", "return_sum")),
    *phase2.HIST_FIELDS,
)

COURSES = {
    phase2.COURSE: (phase2.LEVELS, PHASE2_FIELDS),
    COURSE: (LEVELS, FIELDS),
    TREAD_COURSE: (TREAD_LEVELS, TREAD_FIELDS),
    RECENTER_COURSE: (RECENTER_LEVELS, RECENTER_FIELDS),
    NEW_COURSE: (NEW_LEVELS, (*TREAD_FIELDS, *CONTINUOUS_FIELDS)),
    ATOMIC_COURSE: (NEW_LEVELS, (*TREAD_FIELDS, *CONTINUOUS_FIELDS, *BODY_LOAD_FIELDS)),
    ATOMIC_FAST_COURSE: (NEW_LEVELS, ATOMIC_TIMED_FIELDS),
    ATOMIC_ROLLING_COURSE: (NEW_LEVELS, ROLLING_FIELDS),
    EDGE_CATCH_COURSE: (NEW_LEVELS, (*ROLLING_FIELDS, *EDGE_CATCH_FIELDS)),
    SHORT_TREAD_STOP_COURSE: (SHORT_TREAD_STOP_LEVELS, SHORT_TREAD_STOP_ALL_FIELDS),
    MOTION_RECEIVE_COURSE: (
        motion_receive.LEVELS,
        RECEIVE_FIELDS,
    ),
    MOTION_RECEIVE_DENSE_COURSE: (
        motion_receive.DENSE_LEVELS,
        DENSE_RECEIVE_FIELDS,
    ),
    MOTION_RECEIVE_SYM_COURSE: (
        motion_receive.SYM_LEVELS,
        DENSE_RECEIVE_FIELDS,
    ),
    MOTION_RECEIVE_EARLY_COURSE: (
        motion_receive.LEVELS,
        (*DENSE_RECEIVE_FIELDS, *motion_receive.EARLY_FIELDS),
    ),
    MOTION_RECEIVE_QUICK_TUCK_COURSE: (
        motion_receive.LEVELS,
        (*DENSE_RECEIVE_FIELDS, *motion_receive.EARLY_FIELDS),
    ),
    MOTION_RECEIVE_SETTLE_COURSE: (
        motion_receive.LEVELS,
        PURE_SUPPORT_FIELDS,
    ),
    MOTION_RECEIVE_HOLD_COURSE: (
        motion_receive.LEVELS,
        (*PURE_SUPPORT_FIELDS, *handoff_hold.FIELDS),
    ),
    firmware_relay.COURSE: (
        tuple(
            (s.gate, s.spawn_edge_distance_m, s.max_dr_strength, s.minimum_fraction)
            for s in firmware_relay.STAGES
        ),
        firmware_relay.FIELDS,
    ),
}
REVIEW_EVERY = 50
MINIMUM_IMPACTS = 64
CONFIRMATIONS = 2


class Course:
    def __init__(self, version=COURSE):
        self.version = version
        self.levels, self.fields = COURSES[version]
        self.level = 0
        self.confirmed = False
        self.streak = 0
        self.window = [[0] * len(self.fields) for _ in self.levels]
        self.window_start = 1
        self.receive_options = {
            "symmetric": version in RECEIVE_SYMMETRIC_COURSES,
            "early": version in RECEIVE_EARLY_COURSES,
            "quick_tuck": version in QUICK_TUCK_COURSES,
            "settle": version in PURE_SUPPORT_COURSES,
            "hold": version == MOTION_RECEIVE_HOLD_COURSE,
        }
        self.receive_histograms = self._new_receive_histograms()
        self.startup_rows = [] if self.version in RECEIVE_TRAINING_COURSES else None

    def _new_receive_histograms(self):
        if self.version in MOTION_RECEIVE_COURSES:
            return [motion_receive.empty_histograms(**self.receive_options) for _ in self.levels]
        return None

    def startup_review(self):
        return motion_receive.startup_review(
            self.startup_rows,
            warmup_updates=(
                motion_receive.landing_settle.CRITIC_ONLY_UPDATES
                if self.receive_options["settle"]
                else motion_receive.WARMUP_UPDATES
            ),
        )

    def review_startup(self, update, metrics, row):
        if self.startup_rows is None or update > motion_receive.ACTOR_GATE_UPDATE:
            return None
        if update != len(self.startup_rows) + 1:
            raise ValueError("Dense Stair startup update is not consecutive")
        self.startup_rows.append(motion_receive.startup_row(metrics, row))
        return self.startup_review()

    def record(self, rows, *, histograms=None):
        if self.version == firmware_relay.COURSE:
            rows = tuple(rows)
            for row in rows:
                self._validate_firmware_row(dict(zip(self.fields, row, strict=True)))
        for target, row in zip(self.window, rows, strict=True):
            for i, value in enumerate(row):
                target[i] += value
        if self.receive_histograms is not None:
            for target, bins in zip(self.receive_histograms, histograms, strict=True):
                for counts, latest in zip(target, bins, strict=True):
                    for i, value in enumerate(latest):
                        counts[i] += value

    def review(self, update):
        if update % REVIEW_EVERY or (
            self.version == firmware_relay.COURSE and update < self.window_start
        ):
            return None
        level = self.level
        gate, bounds, dr_strength, threshold = self.levels[level]
        results = [dict(zip(self.fields, row, strict=True)) for row in self.window]
        row = results[level]
        touches = int(row["impact"])
        # No approach speed threshold and no behavior penalty for low-speed impact.
        # Coverage is checked separately so a rare trivially qualifying hit cannot advance the course.
        fraction = row[gate] / touches if touches else None
        coverage = touches / row["ended"] if row["ended"] else None
        enough = touches >= MINIMUM_IMPACTS and coverage is not None and coverage >= 0.50
        receive_summary = None
        if self.version in MOTION_RECEIVE_COURSES:
            dense = self.version in RECEIVE_TRAINING_COURSES
            histograms = self.receive_histograms[level]
            motion_receive.validate_histograms(row, histograms, **self.receive_options)
            receive_summary = motion_receive.window_summary(
                row, histograms, dense=dense, **self.receive_options
            )
            buckets = receive_summary["impact_buckets_mps"].values()
            enough &= all(b["impacts"] >= motion_receive.MIN_IMPACTS_PER_BUCKET for b in buckets)
            rate_key = "ready_rate" if gate == "stood" else gate + "_rate"
            safe = all(
                b["impacts"]
                and b["crossed_rate"] >= motion_receive.MIN_CLEARED
                and b.get("physical_guard_rate", b.get("attitude_guard_rate"))
                <= motion_receive.MAX_PROTECTED
                and b[rate_key] >= threshold
                for b in buckets
            )
            decision = (
                "PASSED"
                if enough and safe and fraction >= threshold
                else "FAILED"
                if enough
                else "UNKNOWN"
            )
        elif self.version == phase2.COURSE:
            report = phase2_summary(row)
            enough &= report["covered"]
            decision = (
                "PASSED"
                if enough and phase2_passes(level, report)
                else "FAILED"
                if enough
                else "UNKNOWN"
            )
        elif self.version == firmware_relay.COURSE:
            decision = self._validate_firmware_row(row, level=level)
            coverage = (
                touches / (row["ended"] - row["flat_ended"])
                if row["ended"] > row["flat_ended"]
                else None
            )
        else:
            decision = (
                "PASSED" if enough and fraction >= threshold else "FAILED" if enough else "UNKNOWN"
            )
        passed = decision == "PASSED"
        self.streak = self.streak + 1 if passed else 0
        if self.streak >= CONFIRMATIONS:
            if level == len(self.levels) - 1:
                self.confirmed = True
            else:
                self.level += 1
            self.streak = 0
        review = {
            "version": self.version,
            "kind": "训练窗口",
            "from_update": self.window_start,
            "through_update": update,
            "course_level": level,
            "next_level": self.level,
            "distance_bounds_m": list(bounds),
            "max_DR_strength": dr_strength,
            "gate": gate,
            "counted_after_impact_fraction": fraction,
            "impact_fraction": coverage,
            "threshold": threshold,
            "decision": decision,
            "target_confirmed_in_training": self.confirmed,
            "rows": results,
        }
        if self.version == phase2.COURSE:
            review["phase2a_summary"] = report
        if self.version == SHORT_TREAD_STOP_COURSE:
            review["short_tread_summary"] = self._short_tread_summary(row)
        if receive_summary is not None:
            review["motion_receive_summary"] = receive_summary
            review["motion_receive_histograms"] = self.receive_histograms
        self.window_start = update + 1
        self.window = [[0] * len(self.fields) for _ in self.levels]
        self.receive_histograms = self._new_receive_histograms()
        return review

    @staticmethod
    def _short_tread_summary(row):
        def ratio(num, den):
            return num / den if den else None

        impacts = row["impact"]
        stands = row["stood"]
        buckets = {}
        for label, prefix in (
            ("1.2-1.6", "speed_12_16"),
            ("1.6-1.9", "speed_16_19"),
            ("1.9-2.2", "speed_19_22"),
        ):
            n = row[f"{prefix}_impact"]
            buckets[label] = {
                "impacts": n,
                "crossed_rate": ratio(row[f"{prefix}_crossed"], n),
                "stood_rate": ratio(row[f"{prefix}_stood"], n),
                "in_050m_rate": ratio(row[f"{prefix}_in_050m"], n),
            }
        return {
            "impact_speed_mean_mps": ratio(row["impact_speed_sum_mps"], impacts),
            "impact_speed_buckets_mps": buckets,
            "attitude_guard_rate": ratio(row["attitude_guard_triggered"], impacts),
            "wheel_clear_to_main_load_mean_s": ratio(
                row["wheel_clear_to_main_load_sum_s"], row["wheel_clear_to_main_load_count"]
            ),
            "stand_whole_front_rel_edge_mean_m": ratio(
                row["stand_whole_front_rel_edge_sum_m"], stands
            ),
            "post_clear_front_advance_mean_m": ratio(
                row["post_clear_front_advance_sum_m"], row["post_clear_front_advance_count"]
            ),
            "stood_in_050m_rate": ratio(row["stood_in_050m"], impacts),
            "impact_to_stand_within_1s_rate": ratio(row["impact_to_stand_within_1s"], impacts),
            "stand_forward_speed_mean_mps": ratio(row["stand_forward_speed_sum_mps"], stands),
            "handoff_delay_mean_s": ratio(row["handoff_delay_sum_s"], row["handoff_delay_count"]),
        }

    @staticmethod
    def _validate_firmware_row(row, *, level=0):
        if any(type(value) is not int for value in row.values()) or not (
            0
            <= row["motion_return_and_raise"]
            <= row["matched_adoption"]
            <= row["matched_detection"]
            <= row["impact"]
        ):
            raise ValueError("Stair firmware relay event ordering differs")
        return firmware_relay.review(
            level,
            ended=row["ended"],
            first_impacts=row["impact"],
            returned_and_raised=row["motion_return_and_raise"],
            complete_relays=row["complete_relay"],
            unsafe=row["unsafe_end"],
            flat_ended=row["flat_ended"],
            flat_false_detections=row["flat_false_detection"],
        )

    def state_dict(self):
        return {
            "version": self.version,
            "level": self.level,
            "confirmed": self.confirmed,
            "streak": self.streak,
            "window": [row.copy() for row in self.window],
            "window_start": self.window_start,
            **(
                {
                    "receive_histograms": [
                        [bins.copy() for bins in h] for h in self.receive_histograms
                    ]
                }
                if self.receive_histograms is not None
                else {}
            ),
            **(
                {"startup_rows": [row.copy() for row in self.startup_rows]}
                if self.startup_rows is not None
                else {}
            ),
        }

    def restore(self, state):
        import math

        level, streak = state["level"], state["streak"]
        rows = state["window"]
        if (
            state.get("version") != self.version
            or type(level) is not int
            or not 0 <= level < len(self.levels)
            or type(streak) is not int
            or not 0 <= streak < CONFIRMATIONS
            or type(state["window_start"]) is not int
            or state["window_start"] <= 0
            or type(state["confirmed"]) is not bool
            or (state["confirmed"] and level != len(self.levels) - 1)
            or len(rows) != len(self.levels)
            or any(
                len(row) != len(self.fields)
                or any(not math.isfinite(n) for n in row)
                or any(n < 0 for n in row[:5])
                or any(int(n) != n for n in row[:5])
                or row[1] > row[0]
                or row[2] > row[1]
                or row[3] > row[1]
                or row[4] > row[3]
                for row in rows
            )
        ):
            raise ValueError("Stair checkpoint course state differs or is invalid")
        if self.version == firmware_relay.COURSE:
            for row in rows:
                self._validate_firmware_row(dict(zip(self.fields, row, strict=True)))
        if self.version == phase2.COURSE:
            for row in rows:
                validate_phase2_counts(dict(zip(self.fields, row, strict=True)))
        for row in (
            rows
            if self.version in (TREAD_COURSE, RECENTER_COURSE, NEW_COURSE, *ATOMIC_COURSES)
            else ()
        ):
            # The independent 150 ms historical tread counter is retained.
            # v10 can confirm the receiving pose before that counter matures.
            stand_limit = row[6] if self.receive_options["early"] else row[7]
            if (
                any(n < 0 for n in row[6:12])
                or any(int(row[i]) != row[i] for i in (6, 7, 9, 10, 11))
                or not 0 <= row[4] <= stand_limit <= row[6] <= row[3]
                or not 0 <= row[7] <= row[6]
                or any(row[i] > row[1] for i in (9, 10, 11))
            ):
                raise ValueError("Stair tread transfer counts are inconsistent")
        if self.version == RECENTER_COURSE:
            for row in rows:
                if (
                    not row[4] <= row[12] <= row[7]
                    or not 0 <= row[13] <= row[1]
                    or any(int(row[i]) != row[i] for i in (12, 13))
                    or any(n < 0 for n in row[16:])
                ):
                    raise ValueError("Stair wheel recenter counts are inconsistent")
        if self.version in (NEW_COURSE, *ATOMIC_COURSES):
            for row in rows:
                parsed = dict(zip(self.fields, row, strict=True))
                for k in CONTINUOUS_FIELDS:
                    if parsed[k] < 0 or (
                        not k.endswith(("_s", "_rad")) and int(parsed[k]) != parsed[k]
                    ):
                        raise ValueError("Invalid Stair continuity statistic: " + k)
                if not (
                    0 <= parsed["quick_stood"] <= parsed["edge_to_stand_count"] <= parsed["stood"]
                    and 0
                    <= parsed["edge_to_load_count"]
                    <= parsed["edge_transfer"]
                    <= parsed["crossed"]
                    and parsed["underbody_support"] <= parsed["edge_transfer"]
                    and parsed["safety_ended"] <= parsed["impact"]
                ):
                    raise ValueError("New Stair continuity count hierarchy differs")
                if self.version in ATOMIC_COURSES and not (
                    0 <= parsed["body_load_held"] <= parsed["edge_transfer"]
                    and int(parsed["body_load_held"]) == parsed["body_load_held"]
                    and parsed["edge_to_body_load_sum_s"] >= 0
                ):
                    raise ValueError("Atomic Stair actual body-support statistic differs")
                if self.version in IMPACT_TIMED_COURSES:
                    for key in IMPACT_TIMING_FIELDS:
                        n = parsed[key]
                        if n < 0 or (not key.endswith("_s") and n != int(n)):
                            raise ValueError("Invalid Stair impact timing statistic: " + key)
                    if not (
                        parsed["impact_to_stand_within_1s"]
                        <= parsed["impact_to_stand_count"]
                        == parsed["stood"]
                        <= (
                            parsed["crossed"]
                            if self.version in MOTION_RECEIVE_COURSES
                            else parsed["whole_clear_count"]
                        )
                        and parsed["whole_clear_count"] <= parsed["crossed"]
                        and parsed["supported_clear_count"] <= parsed["whole_clear_count"]
                        and parsed["impact_to_stance_entry_sum_s"]
                        <= parsed["impact_to_stand_sum_s"]
                    ):
                        raise ValueError("Stair impact timing count hierarchy differs")
                if self.version in ROLLING_COURSES:
                    moving, stands = parsed["stood_moving_forward"], parsed["stood"]
                    low, high = ROLLING_FORWARD_BOUNDS_MPS
                    if not (
                        0 <= moving <= stands
                        and moving == int(moving)
                        and (low - 1e-5) * stands
                        <= parsed["stance_forward_speed_sum_mps"]
                        <= (high + 1e-5) * stands
                    ):
                        raise ValueError("Stair rolling stance statistic differs")
                if self.version in EDGE_CATCH_COURSES:
                    for key in EDGE_CATCH_FIELDS:
                        n = parsed[key]
                        if n < 0 or (not key.endswith(("_s", "_Ns")) and n != int(n)):
                            raise ValueError("Invalid Stair tread load statistic: " + key)
                    main, aux = parsed["main_tread_load_held"], parsed["aux_tread_load_held"]
                    first_m, first_a = (
                        parsed["main_tread_load_first"],
                        parsed["aux_tread_load_first"],
                    )
                    ties = parsed["simultaneous_tread_load"]
                    if not (
                        main <= parsed["impact_to_wheel_clear_count"] <= parsed["impact"]
                        and aux <= parsed["impact"]
                        and first_m + ties <= main
                        and first_a + ties <= aux
                        and max(main, aux) <= first_m + first_a + ties <= parsed["impact"]
                    ):
                        raise ValueError("Stair tread load count hierarchy differs")
                if self.version == SHORT_TREAD_STOP_COURSE:
                    stands = parsed["stood"]
                    low, high = STOP_FORWARD_BOUNDS_MPS
                    for key in SHORT_TREAD_STOP_FIELDS:
                        n = parsed[key]
                        if key in (
                            "stand_forward_speed_sum_mps",
                            "stand_whole_front_rel_edge_sum_m",
                        ):
                            continue
                        if n < 0 or (not key.endswith(("_s", "_m")) and n != int(n)):
                            raise ValueError("Invalid Stair short-tread stop statistic: " + key)
                    if not (
                        0 <= parsed["stood_in_050m"] <= stands
                        and 0 <= parsed["attitude_guard_triggered"] <= parsed["impact"]
                        and 0
                        <= parsed["wheel_clear_to_main_load_count"]
                        <= parsed["main_tread_load_held"]
                        and 0 <= parsed["handoff_delay_count"] <= parsed["impact"]
                        and (low - 1e-5) * stands
                        <= parsed["stand_forward_speed_sum_mps"]
                        <= (high + 1e-5) * stands
                    ):
                        raise ValueError("Stair short-tread stop count hierarchy differs")
                    for prefix in ("speed_12_16", "speed_16_19", "speed_19_22"):
                        if not (
                            0
                            <= parsed[f"{prefix}_in_050m"]
                            <= parsed[f"{prefix}_stood"]
                            <= parsed[f"{prefix}_crossed"]
                            <= parsed[f"{prefix}_impact"]
                            <= parsed["impact"]
                        ):
                            raise ValueError("Stair speed-bucket count hierarchy differs")
        if self.receive_histograms is not None:
            distributions = state["receive_histograms"]
            early = self.receive_options["early"]
            support_key = "underbody_load_50ms" if early else "underbody_load_60ms"
            for row, histograms in zip(rows, distributions, strict=True):
                parsed = dict(zip(self.fields, row, strict=True))
                motion_receive.validate_histograms(parsed, histograms, **self.receive_options)
                if not (
                    0 <= parsed["attitude_guard_triggered"] <= parsed["safety_ended"]
                    and parsed["stood"] <= parsed[support_key] <= parsed["crossed"]
                    and parsed["crossed"] <= parsed["first_adoption_count"] <= parsed["impact"]
                    and 0 <= parsed["first_adoption_out_of_range"] <= parsed["first_adoption_count"]
                    and all(parsed[key] >= 0 for key in motion_receive.FIELDS)
                ):
                    raise ValueError("Stair receive phase counts differ")
                if early:
                    breaks = parsed["post_clear_support_breaks_sum"]
                    if not (
                        parsed["underbody_load_60ms"] <= parsed["underbody_load_50ms"]
                        and parsed[support_key] == int(parsed[support_key])
                        and breaks == int(breaks)
                        and breaks >= 0
                        and parsed["post_clear_support_cost_sum"] >= 0
                    ):
                        raise ValueError("Stair early support counts differ")
                if self.receive_options["settle"] and not (
                    0
                    <= parsed["stood"]
                    <= parsed[support_key]
                    <= parsed["v2_load25_count"]
                    <= parsed["v2_load10_count"]
                    <= parsed["v2_first_support_count"]
                    <= parsed["crossed"]
                    and 0 <= parsed["v2_chassis_guard_count"] <= parsed["safety_ended"]
                    and 0 <= parsed["v2_ready_within_700ms"] <= parsed["stood"]
                    and all(parsed[key] >= 0 for key in motion_receive.landing_settle.FIELDS)
                ):
                    raise ValueError("Stair v2 landing support counts differ")
                if self.receive_options["hold"]:
                    handoff_hold.validate_counts(parsed)
                for _, _, key in motion_receive.SPEED_BUCKETS:
                    hit, clear, guard, ready = (
                        parsed[f"speed_{key}_{name}"] for name in motion_receive.BUCKET_FIELDS
                    )
                    if not (
                        all(n == int(n) for n in (hit, clear, guard, ready))
                        and 0 <= ready <= clear <= hit <= parsed["impact"]
                        and 0
                        <= guard
                        <= min(
                            hit,
                            parsed["attitude_guard_triggered"]
                            + parsed.get("v2_chassis_guard_count", 0)
                            + parsed.get("hold_edge_drop_count", 0),
                        )
                        and ready + guard <= hit
                    ):
                        raise ValueError("Stair receive speed-bucket counts differ")
            self.receive_histograms = [[bins.copy() for bins in h] for h in distributions]
        if self.startup_rows is not None:
            motion_receive.validate_startup_rows(state["startup_rows"])
            self.startup_rows = [row.copy() for row in state["startup_rows"]]
            for row in rows:
                parsed = dict(zip(self.fields, row, strict=True))
                trained = parsed["landing_trained"]
                if not (
                    0 <= parsed["landing_within_1s"] <= trained <= parsed[support_key]
                    and 0 <= parsed["landing_quality_pass"] <= trained
                    and 0 <= parsed["landing_quality_sum"] <= trained
                    and parsed["landing_training_bonus_sum"] >= 0
                ):
                    raise ValueError("Dense Stair landing counts differ")
        self.level, self.streak = level, streak
        self.confirmed = state["confirmed"]
        self.window_start = state["window_start"]
        self.window = [row.copy() for row in rows]


def phase2_summary(row):
    buckets = {}
    for swarm in phase2.SPEED_KEYS:
        values = {k: row[f"{swarm}_{k}"] for k in phase2.BUCKET_FIELDS}
        n = values["impact"]
        buckets[swarm] = dict(
            counts=values,
            **{
                f"{key}_rate": values[key] / n if n else None
                for key in ("crossed", "guard", "stood", "joint_pass", "load10", "load25", "load50")
            },
        )
    hist = {}
    for name, (resolution, bins) in phase2.METRICS.items():
        counts = [row[f"{name}_hist_{i}"] for i in range(bins)]
        n = int(sum(counts))
        percentiles = {}
        for label, frac in (("p50", 0.50), ("p90", 0.90)):
            c = 0
            for i, value in enumerate(counts):
                c += value
                if c >= n * frac and n:
                    percentiles[label] = round(i * resolution, 6)
                    break
            else:
                percentiles[label] = None
        hist[name] = dict(count=n, bin_size=resolution, overflow_count=counts[-1], **percentiles)
    returns = {}
    for group in phase2.RETURN_GROUPS:
        n = int(row[f"{group}_count"])
        returns[group] = dict(count=n, mean_return=row[f"{group}_return_sum"] / n if n else None)
    return dict(
        covered=all(
            b["counts"]["impact"] >= phase2.MIN_BUCKET_HITS
            and all(
                b["counts"][side] >= phase2.MIN_SIDE_HITS for side in ("left", "right", "together")
            )
            for b in buckets.values()
        ),
        buckets=buckets,
        observations=hist,
        returns=returns,
        no_impact=int(row["ended"] - row["impact"]),
        outside_speed_bins=int(
            row["impact"] - sum(b["counts"]["impact"] for b in buckets.values())
        ),
    )


def phase2_passes(level, report):
    crossed, guard, stood, joint = phase2.REVIEW_THRESHOLDS[level]
    return report["covered"] and all(
        b["crossed_rate"] >= crossed
        and b["guard_rate"] <= guard
        and b["stood_rate"] >= stood
        and b["joint_pass_rate"] >= joint
        for b in report["buckets"].values()
    )


def validate_phase2_counts(row):
    import math

    if any(
        not math.isfinite(n) or (not k.endswith("_return_sum") and (n < 0 or int(n) != n))
        for k, n in row.items()
        if k not in FIELDS
    ):
        raise ValueError("Stair 2A course contains invalid counts")
    if (
        sum(row[f"{k}_count"] for k in phase2.RETURN_GROUPS) != row["impact"]
        or sum(row[f"{k}_impact"] for k in phase2.SPEED_KEYS) > row["impact"]
    ):
        raise ValueError("Stair 2A course lost episode accounting")
    for k in phase2.SPEED_KEYS:
        b = {name: row[f"{k}_{name}"] for name in phase2.BUCKET_FIELDS}
        if not (
            0
            <= b["joint_pass"]
            <= b["stood"]
            <= b["load50"]
            <= b["load25"]
            <= b["load10"]
            <= b["crossed"]
            <= b["impact"]
            and b["guard"] <= b["impact"]
            and b["left"] + b["right"] + b["together"] <= b["impact"]
        ):
            raise ValueError("Stair 2A course event ordering differs")


def phase2_smoke_review(report):
    """A lack of comparable finished attempts cannot pass the engineering gate."""
    groups = report["returns"]
    stalled = [groups["blocked"], groups["tucked_only"]]
    crossing = groups["clear_without_hold"]
    comparisons = [
        crossing["mean_return"] - group["mean_return"]
        for group in stalled
        if crossing["count"] and group["count"]
    ]
    enough = crossing["count"] >= 8 and all(group["count"] >= 8 for group in stalled)
    margin = min(comparisons) if comparisons else None
    return dict(
        status=("PASSED" if margin >= phase2.REWARD_MARGIN else "FAILED") if enough else "UNKNOWN",
        passed=enough and margin >= phase2.REWARD_MARGIN,
        worst_group_return_margin=margin,
        minimum_required_margin=phase2.REWARD_MARGIN,
        groups=groups,
    )
