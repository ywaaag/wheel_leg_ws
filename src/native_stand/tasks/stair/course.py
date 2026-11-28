"""Every level uses a real 20 cm riser; progress comes from ended training episodes."""

from . import firmware_relay
from .continuous_support import (
    BODY_LOAD_FIELDS,
    EDGE_CATCH_FIELDS,
    IMPACT_TIMING_FIELDS,
    ROLLING_FINISH_FIELDS,
)
from .continuous_support import FIELDS as CONTINUOUS_FIELDS
from .spec import (
    ATOMIC_COURSE,
    ATOMIC_FAST_COURSE,
    ATOMIC_ROLLING_COURSE,
    COURSE,
    EDGE_CATCH_COURSE,
    NEW_COURSE,
    RECENTER_COURSE,
    ROLLING_FORWARD_BOUNDS_MPS,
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
ROLLING_COURSES = (ATOMIC_ROLLING_COURSE, EDGE_CATCH_COURSE)
IMPACT_TIMED_COURSES = (ATOMIC_FAST_COURSE, *ROLLING_COURSES)
ATOMIC_COURSES = (ATOMIC_COURSE, *IMPACT_TIMED_COURSES)
ATOMIC_TIMED_FIELDS = (*TREAD_FIELDS, *CONTINUOUS_FIELDS, *BODY_LOAD_FIELDS, *IMPACT_TIMING_FIELDS)
ROLLING_FIELDS = (*ATOMIC_TIMED_FIELDS, *ROLLING_FINISH_FIELDS)
COURSES = {
    COURSE: (LEVELS, FIELDS),
    TREAD_COURSE: (TREAD_LEVELS, TREAD_FIELDS),
    RECENTER_COURSE: (RECENTER_LEVELS, RECENTER_FIELDS),
    NEW_COURSE: (NEW_LEVELS, (*TREAD_FIELDS, *CONTINUOUS_FIELDS)),
    ATOMIC_COURSE: (NEW_LEVELS, (*TREAD_FIELDS, *CONTINUOUS_FIELDS, *BODY_LOAD_FIELDS)),
    ATOMIC_FAST_COURSE: (NEW_LEVELS, ATOMIC_TIMED_FIELDS),
    ATOMIC_ROLLING_COURSE: (NEW_LEVELS, ROLLING_FIELDS),
    EDGE_CATCH_COURSE: (NEW_LEVELS, (*ROLLING_FIELDS, *EDGE_CATCH_FIELDS)),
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

    def record(self, rows):
        if self.version == firmware_relay.COURSE:
            rows = tuple(rows)
            for row in rows:
                self._validate_firmware_row(dict(zip(self.fields, row, strict=True)))
        for target, row in zip(self.window, rows, strict=True):
            for i, value in enumerate(row):
                target[i] += value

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
        if self.version == firmware_relay.COURSE:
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
        self.window_start = update + 1
        self.window = [[0] * len(self.fields) for _ in self.levels]
        return review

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
        for row in (
            rows
            if self.version in (TREAD_COURSE, RECENTER_COURSE, NEW_COURSE, *ATOMIC_COURSES)
            else ()
        ):
            if (
                any(n < 0 for n in row[6:12])
                or any(int(row[i]) != row[i] for i in (6, 7, 9, 10, 11))
                or not 0 <= row[4] <= row[7] <= row[6] <= row[3]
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
                        <= parsed["whole_clear_count"]
                        <= parsed["crossed"]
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
                if self.version == EDGE_CATCH_COURSE:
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
        self.level, self.streak = level, streak
        self.confirmed = state["confirmed"]
        self.window_start = state["window_start"]
        self.window = [row.copy() for row in rows]
