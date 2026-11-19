"""Every level uses a real 20 cm riser; progress comes from ended training episodes."""

from .spec import COURSE

# Distance is a reset distribution, never an Actor column or a scheduled brake.
LEVELS = (
    ("tuck_lift", (1.65, 2.45), 0.0, 0.55),
    ("crossed", (2.25, 3.65), 0.0, 0.55),
    ("stood", (3.00, 4.60), 0.25, 0.70),
)
FIELDS = ("ended", "impact", "tuck_lift", "crossed", "stood", "impact_speed_sum_mps")
REVIEW_EVERY = 50
MINIMUM_IMPACTS = 64
CONFIRMATIONS = 2


class Course:
    def __init__(self):
        self.level = 0
        self.confirmed = False
        self.streak = 0
        self.window = [[0] * len(FIELDS) for _ in LEVELS]
        self.window_start = 1

    def record(self, rows):
        for target, row in zip(self.window, rows, strict=True):
            for i, value in enumerate(row):
                target[i] += value

    def review(self, update):
        if update % REVIEW_EVERY:
            return None
        level = self.level
        gate, bounds, dr_strength, threshold = LEVELS[level]
        results = [dict(zip(FIELDS, row, strict=True)) for row in self.window]
        row = results[level]
        touches = int(row["impact"])
        # No approach speed threshold and no behavior penalty for low-speed impact.
        # Coverage is checked separately so a rare trivially qualifying hit cannot advance the course.
        fraction = row[gate] / touches if touches else None
        coverage = touches / row["ended"] if row["ended"] else None
        enough = touches >= MINIMUM_IMPACTS and coverage is not None and coverage >= 0.50
        passed = enough and fraction is not None and fraction >= threshold
        self.streak = self.streak + 1 if passed else 0
        if self.streak >= CONFIRMATIONS:
            if level == len(LEVELS) - 1:
                self.confirmed = True
            else:
                self.level += 1
            self.streak = 0
        review = {
            "version": COURSE,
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
            "decision": "PASSED" if passed else "FAILED" if enough else "UNKNOWN",
            "target_confirmed_in_training": self.confirmed,
            "rows": results,
        }
        self.window_start = update + 1
        self.window = [[0] * len(FIELDS) for _ in LEVELS]
        return review

    def state_dict(self):
        return {
            "version": COURSE,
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
            state.get("version") != COURSE
            or type(level) is not int
            or not 0 <= level < len(LEVELS)
            or type(streak) is not int
            or not 0 <= streak < CONFIRMATIONS
            or type(state["window_start"]) is not int
            or state["window_start"] <= 0
            or type(state["confirmed"]) is not bool
            or (state["confirmed"] and level != len(LEVELS) - 1)
            or len(rows) != len(LEVELS)
            or any(
                len(row) != len(FIELDS)
                or any(not math.isfinite(n) or n < 0 for n in row[:5])
                or any(int(n) != n for n in row[:5])
                or row[1] > row[0]
                or row[2] > row[1]
                or row[3] > row[1]
                or row[4] > row[3]
                or not math.isfinite(row[-1])
                for row in rows
            )
        ):
            raise ValueError("Stair checkpoint course state differs or is invalid")
        self.level, self.streak = level, streak
        self.confirmed = state["confirmed"]
        self.window_start = state["window_start"]
        self.window = [row.copy() for row in rows]
