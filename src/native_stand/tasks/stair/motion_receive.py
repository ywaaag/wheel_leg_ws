"""Physical support training and independent low-posture Motion qualification."""

import math
from statistics import median as exact_median

import torch

from . import handoff_hold, landing_settle
from .spec import (
    ATOMIC_STAND_HEIGHT,
    ATTITUDE_GUARD_PITCH_RAD,
    ATTITUDE_GUARD_ROLL_RAD,
    HANDOFF_DELAY_MS_BOUNDS,
    PHYSICS_DT,
    SHORT_TREAD_REAR_MARGIN_M,
)

DWELL_MS = 150
LOAD_MS = 60
TRAIN_LOAD_MS = 120
TRAIN_FOLLOWUP_MS = 350
SYM_FOLLOWUP_MS = 500
EARLY_DWELL_MS = 50
EARLY_LOAD_MS = 50
EARLY_FOLLOWUP_MS = 250
EARLY_HEIGHT_TOLERANCE_M = 0.045
EARLY_PITCH_DEG, EARLY_ROLL_DEG = 15.0, 12.0
EARLY_MIN_FORWARD_MPS = -0.25
EARLY_MAX_LATERAL_MPS = 0.30
EARLY_FRONT_LIMIT_M = 0.44
EARLY_FORWARD_COST = 2.00
EARLY_ACCELERATION_COST = 1.00
SUPPORT_BREAK_COST = 0.25
UNLOADED_COST_PER_S = 1.20
QUICK_TUCK_FRONT_LIMIT_M = 0.40
QUICK_TUCK_SUPPORT_BREAK_COST = 0.45
QUICK_TUCK_UNLOADED_COST_PER_S = 2.50
QUICK_TUCK_AIRBORNE_COST_PER_S = 3.00
QUICK_TUCK_CHASSIS_COST_PER_S = 3.00
QUICK_TUCK_HEIGHT_OVERSHOOT_M = 0.265
QUICK_TUCK_HEIGHT_OVERSHOOT_COST_PER_S = 4.00
QUICK_TUCK_STRETCH_COST_PER_S = 2.50
QUICK_TUCK_REAR_LIMIT_M = 0.18
QUICK_TUCK_REAR_COST_PER_S = 2.00
QUICK_TUCK_CLEAR_BONUS = 1.80
QUICK_TUCK_WEAK_WHEEL_REWARD_PER_S = 1.80
QUICK_TUCK_LOAD_DWELL_BONUS = 1.60
QUICK_TUCK_YAW_COST_PER_S = 1.80
QUICK_TUCK_YAW_LIMITS_DEG = (20.0, 15.0, 15.0)
SYM_EMA_ALPHA = 0.015
SYM_FORE_LIMIT_M = 0.05
SYM_LENGTH_LIMIT_M = 0.04
SYM_QUALITY_MAX_FORWARD_MPS = 0.45
SYM_FRONT_LIMIT_M = 0.48
QUALITY_MIN = 0.70
WARMUP_UPDATES = 40
ACTOR_GATE_UPDATE = 50
MIN_FORWARD_MPS = -0.15
MAX_LATERAL_MPS = 0.25
ATTITUDE_RAD = math.radians(8)
HEIGHT_TOLERANCE_M = 0.035
CENTER_LIMIT_M = 0.12
FRONT_TARGET_M = 0.50
MIN_CLEARED = 0.98
MAX_PROTECTED = 0.02
MIN_IMPACTS_PER_BUCKET = 32
LEVELS = (
    ("stood", (0.70, 2.55), 0.0, 0.75),
    ("stood", (0.70, 2.55), 0.10, 0.70),
    ("stood", (0.70, 2.65), 0.25, 0.70),
)
DENSE_LEVELS = (
    ("landing_trained", (0.70, 2.55), 0.0, 0.85),
    ("landing_quality_pass", (0.70, 2.55), 0.10, 0.65),
    ("stood", (0.70, 2.65), 0.25, 0.70),
)
SYM_LEVELS = (
    ("landing_quality_pass", (0.70, 2.55), 0.0, 0.65),
    ("stood", (0.70, 2.55), 0.10, 0.65),
    ("stood", (0.70, 2.65), 0.25, 0.70),
)
SPEED_LIMITS = ((0.55, 0.80), (0.35, 0.65), (0.25, 0.50))
SYM_SPEED_LIMITS = ((0.50, 0.75), (0.35, 0.60), (0.25, 0.50))
EARLY_SPEED_LIMITS = ((0.45, 2.20), (0.35, 2.00), (0.25, 1.80))
SPEED_BUCKETS = ((1.2, 1.6, "12_16"), (1.6, 1.9, "16_19"), (1.9, 2.2, "19_22"))
BUCKET_FIELDS = ("impact", "crossed", "protected", "ready")
FIELDS = (
    "attitude_guard_triggered",
    "underbody_load_60ms",
    "first_adoption_count",
    "first_adoption_out_of_range",
    "post_clear_forward_cost_sum",
    "post_clear_acceleration_cost_sum",
    *(f"speed_{key}_{name}" for _, _, key in SPEED_BUCKETS for name in BUCKET_FIELDS),
)
DENSE_BUCKET_FIELDS = ("landing_trained", "landing_quality_pass")
DENSE_FIELDS = (
    "landing_trained",
    "landing_within_1s",
    "landing_quality_pass",
    "landing_quality_sum",
    "landing_training_bonus_sum",
    *(f"speed_{key}_{name}" for _, _, key in SPEED_BUCKETS for name in DENSE_BUCKET_FIELDS),
)
EARLY_FIELDS = (
    "underbody_load_50ms",
    "post_clear_support_breaks_sum",
    "post_clear_support_cost_sum",
)

# Fixed bins make window medians mergeable and checkpointable. First/last bins
# are underflow/overflow so outliers cannot silently appear at an endpoint.
HISTOGRAM_BINS = 256
HISTOGRAMS = (
    ("clear_forward_mps", -2.0, 0.02, "crossed"),
    ("ready_forward_mps", -0.20, 0.005, "stood"),
    ("ready_front_m", -0.50, 0.02, "stood"),
    ("ready_omega_rad_s", 0.0, 0.005, "stood"),
    ("impact_to_ready_s", 0.0, 0.025, "stood"),
    ("impact_to_underbody_load_s", 0.0, 0.025, "underbody_load_60ms"),
    ("longest_ready_dwell_ms", -0.5, 1.0, "impact"),
    ("first_adoption_ms", -0.5, 1.0, "first_adoption_count"),
)
TRAINED_HISTOGRAMS = (
    ("trained_forward_mps", -2.0, 0.02, "landing_trained"),
    ("trained_front_m", -0.50, 0.02, "landing_trained"),
    ("trained_omega_rad_s", -0.005, 0.02, "landing_trained"),
    ("trained_fore_asym_m", -0.0005, 0.002, "landing_trained"),
    ("trained_length_asym_m", -0.0005, 0.002, "landing_trained"),
)


EARLY_HISTOGRAMS = (
    ("clear_to_ready_s", 0.0, 0.025, "stood"),
    ("post_clear_support_breaks", -0.5, 1.0, "crossed"),
)
QUICK_TUCK_HISTOGRAMS = (
    ("impact_to_clear_s", 0.0, 0.025, "crossed"),
    ("pre_clear_max_stretch_m", 0.0, 0.001, "crossed"),
    ("pre_clear_max_rear_m", 0.0, 0.005, "crossed"),
    ("post_clear_peak_height_m", 0.0, 0.005, "crossed"),
    ("ready_yaw_drift_deg", 0.0, 0.5, "stood"),
)
_EARLY_BASE_HISTOGRAMS = (
    HISTOGRAMS[0],
    ("ready_forward_mps", -0.26, 0.005, "stood"),
    HISTOGRAMS[2],
    ("ready_omega_rad_s", 0.0, 0.01, "stood"),
    *HISTOGRAMS[4:],
)


def wrap_pi(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def histogram_layout(symmetric, *, early=False, quick_tuck=False, settle=False, hold=False):
    if settle:
        return (
            *histogram_layout(True, early=True, quick_tuck=True),
            *landing_settle.HISTOGRAMS,
            *(handoff_hold.HISTOGRAMS if hold else ()),
        )
    if quick_tuck:
        return (
            _EARLY_BASE_HISTOGRAMS + TRAINED_HISTOGRAMS + EARLY_HISTOGRAMS + QUICK_TUCK_HISTOGRAMS
        )
    if early:
        return _EARLY_BASE_HISTOGRAMS + TRAINED_HISTOGRAMS + EARLY_HISTOGRAMS
    return HISTOGRAMS + TRAINED_HISTOGRAMS if symmetric else HISTOGRAMS


def stages(*, dense=False, symmetric=False, early=False, quick_tuck=False, settle=False):
    if settle:
        return tuple(
            dict(
                spawn_edge_distance_m=list(bounds),
                max_dr_strength=dr,
                promotion_counter=counter,
                minimum_promotion_fraction=minimum,
            )
            for counter, bounds, dr, minimum in LEVELS
        )
    early_mode = early or quick_tuck
    return tuple(
        {
            "max_forward_mps": forward,
            "max_angular_rad_s": omega,
            **({"max_yaw_deg": yaw_deg} if quick_tuck else {}),
            "spawn_edge_distance_m": list(row[1]),
            "max_dr_strength": row[2],
            **(
                {"promotion_counter": row[0], "minimum_promotion_fraction": row[3]}
                if dense
                else {"minimum_ready_fraction": row[3]}
            ),
        }
        for row, (forward, omega), yaw_deg in zip(
            LEVELS
            if early_mode
            else SYM_LEVELS
            if symmetric
            else DENSE_LEVELS
            if dense
            else LEVELS,
            EARLY_SPEED_LIMITS if early_mode else SYM_SPEED_LIMITS if symmetric else SPEED_LIMITS,
            QUICK_TUCK_YAW_LIMITS_DEG,
            strict=True,
        )
    )


def reward_fields(
    *, dense=False, symmetric=False, early=False, quick_tuck=False, settle=False, hold=False
):
    if settle:
        return landing_settle.reward_fields(hold=hold)
    early_mode = early or quick_tuck
    result = {
        "receiver": "motion_hold_025",
        "dwell_ms": DWELL_MS,
        "min_each_wheel_N": 2.0,
        "min_main_weight_fraction": 0.60,
        "min_main_support_share": 0.70,
        "wheel_fore_offset_max_m": CENTER_LIMIT_M,
        "wheel_rear_margin_m": SHORT_TREAD_REAR_MARGIN_M,
        "height_tolerance_m": HEIGHT_TOLERANCE_M,
        "tilt_max_deg": 8.0,
        "min_forward_mps": MIN_FORWARD_MPS,
        "max_lateral_mps": MAX_LATERAL_MPS,
        "front_quality_center_m": FRONT_TARGET_M,
        "pitch_barrier_rad": 0.60,
        **(
            {
                "training_load_dwell_ms": TRAIN_LOAD_MS,
                "training_followup_after_load60_ms": TRAIN_FOLLOWUP_MS,
                "minimum_mean_quality_for_stage1": QUALITY_MIN,
                "end_training_on_support_even_if_not_motion_ready": True,
                "continuous_quality": ["vx", "vy", "omega", "height", "front_clearance"],
            }
            if dense
            else {}
        ),
    }
    if symmetric:
        result.pop("front_quality_center_m")
        result.pop("minimum_mean_quality_for_stage1")
        result.update(
            training_followup_after_load60_ms=SYM_FOLLOWUP_MS,
            settled_ema_alpha=SYM_EMA_ALPHA,
            forward_cost_per_s=1.60,
            positive_forward_increment_cost=0.80,
            supported_quality_reward_per_s=3.50,
            front_excess_threshold_m=SYM_FRONT_LIMIT_M,
            max_fore_asym_m=SYM_FORE_LIMIT_M,
            max_length_asym_m=SYM_LENGTH_LIMIT_M,
            minimum_settled_quality_stage0=QUALITY_MIN,
            maximum_settled_forward_mps_stage0=SYM_QUALITY_MAX_FORWARD_MPS,
            continuous_quality=["vx", "leg_symmetry", "front_excess", "omega", "vy", "height"],
        )
    if early_mode:
        result.pop("tilt_max_deg")
        result.pop("minimum_settled_quality_stage0")
        result.pop("maximum_settled_forward_mps_stage0")
        result.pop("training_followup_after_load60_ms")
        result.update(
            dwell_ms=EARLY_DWELL_MS,
            height_tolerance_m=EARLY_HEIGHT_TOLERANCE_M,
            pitch_max_deg=EARLY_PITCH_DEG,
            roll_max_deg=EARLY_ROLL_DEG,
            min_forward_mps=EARLY_MIN_FORWARD_MPS,
            max_lateral_mps=EARLY_MAX_LATERAL_MPS,
            front_excess_threshold_m=EARLY_FRONT_LIMIT_M,
            forward_cost_per_s=EARLY_FORWARD_COST,
            positive_forward_increment_cost=EARLY_ACCELERATION_COST,
            support_break_cost=SUPPORT_BREAK_COST,
            unloaded_cost_per_s=UNLOADED_COST_PER_S,
            training_load_dwell_ms=EARLY_LOAD_MS,
            training_followup_after_load50_ms=EARLY_FOLLOWUP_MS,
        )
    if quick_tuck:
        result.update(
            front_excess_threshold_m=QUICK_TUCK_FRONT_LIMIT_M,
            support_break_cost=QUICK_TUCK_SUPPORT_BREAK_COST,
            unloaded_cost_per_s=QUICK_TUCK_UNLOADED_COST_PER_S,
            airborne_cost_per_s=QUICK_TUCK_AIRBORNE_COST_PER_S,
            chassis_load_cost_per_s=QUICK_TUCK_CHASSIS_COST_PER_S,
            height_overshoot_threshold_m=QUICK_TUCK_HEIGHT_OVERSHOOT_M,
            height_overshoot_cost_per_s=QUICK_TUCK_HEIGHT_OVERSHOOT_COST_PER_S,
            pre_clear_stretch_cost_per_s=QUICK_TUCK_STRETCH_COST_PER_S,
            pre_clear_rear_limit_m=QUICK_TUCK_REAR_LIMIT_M,
            pre_clear_rear_cost_per_s=QUICK_TUCK_REAR_COST_PER_S,
            quick_clear_bonus=QUICK_TUCK_CLEAR_BONUS,
            weak_wheel_load_reward_per_s=QUICK_TUCK_WEAK_WHEEL_REWARD_PER_S,
            load_dwell_progress_bonus=QUICK_TUCK_LOAD_DWELL_BONUS,
            yaw_drift_cost_per_s=QUICK_TUCK_YAW_COST_PER_S,
            peak_front_terminal_scoring=True,
            tread_transfer_quick_tuck=True,
            continuous_quality=[
                "vx",
                "front_excess",
                "leg_symmetry",
                "heading",
                "height",
                "omega",
                "vy",
            ],
        )
    return result


def wheel_support(underbody, sample, foreground):
    return (
        underbody
        & (foreground <= CENTER_LIMIT_M)
        & (sample["wheel_rear_rel_edge_m"].amin(-1) >= SHORT_TREAD_REAR_MARGIN_M)
    )


def empty_histograms(*, symmetric=False, early=False, quick_tuck=False, settle=False, hold=False):
    return [
        [0] * HISTOGRAM_BINS
        for _ in histogram_layout(
            symmetric, early=early, quick_tuck=quick_tuck, settle=settle, hold=hold
        )
    ]


def validate_histograms(
    row, histograms, *, symmetric=False, early=False, quick_tuck=False, settle=False, hold=False
):
    layout = histogram_layout(
        symmetric, early=early, quick_tuck=quick_tuck, settle=settle, hold=hold
    )
    if len(histograms) != len(layout):
        raise ValueError("Stair receive histogram schema differs")
    for (_, _, _, count), histogram in zip(layout, histograms, strict=True):
        if (
            len(histogram) != HISTOGRAM_BINS
            or any(type(n) is not int or n < 0 for n in histogram)
            or sum(histogram) != row[count]
        ):
            raise ValueError(f"Stair receive histogram counts differ: {count}")


def median(histogram, lower, width):
    total = sum(histogram)
    if not total:
        return None
    left, right = (total - 1) // 2, total // 2
    for i, value in enumerate(histogram):
        left -= value
        right -= value
        if left < 0:
            if i == 0 or i == HISTOGRAM_BINS - 1:
                return None
            first = lower + (i - 0.5) * width
            if right < 0:
                return first
            for j, rest in enumerate(histogram[i + 1 :], i + 1):
                right -= rest
                if right < 0:
                    return (
                        (first + lower + (j - 0.5) * width) / 2 if j < len(histogram) - 1 else None
                    )


def window_summary(
    row,
    histograms,
    *,
    dense=False,
    symmetric=False,
    early=False,
    quick_tuck=False,
    settle=False,
    hold=False,
):
    def rate(count, denominator):
        return count / denominator if denominator else None

    buckets = {}
    for low, high, key in SPEED_BUCKETS:
        impacts, clear, guards, ready = (row[f"speed_{key}_{name}"] for name in BUCKET_FIELDS)
        buckets[f"{low}-{high}"] = {
            "impacts": impacts,
            "crossed": clear,
            "protected": guards,
            "ready": ready,
            "crossed_rate": rate(clear, impacts),
            ("physical_guard_rate" if settle else "attitude_guard_rate"): rate(guards, impacts),
            "ready_rate": rate(ready, impacts),
            **(
                {
                    name + "_rate": rate(row[f"speed_{key}_{name}"], impacts)
                    for name in DENSE_BUCKET_FIELDS
                }
                if dense
                else {}
            ),
        }
    samples = {}
    for (name, lower, width, count), histogram in zip(
        histogram_layout(symmetric, early=early, quick_tuck=quick_tuck, settle=settle, hold=hold),
        histograms,
        strict=True,
    ):
        samples[name] = {
            "count": row[count],
            "median": median(histogram, lower, width),
            "bin_width": width,
            "underflow": histogram[0],
            "overflow": histogram[-1],
        }
    delays = histograms[len(HISTOGRAMS) - 1]
    adoption_ms = [i - 1 for i, n in enumerate(delays) if 0 < i < len(delays) - 1 and n]
    return {
        "impact_buckets_mps": buckets,
        "impact_count": row["impact"],
        "ready_count": row["stood"],
        "ready_rate": rate(row["stood"], row["impact"]),
        "ready_within_1s_rate": rate(row["impact_to_stand_within_1s"], row["impact"]),
        "attitude_guard_rate": rate(row["attitude_guard_triggered"], row["impact"]),
        "first_adoption_range_ms": [adoption_ms[0], adoption_ms[-1]] if adoption_ms else None,
        "first_adoption_out_of_range": row["first_adoption_out_of_range"],
        "observations": samples,
        **({"handoff_hold": handoff_hold.summary(row)} if hold else {}),
        **(
            {
                "chassis_guard_rate": rate(row["v2_chassis_guard_count"], row["impact"]),
                "ready_within_700ms_rate": rate(row["v2_ready_within_700ms"], row["impact"]),
                "raw_load_milestones": [
                    row["v2_load10_count"],
                    row["v2_load25_count"],
                    row["underbody_load_50ms"],
                ],
            }
            if settle
            else {}
        ),
        **(
            {
                "landing_trained": row["landing_trained"],
                "landing_training_rate": rate(row["landing_trained"], row["impact"]),
                "landing_within_1s_rate": rate(row["landing_within_1s"], row["impact"]),
                "landing_quality_mean": rate(row["landing_quality_sum"], row["landing_trained"]),
            }
            if dense
            else {}
        ),
    }


def symmetry_cost(error):
    """Use the quadratic near the target and a continuous, non-flat tail."""
    return torch.where(error <= 2, error.square(), 4 * (error - 1))


def startup_row(metrics, row):
    return [
        metrics["value_loss"],
        metrics["critic_optimizer_steps"],
        metrics["actor_optimizer_steps"],
        *(
            row[f"speed_{key}_{name}"]
            for _, _, key in SPEED_BUCKETS
            for name in ("impact", "crossed", "protected", "landing_trained")
        ),
    ]


def validate_startup_rows(rows):
    if len(rows) > ACTOR_GATE_UPDATE or any(
        len(row) != 3 + 4 * len(SPEED_BUCKETS)
        or any(not math.isfinite(n) or n < 0 for n in row)
        or any(int(n) != n for n in row[1:])
        for row in rows
    ):
        raise ValueError("Dense Stair startup counters differ")


def startup_review(rows, *, warmup_updates=WARMUP_UPDATES):
    """Release the first Actor update and then the remaining run at charged boundaries."""
    count = len(rows)
    if count in (WARMUP_UPDATES, warmup_updates):
        initial = exact_median(r[0] for r in rows[:10])
        recent = exact_median(r[0] for r in rows[-10:])
        trained = sum(r[i] for r in rows for i in (6, 10, 14))
        return {
            "gate": "critic_warmup",
            "passed": bool(
                (recent <= 0.8 * initial or recent <= 0.12)
                and trained > 0
                and all(r[1] > 0 and r[2] == 0 for r in rows)
            ),
            "early_value_loss_median": initial,
            "late_value_loss_median": recent,
            "landing_trained_in_range": trained,
        }
    if count == ACTOR_GATE_UPDATE:
        recent = rows[warmup_updates:]
        sums = [sum(v) for v in zip(*(r[3:] for r in recent), strict=True)]
        buckets = {}
        passed = all(r[1] > 0 and r[2] > 0 for r in recent)
        for i, (low, high, _) in enumerate(SPEED_BUCKETS):
            hit, clear, guard, trained = sums[4 * i : 4 * (i + 1)]
            buckets[f"{low}-{high}"] = {
                "impacts": hit,
                "crossed": clear,
                "protected": guard,
                "landing_trained": trained,
            }
            passed &= (
                hit >= MIN_IMPACTS_PER_BUCKET
                and clear >= MIN_CLEARED * hit
                and guard <= MAX_PROTECTED * hit
                and trained >= 0.75 * hit
            )
        return {"gate": "actor_landing", "passed": passed, "buckets_mps": buckets}
    return None


class MotionReceive:
    """Dwell and reward run at 1 kHz; distributions aggregate at episode end."""

    def __init__(
        self,
        age,
        level_count,
        *,
        dense=False,
        symmetric=False,
        early=False,
        quick_tuck=False,
        settle=False,
        hold=False,
    ):
        self.dense = dense or quick_tuck
        self.symmetric = symmetric or quick_tuck
        self.early = early or quick_tuck
        self.quick_tuck = quick_tuck
        self.landing = landing_settle.Landing(age, hold=hold) if settle else None
        self.handoff_hold = self.landing.window if self.landing is not None else None
        self.dwell_ms = EARLY_DWELL_MS if self.early else DWELL_MS
        self.dwell = torch.zeros_like(age)
        self.peak_dwell = self.dwell.clone()
        self.load_dwell = self.dwell.clone()
        self.load_tick = torch.full_like(age, -1)
        self.guard_hit = torch.zeros_like(age, dtype=torch.bool)
        self.clear = self.guard_hit.clone()
        self.present = self.guard_hit.clone()
        self.limits = torch.tensor(
            EARLY_SPEED_LIMITS
            if self.early
            else SYM_SPEED_LIMITS
            if self.symmetric
            else SPEED_LIMITS,
            device=age.device,
        )
        self.ready_state = self.limits.new_zeros(len(age), 3)
        self.previous_forward = self.ready_state[:, 0].clone()
        self.clear_forward = self.previous_forward.clone()
        self.forward_cost = self.clear_forward.clone()
        self.acceleration_cost = self.clear_forward.clone()
        layout = histogram_layout(
            self.symmetric, early=self.early, quick_tuck=self.quick_tuck, settle=settle, hold=hold
        )
        self.histograms = torch.zeros(
            level_count, len(layout), HISTOGRAM_BINS, device=age.device, dtype=torch.int64
        )
        self.hist_lower = self.ready_state.new_tensor([spec[1] for spec in layout])
        self.hist_width = self.ready_state.new_tensor([spec[2] for spec in layout])
        self.hist_index = torch.arange(len(layout), device=age.device)
        if self.dense:
            self.quality_ticks = self.dwell.clone()
            self.training_accepted = self.present.clone()
            if self.symmetric:
                # score, forward speed, front, angular speed, fore and length asymmetry.
                self.settled = self.limits.new_zeros(len(age), 6)
            else:
                self.quality_sum = self.previous_forward.clone()
        if self.early:
            self.early_load_tick = self.load_tick.clone()
            self.clear_tick = self.load_tick.clone()
            self.ever_carries = self.clear.clone()
            self.prev_carries = self.clear.clone()
            self.support_breaks = self.dwell.clone()
            self.support_cost = self.forward_cost.clone()
            self.ready_symmetry = self.clear_forward.clone()
        if self.quick_tuck:
            self.yaw_limits = torch.tensor(
                [math.radians(deg) for deg in QUICK_TUCK_YAW_LIMITS_DEG], device=age.device
            )
            self.impact_heading = self.clear_forward.clone()
            self.peak_load_dwell = self.dwell.clone()
            self.peak_front = self.clear_forward.clone()
            self.ready_heading = self.clear_forward.clone()
            self.ready_yaw_err = self.clear_forward.clone()
            self.pre_clear_max_stretch = self.clear_forward.clone()
            self.pre_clear_max_rear = self.clear_forward.clone()
            self.post_clear_peak_height = self.clear_forward.clone()

    def any_guard(self):
        guard = (
            self.guard_hit
            if self.landing is None
            else (self.guard_hit | self.landing.chassis_guard)
        )
        return guard if self.handoff_hold is None else guard | self.handoff_hold.edge_drop

    def reset(self, ids):
        if self.landing is not None:
            self.landing.reset(ids)
        self.load_tick[ids] = -1
        for value in (
            self.dwell,
            self.peak_dwell,
            self.load_dwell,
            self.guard_hit,
            self.clear,
            self.present,
            self.ready_state,
            self.previous_forward,
            self.clear_forward,
            self.forward_cost,
            self.acceleration_cost,
        ):
            value[ids] = 0
        if self.dense:
            self.quality_ticks[ids] = 0
            self.training_accepted[ids] = False
            if self.symmetric:
                self.settled[ids] = 0
            else:
                self.quality_sum[ids] = 0
        if self.early:
            self.early_load_tick[ids] = -1
            self.clear_tick[ids] = -1
            for value in (
                self.ever_carries,
                self.prev_carries,
                self.support_breaks,
                self.support_cost,
                self.ready_symmetry,
            ):
                value[ids] = 0
        if self.quick_tuck:
            for value in (
                self.impact_heading,
                self.peak_load_dwell,
                self.peak_front,
                self.ready_heading,
                self.ready_yaw_err,
                self.pre_clear_max_stretch,
                self.pre_clear_max_rear,
                self.post_clear_peak_height,
            ):
                value[ids] = 0

    def position_score(self, front):
        from .progress import wide_narrow

        if self.landing is not None:
            return wide_narrow((front - self.landing.front_soft_m).clamp_min(0), 0.25, 0.08)
        if self.quick_tuck:
            return wide_narrow((front - QUICK_TUCK_FRONT_LIMIT_M).clamp_min(0), 0.22, 0.06)
        if self.early:
            return wide_narrow((front - EARLY_FRONT_LIMIT_M).clamp_min(0), 0.22, 0.06)
        if self.symmetric:
            return wide_narrow((front - SYM_FRONT_LIMIT_M).clamp_min(0), 0.28, 0.07)
        return wide_narrow(front - FRONT_TARGET_M, 0.32, 0.08)

    def early_forward_score(self, vx, width):
        from .progress import wide_narrow

        return wide_narrow(vx.clamp_min(0) + (-vx - 0.15).clamp_min(0), 0.35 * width, 0.12)

    def observe(
        self,
        sample,
        *,
        tick,
        level,
        valid,
        wheel_over,
        carries,
        foreground,
        touch=None,
        anchor_length=None,
        share=None,
    ):
        from .progress import wide_narrow

        crossed = valid & wheel_over
        vx = sample["speed_forward_mps"]
        omega = sample["angular_speed_rad_s"]
        front = sample["whole_front_rel_edge_m"]
        pitch, roll = sample["angles_rad"].abs().unbind(-1)
        height_m = sample["body_height_rel_tread_m"]
        height_error = height_m - ATOMIC_STAND_HEIGHT
        lateral2 = (sample["planar_speed_mps"].square() - vx.square()).clamp_min(0)
        limits = self.limits[level]
        supported = (
            wheel_support(carries, sample, foreground)
            if self.landing is None
            else (valid & carries)
        )
        if self.handoff_hold is not None:
            supported = supported & wheel_over
        if self.symmetric:
            fore_l, fore_r = sample["wheel_fore_offset_m"].unbind(-1)
            len_l, len_r = sample["leg_length_m"].unbind(-1)
            fore_asym = (fore_l - fore_r).abs()
            length_asym = (len_l - len_r).abs()
        if self.quick_tuck:
            heading = sample["heading_rad"]
            if touch is not None:
                self.impact_heading.copy_(torch.where(touch, heading, self.impact_heading))
            yaw_drift = wrap_pi(heading - self.impact_heading).abs()
            heading_abs = wrap_pi(heading).abs()
            yaw_err = torch.maximum(yaw_drift, heading_abs)
            heading_score = wide_narrow(yaw_err, math.radians(15), math.radians(6))
        self.load_dwell.copy_(torch.where(supported, self.load_dwell + 1, 0))
        load60 = (self.load_dwell >= LOAD_MS) & (self.load_tick < 0)
        self.load_tick.copy_(torch.where(load60, tick, self.load_tick))
        height_ok = height_error.abs() <= HEIGHT_TOLERANCE_M
        pitch_limit = roll_limit = ATTITUDE_RAD
        minimum_vx, maximum_vy = MIN_FORWARD_MPS, MAX_LATERAL_MPS
        load_tick, first_load = self.load_tick, load60
        if self.early:
            height_ok = (height_m >= ATOMIC_STAND_HEIGHT - EARLY_HEIGHT_TOLERANCE_M) & (
                height_m <= ATOMIC_STAND_HEIGHT + EARLY_HEIGHT_TOLERANCE_M
            )
            pitch_limit, roll_limit = math.radians(EARLY_PITCH_DEG), math.radians(EARLY_ROLL_DEG)
            minimum_vx, maximum_vy = EARLY_MIN_FORWARD_MPS, EARLY_MAX_LATERAL_MPS
            load_tick = self.early_load_tick
            first_load = (self.load_dwell >= EARLY_LOAD_MS) & (load_tick < 0)
            load_tick.copy_(torch.where(first_load, tick, load_tick))
        present = (
            supported
            & height_ok
            & (pitch <= pitch_limit)
            & (roll <= roll_limit)
            & (omega <= limits[:, 1])
            & (lateral2 <= maximum_vy**2)
            & (vx >= minimum_vx)
            & (vx <= limits[:, 0])
        )
        if self.symmetric:
            present &= (fore_asym <= SYM_FORE_LIMIT_M) & (length_asym <= SYM_LENGTH_LIMIT_M)
        if self.quick_tuck:
            present &= yaw_err <= self.yaw_limits[level]
        # v12 counts the same load ticks as ST02. Position is checked only
        # at confirmation, so 49 valid ticks with less rear margin can count.
        self.present.copy_(present if self.landing is None else supported)
        self.dwell.copy_(torch.where(self.present, self.dwell + 1, 0))
        state = torch.stack((vx, front, omega), -1)
        confirmed_now = (
            self.dwell == self.dwell_ms
            if self.landing is None
            else supported
            & (self.dwell >= self.dwell_ms)
            & (sample["wheel_rear_rel_edge_m"].amin(-1) >= landing_settle.REAR_M)
        )
        self.ready_state.copy_(torch.where(confirmed_now[:, None], state, self.ready_state))
        if self.quick_tuck:
            self.ready_heading.copy_(torch.where(confirmed_now, heading_score, self.ready_heading))
            self.ready_yaw_err.copy_(torch.where(confirmed_now, yaw_err, self.ready_yaw_err))
        next_peak = torch.maximum(self.peak_dwell, self.dwell)
        gain = (next_peak - self.peak_dwell) / self.dwell_ms
        self.peak_dwell.copy_(next_peak)

        # First geometry clearance is measured independently of later support.
        new_clear = crossed & ~self.clear
        self.clear_forward.copy_(torch.where(new_clear, vx, self.clear_forward))
        forward = vx.clamp_min(0)
        # Integrate only positive increases in forward motion. Moving back
        # toward zero from a negative speed does not pay this cost.
        acceleration = (forward - self.previous_forward.clamp_min(0)).clamp_min(0)
        cost_v = (
            (
                (
                    landing_settle.FORWARD_COST_PER_S
                    if self.landing is not None
                    else EARLY_FORWARD_COST
                    if self.early
                    else 1.60
                    if self.symmetric
                    else 0.65
                )
                * PHYSICS_DT
            )
            * forward.square()
            * valid
            * self.clear
        )
        increment_cost = EARLY_ACCELERATION_COST if self.early else 0.80 if self.symmetric else 0.35
        if self.landing is not None:
            increment_cost = landing_settle.ACCELERATION_COST
        cost_dv = increment_cost * acceleration * valid * self.clear
        self.forward_cost.add_(cost_v)
        self.acceleration_cost.add_(cost_dv)
        self.clear |= crossed
        if self.early:
            self.clear_tick.copy_(torch.where(new_clear, tick, self.clear_tick))
            after_clear = valid & self.clear
            lost = after_clear & self.prev_carries & ~carries
            self.ever_carries |= after_clear & carries
            self.prev_carries.copy_(after_clear & carries)
            self.support_breaks.add_(lost)
            break_cost = QUICK_TUCK_SUPPORT_BREAK_COST if self.quick_tuck else SUPPORT_BREAK_COST
            unloaded_cost = (
                QUICK_TUCK_UNLOADED_COST_PER_S if self.quick_tuck else UNLOADED_COST_PER_S
            )
            bounce = break_cost * lost + (unloaded_cost * PHYSICS_DT) * (
                after_clear & self.ever_carries & ~carries
            )
            if self.quick_tuck:
                airborne = after_clear & self.ever_carries & (sample["wheel_top_N"].amax(-1) < 2.0)
                bounce = bounce + (QUICK_TUCK_AIRBORNE_COST_PER_S * PHYSICS_DT) * airborne
            if self.landing is not None:
                bounce = torch.zeros_like(bounce)
            self.support_cost.add_(bounce)
        self.previous_forward.copy_(vx)

        # A small signal appears as soon as the wheels clear; the strong
        # signal requires real load. Early accepted support ends the wait cost.
        quiet = wide_narrow(vx, 0.65, 0.18)
        smooth = wide_narrow(omega, 1.2, 0.45)
        position = self.position_score(front)
        early = wide_narrow(tick * PHYSICS_DT, 1.4, 0.55)
        if self.dense:
            # Add independently so an otherwise good landing still earns a
            # height or yaw improvement while its forward speed is above goal.
            width = 1.0 - 0.18 * level
            quality_tick = supported if self.landing is not None else supported & (load_tick >= 0)
            if self.symmetric:
                symmetry = 0.70 * wide_narrow(fore_asym, 0.075, 0.025) + 0.30 * wide_narrow(
                    length_asym, 0.055, 0.018
                )
                if self.early:
                    self.ready_symmetry.copy_(
                        torch.where(confirmed_now, symmetry, self.ready_symmetry)
                    )
                    if self.quick_tuck:
                        quality = (
                            0.30 * self.early_forward_score(vx, width)
                            + 0.24 * position
                            + 0.16 * symmetry
                            + 0.14 * heading_score
                            + 0.08 * wide_narrow(height_error, 0.08, 0.03)
                            + 0.04 * wide_narrow(omega, 1.80 * width, 0.60)
                            + 0.04 * wide_narrow(lateral2.sqrt(), 0.40 * width, 0.12)
                        )
                    else:
                        quality = (
                            0.34 * self.early_forward_score(vx, width)
                            + 0.26 * position
                            + 0.20 * symmetry
                            + 0.10 * wide_narrow(height_error, 0.08, 0.03)
                            + 0.05 * wide_narrow(omega, 1.80 * width, 0.60)
                            + 0.05 * wide_narrow(lateral2.sqrt(), 0.40 * width, 0.12)
                        )
                else:
                    quality = (
                        0.34 * wide_narrow(vx, 0.55 * width, 0.16)
                        + 0.24 * symmetry
                        + 0.16 * position
                        + 0.12 * wide_narrow(omega, 1.00 * width, 0.35)
                        + 0.07 * wide_narrow(lateral2.sqrt(), 0.40 * width, 0.12)
                        + 0.07 * wide_narrow(height_error, 0.09 * width, 0.030)
                    )
                observed = torch.stack((quality, vx, front, omega, fore_asym, length_asym), -1)
                alpha = torch.where(self.quality_ticks == 0, 1.0, SYM_EMA_ALPHA)
                self.settled.lerp_(observed, (alpha * quality_tick)[:, None])
                cost_asym = (
                    (0.80 * PHYSICS_DT)
                    * quality_tick
                    * (symmetry_cost(fore_asym / 0.08) + 0.5 * symmetry_cost(length_asym / 0.06))
                )
                reward = (
                    PHYSICS_DT * (0.25 * crossed * quiet + 3.5 * quality_tick * quality) - cost_asym
                )
                if self.early:
                    reward -= bounce
                if self.quick_tuck:
                    before_clear = valid & ~self.clear
                    if anchor_length is None:
                        stretch = torch.zeros_like(sample["leg_length_m"])
                    else:
                        stretch = (sample["leg_length_m"] - anchor_length).clamp_min(0)
                    cost_stretch = (
                        (QUICK_TUCK_STRETCH_COST_PER_S * PHYSICS_DT)
                        * before_clear
                        * (stretch / 0.03).square().clamp_max(4.0).mean(-1)
                    )
                    rear_m = (-sample["wheel_fore_offset_m"]).clamp_min(0)
                    over_rear = (rear_m - QUICK_TUCK_REAR_LIMIT_M).clamp_min(0)
                    cost_rear = (
                        (QUICK_TUCK_REAR_COST_PER_S * PHYSICS_DT)
                        * before_clear
                        * (over_rear / 0.08).square().clamp_max(4.0).mean(-1)
                    )
                    self.pre_clear_max_stretch.copy_(
                        torch.where(
                            before_clear,
                            torch.maximum(self.pre_clear_max_stretch, stretch.amax(-1)),
                            self.pre_clear_max_stretch,
                        )
                    )
                    self.pre_clear_max_rear.copy_(
                        torch.where(
                            before_clear,
                            torch.maximum(self.pre_clear_max_rear, rear_m.amax(-1)),
                            self.pre_clear_max_rear,
                        )
                    )
                    self.peak_front.copy_(
                        torch.where(
                            new_clear,
                            front,
                            torch.where(
                                after_clear, torch.maximum(self.peak_front, front), self.peak_front
                            ),
                        )
                    )
                    self.post_clear_peak_height.copy_(
                        torch.where(
                            new_clear,
                            height_m,
                            torch.where(
                                after_clear,
                                torch.maximum(self.post_clear_peak_height, height_m),
                                self.post_clear_peak_height,
                            ),
                        )
                    )
                    clear_bonus = (
                        QUICK_TUCK_CLEAR_BONUS
                        * wide_narrow(tick * PHYSICS_DT, 0.35, 0.14)
                        * new_clear
                    )
                    weak_wheel = (
                        sample["wheel_top_N"].amin(-1) / (0.25 * sample["body_weight_N"])
                    ).clamp(0, 1)
                    support_share = 1.0 if share is None else share
                    weak_load = (
                        (QUICK_TUCK_WEAK_WHEEL_REWARD_PER_S * PHYSICS_DT)
                        * after_clear
                        * weak_wheel
                        * support_share
                    )
                    next_peak_load = torch.maximum(
                        self.peak_load_dwell, self.load_dwell.clamp_max(EARLY_LOAD_MS)
                    )
                    load_progress = (
                        QUICK_TUCK_LOAD_DWELL_BONUS
                        * ((next_peak_load - self.peak_load_dwell) / EARLY_LOAD_MS)
                        * early
                    )
                    self.peak_load_dwell.copy_(next_peak_load)
                    over_h = (height_m - QUICK_TUCK_HEIGHT_OVERSHOOT_M).clamp_min(0)
                    cost_over_h = (
                        (QUICK_TUCK_HEIGHT_OVERSHOOT_COST_PER_S * PHYSICS_DT)
                        * after_clear
                        * (over_h / 0.025).square().clamp_max(4.0)
                    )
                    chassis_load = after_clear & (
                        sample["chassis_top_N"] >= 0.25 * sample["body_weight_N"]
                    )
                    cost_chassis = (QUICK_TUCK_CHASSIS_COST_PER_S * PHYSICS_DT) * chassis_load
                    cost_yaw = (
                        (QUICK_TUCK_YAW_COST_PER_S * PHYSICS_DT)
                        * after_clear
                        * ((yaw_err - math.radians(6)).clamp_min(0) / math.radians(12))
                        .square()
                        .clamp_max(4.0)
                    )
                    if self.landing is None:
                        reward = (
                            reward
                            + clear_bonus
                            + weak_load
                            + load_progress
                            - cost_stretch
                            - cost_rear
                            - cost_over_h
                            - cost_chassis
                            - cost_yaw
                        )
                    else:
                        reward = (
                            reward
                            - cost_stretch
                            - cost_rear
                            - cost_yaw
                            + self.landing.observe(
                                sample,
                                tick=tick,
                                valid=valid,
                                clear=self.clear,
                                new_clear=new_clear,
                                clear_tick=self.clear_tick,
                                supported=supported,
                                dwell=self.dwell,
                                share=support_share,
                            )
                        )
            else:
                quality = (
                    0.32 * wide_narrow(vx, 0.70 * width, 0.20)
                    + 0.16 * wide_narrow(lateral2.sqrt(), 0.45 * width, 0.12)
                    + 0.20 * wide_narrow(omega, 1.25 * width, 0.40)
                    + 0.15 * wide_narrow(height_error, 0.10 * width, 0.034)
                    + 0.17 * position
                )
                self.quality_sum.add_(quality * quality_tick)
                reward = PHYSICS_DT * (0.25 * crossed * quiet + 2.0 * quality_tick * quality)
            self.quality_ticks.add_(quality_tick)
            self.training_accepted.copy_(
                quality_tick
                & (self.load_dwell >= (EARLY_LOAD_MS if self.early else TRAIN_LOAD_MS))
                & (
                    tick - load_tick
                    >= (
                        EARLY_FOLLOWUP_MS
                        if self.early
                        else SYM_FOLLOWUP_MS
                        if self.symmetric
                        else TRAIN_FOLLOWUP_MS
                    )
                )
                # Let an already qualified strict dwell finish rather than
                # ending the episode just before its 150 ms confirmation.
                & ((self.dwell == 0) | (self.dwell >= self.dwell_ms))
            )
        else:
            reward = (
                PHYSICS_DT
                * crossed
                * quiet
                * (0.25 + supported * (0.50 + 0.55 * smooth + 0.25 * position))
            )
        if self.landing is None:
            reward += 1.5 * gain * early
            reward += first_load * early * (1.0 + 1.25 * position * quiet * smooth)
        else:
            # v13 finishes only at the physical window deadline (or a guard).
            self.training_accepted.copy_(
                self.landing.eligible
                if self.handoff_hold is None
                else self.handoff_hold.end_eligible
            )

        pitch_cost = ((pitch - 0.60).clamp_min(0) / 0.25).square()
        roll_cost = ((roll - 0.32).clamp_min(0) / 0.18).square()
        guard = valid & ((pitch >= ATTITUDE_GUARD_PITCH_RAD) | (roll >= ATTITUDE_GUARD_ROLL_RAD))
        reward -= 2.0 * (guard & ~self.guard_hit)
        self.guard_hit |= guard
        return reward - cost_v - cost_dv - (2.5 * PHYSICS_DT) * valid * (pitch_cost + roll_cost)

    def confirmation_tick(self, tick):
        if self.landing is not None:
            if self.handoff_hold is not None:
                return (self.handoff_hold.first + self.handoff_hold.length).clamp_min(0)
            return self.landing.confirmed_at.clamp_min(0)
        return (tick - (self.dwell - self.dwell_ms).clamp_min(0)).clamp_min(0)

    def terminal(self, p, *, tick, done, ready, trained):
        from .progress import wide_narrow

        vx, front, omega = self.ready_state.unbind(-1)
        load = done & (self.load_tick >= 0)
        timing = torch.where(load, self.load_tick, tick) * PHYSICS_DT
        confirm_tick = self.confirmation_tick(tick)
        if self.early:
            scored_front = torch.maximum(front, self.peak_front) if self.quick_tuck else front
            alignment = (
                self.position_score(scored_front)
                * self.early_forward_score(vx, 1.0 - 0.18 * p.course_level)
                * self.ready_symmetry
            )
            if self.quick_tuck:
                alignment = alignment * self.ready_heading
            clear_to_ready_s = (confirm_tick - self.clear_tick).clamp_min(0) * PHYSICS_DT
            timing_factor = 0.55 * wide_narrow(clear_to_ready_s, 0.22, 0.08) + 0.45 * wide_narrow(
                confirm_tick * PHYSICS_DT, 0.85, 0.35
            )
            bonus = (1.50 + 4.5 * alignment) * timing_factor * ready
        else:
            alignment = (
                self.position_score(front)
                * wide_narrow(vx, 0.65, 0.18)
                * wide_narrow(omega, 1.2, 0.45)
            )
            bonus_time = confirm_tick * PHYSICS_DT if self.symmetric else timing
            bonus = (1.0 + 3.5 * alignment) * wide_narrow(bonus_time, 1.4, 0.55) * ready

        if self.landing is not None:
            alignment = (
                0.45 * self.position_score(self.landing.peak_front)
                + 0.30 * self.early_forward_score(vx, 1.0)
                + 0.15 * wide_narrow(omega, 1.3, 0.45)
                + 0.10 * self.ready_heading
            )
            late = (confirm_tick * PHYSICS_DT - landing_settle.EARLY_TARGET_S).clamp_min(0)
            bonus = (1.50 + 4.5 * alignment) * wide_narrow(late, 0.45, 0.20) * ready
            if self.handoff_hold is not None:
                # Pay quality over the whole window, including its worst edges.
                late = (
                    self.handoff_hold.first * PHYSICS_DT - landing_settle.EARLY_TARGET_S
                ).clamp_min(0)
                bonus = (
                    (1.50 + 4.5 * self.handoff_hold.quality())
                    * wide_narrow(late, 0.45, 0.20)
                    * ready
                )

        guard = done & self.guard_hit
        protected = done & self.any_guard()
        impacted = done & p.impact
        adopted = impacted & (p.first_adoption_ms >= 0)
        lo, hi = HANDOFF_DELAY_MS_BOUNDS
        values = (
            guard,
            load,
            adopted,
            adopted & ((p.first_adoption_ms < lo) | (p.first_adoption_ms > hi)),
            torch.where(done, self.forward_cost, 0.0),
            torch.where(done, self.acceleration_cost, 0.0),
        )
        if self.dense:
            if self.symmetric:
                quality, svx, _, _, fore_asym, length_asym = self.settled.unbind(-1)
                if self.early:
                    training_bonus = (
                        (0.5 + 5.0 * quality)
                        * wide_narrow(tick * PHYSICS_DT, 1.8, 0.7)
                        * trained
                        * ~ready
                    )
                else:
                    training_bonus = (
                        (0.5 + 7.0 * quality)
                        * wide_narrow(tick * PHYSICS_DT, 2.2, 0.9)
                        * trained
                        * ~ready
                    )
                quality_pass = (
                    trained
                    & (quality >= QUALITY_MIN)
                    & (svx >= MIN_FORWARD_MPS)
                    & (svx <= SYM_QUALITY_MAX_FORWARD_MPS)
                    & (fore_asym <= SYM_FORE_LIMIT_M)
                    & (length_asym <= SYM_LENGTH_LIMIT_M)
                )
            else:
                quality = self.quality_sum / self.quality_ticks.clamp_min(1)
                training_bonus = (
                    (2.0 + 5.0 * quality) * wide_narrow(tick * PHYSICS_DT, 2.0, 0.8) * trained
                )
                quality_pass = trained & (quality >= QUALITY_MIN)
            dense_values = (
                trained,
                trained & (tick <= round(1.0 / PHYSICS_DT)),
                quality_pass,
                torch.where(trained, quality, 0.0),
                training_bonus,
            )
            bonus += training_bonus
        for low, high, _ in SPEED_BUCKETS:
            upper = (
                p.impact_speed <= high if high == SPEED_BUCKETS[-1][1] else p.impact_speed < high
            )
            mask = impacted & (p.impact_speed >= low) & upper
            values += (mask, mask & p.crossed, mask & protected, mask & ready)
            if self.dense:
                dense_values += (mask & trained, mask & quality_pass)
        if self.dense:
            values += dense_values

        crossed = done & p.crossed
        samples = torch.stack(
            (
                self.clear_forward,
                vx,
                front,
                omega,
                confirm_tick * PHYSICS_DT,
                timing,
                self.peak_dwell,
                p.first_adoption_ms,
            ),
            -1,
        )
        include = torch.stack((crossed, ready, ready, ready, ready, load, impacted, adopted), -1)
        if self.symmetric:
            samples = torch.cat((samples, self.settled[:, 1:]), dim=-1)
            include = torch.cat(
                (include, trained[:, None].expand(-1, len(TRAINED_HISTOGRAMS))), dim=-1
            )
        if self.early:
            values += (
                done & (self.early_load_tick >= 0),
                torch.where(crossed, self.support_breaks, 0),
                torch.where(crossed, self.support_cost, 0.0),
            )
            samples = torch.cat(
                (samples, torch.stack((clear_to_ready_s, self.support_breaks), -1)), dim=-1
            )
            include = torch.cat((include, torch.stack((ready, crossed), -1)), dim=-1)
        if self.quick_tuck:
            clear_s = self.clear_tick.clamp_min(0) * PHYSICS_DT
            samples = torch.cat(
                (
                    samples,
                    torch.stack(
                        (
                            clear_s,
                            self.pre_clear_max_stretch,
                            self.pre_clear_max_rear,
                            self.post_clear_peak_height,
                            torch.rad2deg(self.ready_yaw_err),
                        ),
                        -1,
                    ),
                ),
                dim=-1,
            )
            include = torch.cat(
                (include, torch.stack((crossed, crossed, crossed, crossed, ready), -1)),
                dim=-1,
            )
        if self.landing is not None:
            extra, landing_samples, landing_include = self.landing.ended(
                done=done, ready=ready, crossed=crossed, load50_tick=self.early_load_tick
            )
            values += extra
            samples = torch.cat((samples, torch.stack(landing_samples, -1)), -1)
            include = torch.cat((include, torch.stack(landing_include, -1)), -1)
        bins = (1 + ((samples - self.hist_lower) / self.hist_width).floor().long()).clamp(
            0, HISTOGRAM_BINS - 1
        )
        group = p.course_level[:, None] * len(self.hist_index) + self.hist_index
        self.histograms.view(-1).scatter_add_(
            0, (group * HISTOGRAM_BINS + bins).flatten(), include.flatten().long()
        )
        return bonus, values

    def drain_histograms(self):
        result = self.histograms.cpu().tolist()
        self.histograms.zero_()
        return result
