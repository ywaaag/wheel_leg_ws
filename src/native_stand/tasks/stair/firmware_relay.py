"""Task contract for the short-tread Stair curriculum with firmware authority."""

from dataclasses import asdict, dataclass

import torch

from native_stand.tasks.motion.maneuver_program import (
    RELAY_HEIGHT_RAMP_MS,
    RELAY_SPEED_RAMP_MS,
    RELAY_SUPPORT_READY_MS,
)
from native_stand.tasks.motion.stair_learning import wide_narrow

ASSET = "stair_firmware_relay"
COURSE = "stair020_firmware_relay_v1"
REWARD = "stair020_firmware_relay_support_v1"
# v5's first eight progress/effort terms, then the relay finish terms.
WEIGHTS = (0.5, 2.25, 1.5, 1.75, 1.25, 0.75, -0.85, -1.0, 0.5, 8.0, -5.0, 0.0)
FIRMWARE = "021139c8bc2c7478c144572f0057180a5955d829"
REVIEW_UPDATES = 50
MIN_IMPACTS = 64
MIN_IMPACT_COVERAGE = 0.50
MAX_UNSAFE_FRACTION = 0.05
MAX_FALSE_DETECTION_FRACTION = 0.01
MIN_FLAT_EPISODES = 32
CONFIRMATIONS = 2
MAIN_WHEEL_MIN_N = 2.0
MAIN_WEIGHT_FRACTION = 0.60
MAIN_SUPPORT_SHARE = 0.70
READY_TILT_RAD = 0.0872664626
READY_OMEGA_RAD_S = 0.35
READY_VX_MPS = 0.15
RAISE_RAMP_MS = RELAY_HEIGHT_RAMP_MS
RAISE_READY_MS = RELAY_SUPPORT_READY_MS
APPROACH_SPEED_RAMP_MS = RELAY_SPEED_RAMP_MS
HEIGHT_040_BOUNDS_M = (0.385, 0.415)
MIN_TREAD_MARGIN_M = 0.02


@dataclass(frozen=True)
class Stage:
    risers: int
    first_tread_m: float
    gate: str
    minimum_fraction: float
    max_dr_strength: float = 0.0
    spawn_edge_distance_m: tuple[float, float] = (1.65, 2.85)


STAGES = (
    Stage(1, 5.0, "motion_return_and_raise", 0.75),
    Stage(2, 5.0, "complete_relay", 0.70),
    Stage(2, 1.50, "complete_relay", 0.70),
    Stage(2, 0.90, "complete_relay", 0.70, 0.25),
    Stage(2, 0.50, "complete_relay", 0.70, 0.25),
)

FIELDS = (
    "ended",
    "impact",
    "matched_detection",
    "matched_adoption",
    "motion_return_and_raise",
    "complete_relay",
    "unsafe_end",
    "flat_ended",
    "flat_false_detection",
)


def recipe():
    """All goals are proposed training gates, not measured capabilities."""
    return {
        "version": COURSE,
        "controller": "firmware_c",
        "firmware_commit": FIRMWARE,
        "firmware_pd_period_ms": 5,
        "firmware_policy_period_ms": 10,
        "firmware_support_window_ms": 500,
        "firmware_min_loaded_ms": 475,
        "rise_m": 0.20,
        "width_m": 5.0,
        "final_tread_m": 5.0,
        "approach_command_mps": [1.6, 2.2],
        "approach_height_m": 0.40,
        "raise_ramp_ms": RAISE_RAMP_MS,
        "approach_speed_ramp_ms": APPROACH_SPEED_RAMP_MS,
        "stair_goal_m": 0.25,
        "return_height_m": list(HEIGHT_040_BOUNDS_M),
        "return_ready_ms": RAISE_READY_MS,
        "ready_forward_abs_mps": READY_VX_MPS,
        "ready_tilt_abs_rad": READY_TILT_RAD,
        "ready_omega_abs_rad_s": READY_OMEGA_RAD_S,
        "main_wheel_min_N": MAIN_WHEEL_MIN_N,
        "main_weight_fraction": MAIN_WEIGHT_FRACTION,
        "main_support_share": MAIN_SUPPORT_SHARE,
        "main_catch_ms": 60,
        "auxiliary_grace_ms": 40,
        "minimum_tread_margin_m": MIN_TREAD_MARGIN_M,
        "riser_contact_threshold_N": 5.0,
        "flat_control_fraction": 0.10,
        "final_true_support_ms": 500,
        "minimum_first_impacts": MIN_IMPACTS,
        "minimum_flat_episodes": MIN_FLAT_EPISODES,
        "minimum_impact_coverage": MIN_IMPACT_COVERAGE,
        "maximum_unsafe_fraction": MAX_UNSAFE_FRACTION,
        "maximum_flat_false_detection_fraction": MAX_FALSE_DETECTION_FRACTION,
        "review_every_updates": REVIEW_UPDATES,
        "consecutive_confirmations": CONFIRMATIONS,
        "training_only": True,
    }


def stages():
    return tuple(
        {**asdict(stage), "spawn_edge_distance_m": list(stage.spawn_edge_distance_m)}
        for stage in STAGES
    )


def review(
    level,
    *,
    ended,
    first_impacts,
    returned_and_raised,
    complete_relays,
    unsafe,
    flat_ended,
    flat_false_detections,
):
    """Gate the current lesson on real encounters, not on successful detections."""
    stage = STAGES[level]
    if not (
        0 <= complete_relays <= returned_and_raised <= first_impacts <= ended
        and 0 <= unsafe <= ended
        and 0 <= flat_false_detections <= flat_ended <= ended - first_impacts
    ):
        raise ValueError("Inconsistent Stair relay outcome counts")
    if (
        first_impacts < MIN_IMPACTS
        or first_impacts / (ended - flat_ended) < MIN_IMPACT_COVERAGE
        or flat_ended < MIN_FLAT_EPISODES
    ):
        return "UNKNOWN"
    successes = returned_and_raised if stage.gate == "motion_return_and_raise" else complete_relays
    return (
        "PASSED"
        if successes / first_impacts >= stage.minimum_fraction
        and unsafe / ended <= MAX_UNSAFE_FRACTION
        and flat_false_detections / flat_ended <= MAX_FALSE_DETECTION_FRACTION
        else "FAILED"
    )


def reward_fields():
    """The first tread gets a different finish objective than the last tread."""
    return {
        "support_widths": {"height_m": [0.07, 0.025], "tilt_rad": [0.25, READY_TILT_RAD]},
        "first_tread_stop_widths_mps": [0.50, READY_VX_MPS],
        "loss_of_buffer_widths_m": [0.20, 0.05],
        "per_second": {"time": -0.35, "auxiliary_body_weight": -0.8, "buffer_loss": -1.1},
        "first_tread_awards": {"catch": 0.8, "return": 1.0, "stable_raise": 3.0},
        "final_dwell_award": 8.0,
        "unsafe_end": -5.0,
    }


class RaiseGate:
    """Operator command after the first C adoption. This cannot switch owners."""

    def __init__(self, rows, *, device):
        self.return_ms = torch.full((rows,), -1, dtype=torch.long, device=device)
        self.ready_since = self.return_ms.clone()
        self.last_tick = self.return_ms.clone()
        self.release_ms = self.return_ms.clone()

    def reset(self, rows):
        for history in (self.return_ms, self.ready_since, self.last_tick, self.release_ms):
            history[rows] = -1

    def step(
        self,
        now_ms,
        *,
        first_motion_adoption,
        motion_owns,
        feedback_fresh,
        adopted_height_m,
        wheel_to_root_m,
        estimated_wheel_N,
        estimated_vx,
        tilt_rad,
        angular_rate_rad_s,
        nominal_weight_N,
        approach_command_mps,
    ):
        self.return_ms.masked_fill_(
            first_motion_adoption & motion_owns & (self.return_ms < 0), now_ms
        )
        returned = self.return_ms >= 0
        raise_elapsed_ms = torch.where(returned, now_ms - self.return_ms, 0)
        ramp = (raise_elapsed_ms / RAISE_RAMP_MS).clamp(0, 1)
        requested_height = 0.25 + 0.15 * ramp
        valid = (
            returned
            & (raise_elapsed_ms >= RAISE_RAMP_MS)
            & motion_owns
            & feedback_fresh
            & ((adopted_height_m - 0.40).abs() <= 1e-6)
            & (wheel_to_root_m >= HEIGHT_040_BOUNDS_M[0]).all(-1)
            & (wheel_to_root_m <= HEIGHT_040_BOUNDS_M[1]).all(-1)
            & (estimated_wheel_N >= MAIN_WHEEL_MIN_N).all(-1)
            & (estimated_wheel_N.sum(-1) >= MAIN_WEIGHT_FRACTION * nominal_weight_N)
            & (estimated_vx.abs() <= READY_VX_MPS)
            & (tilt_rad.abs() <= READY_TILT_RAD).all(-1)
            & (angular_rate_rad_s.norm(dim=-1) <= READY_OMEGA_RAD_S)
        )
        continuous = (self.last_tick == now_ms - 5) & (self.ready_since >= 0)
        self.ready_since.copy_(
            torch.where(~valid, -1, torch.where(continuous, self.ready_since, now_ms))
        )
        newly_released = (
            valid & ((now_ms - self.ready_since) >= RAISE_READY_MS) & (self.release_ms < 0)
        )
        self.release_ms.masked_fill_(newly_released, now_ms)
        self.last_tick.fill_(now_ms)
        # After releasing, accelerate normally. Do not use the range or a second
        # impact to meddle with C's decision. The caller owns the episode timeout.
        speed_ramp = ((now_ms - self.release_ms) / APPROACH_SPEED_RAMP_MS).clamp(0, 1)
        return (
            requested_height,
            approach_command_mps * speed_ramp * (self.release_ms >= 0),
            newly_released,
        )


def support_quality(
    wheel_tread_N, other_up_N, body_weight_N, height_error_m, tilt_rad, vx, *, first
):
    """Actual loads on the same tread. Use only in reward/score, never in C feedback."""
    total = wheel_tread_N.sum(-1)
    share = total / (total + other_up_N).clamp_min(1e-6)
    enough = (
        (wheel_tread_N >= MAIN_WHEEL_MIN_N).all(-1)
        & (total >= MAIN_WEIGHT_FRACTION * body_weight_N)
        & (share >= MAIN_SUPPORT_SHARE)
    )
    soft_load = (
        (wheel_tread_N.amin(-1) / MAIN_WHEEL_MIN_N).clamp(0, 1)
        * (total / (MAIN_WEIGHT_FRACTION * body_weight_N)).clamp(0, 1)
        * (share / MAIN_SUPPORT_SHARE).clamp(0, 1)
    )
    quality = (
        soft_load
        * wide_narrow(height_error_m, (0.07, 0.025))
        * wide_narrow(tilt_rad.abs().amax(-1), (0.25, READY_TILT_RAD))
    )
    if first:
        quality *= wide_narrow(vx, (0.50, READY_VX_MPS))
    return enough, quality
