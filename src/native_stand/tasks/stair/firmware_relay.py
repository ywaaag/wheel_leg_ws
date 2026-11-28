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
RUNTIME = "stair_firmware_runtime"
PAIRED = "stair_motion_paired_v1"
PAIRED_COVERAGE = "stair_motion_paired_approach_coverage_v2"
PAIRED_REPAIR = "stair_motion_paired_full_after_coverage_v1"
PAIRED_FLAT_GUARD = "stair_motion_paired_flat_projection_isolation_v3"
PAIRED_FLAT_REPAIR = "stair_motion_paired_full_after_flat_projection_v1"
PAIRED_REHEARSAL_PLANE = "stair_motion_paired_native_rehearsal_plane_v4"
PAIRED_PLANE_REPAIR = "stair_motion_paired_full_after_rehearsal_mesh_fault_v1"
PAIRED_FLAT_DETECTION = "stair_motion_paired_terminal_flat_detection_v5"
PAIRED_DETECTION_REPAIR = "stair_motion_paired_full_after_flat_false_adoption_v1"
PAIRED_REPAIRS = (PAIRED_REPAIR, PAIRED_FLAT_REPAIR, PAIRED_PLANE_REPAIR, PAIRED_DETECTION_REPAIR)
PAIRED_VERSIONS = (
    PAIRED,
    PAIRED_COVERAGE,
    PAIRED_FLAT_GUARD,
    PAIRED_REHEARSAL_PLANE,
    PAIRED_FLAT_DETECTION,
)
MOTION_CRITIC = "motion_stair_shared_causal511_v1"
MOTION_CRITIC_DIM = 511
CONTINUATION = "stair_rolling_firmware_relay_new_grant_v1"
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


def paired_recipe(version=PAIRED):
    if version not in PAIRED_VERSIONS:
        raise ValueError("Unknown paired Stair contract")
    recipe = {
        "version": version,
        "motion_critic": MOTION_CRITIC,
        "motion_actor_lr": 1.0e-5,
        "motion_source_KL": "frozen_bank_only",
        "matched_flat_fraction": 0.10,
        "motion_rehearsal_fraction": 0.20,
        "motion_rehearsal_xy": [[0, 0], [3.6, 0], [-3.6, 0], [0, 2], [0, -2]],
        "max_empty_rollouts": 24,
        "budget_unit": "one_completed_update_of_each_learner",
    }
    if version != PAIRED:
        recipe.update(
            frozen_first_approach_every=4,
            frozen_approach_excluded_from_promotion=True,
            motion_reward_reference="tracking_cost_with_matched_handoff_bonus",
            motion_gae_boundary="first_actual_stair_adoption_on_each_riser",
        )
    if version == PAIRED_FLAT_GUARD:
        recipe["flat_spin_projection_isolation"] = {
            "max_per_update": 1,
            "maximum_excess_m": 0.001,
            "maximum_flagged_wheel_load_N": 2.0,
            "invalid_transition_bootstrap": "pre_action_value",
        }
    if version in (PAIRED_REHEARSAL_PLANE, PAIRED_FLAT_DETECTION):
        recipe["rehearsal_ground"] = "native_plane"
    if version == PAIRED_FLAT_DETECTION:
        recipe["matched_flat_false_detection"] = "terminal_on_c_detection"
    return recipe


def paired_cohort_counts(size, recipe):
    matched = min(size - 1, max(1, round(size * recipe["matched_flat_fraction"])))
    rehearsal = round(size * recipe["motion_rehearsal_fraction"]) if size >= 8 else 0
    return size - matched - rehearsal, matched, rehearsal


def motion_reward(
    *, command, height, vx, yaw, angles, tilt_speed, load, weight, legs, flat, tracking_cost=False
):
    """10 ms reward density for the adopted Motion action; all inputs are actual."""
    h = wide_narrow(height - command[:, 2], (0.065, 0.022))
    x = wide_narrow(vx - command[:, 0], (0.85, 0.25))
    w = wide_narrow(yaw - command[:, 1], (1.0, 0.25))
    posture = wide_narrow(angles.abs().amax(-1), (0.20, 0.05236))
    support = (load.amin(-1) / MAIN_WHEEL_MIN_N).clamp(0, 1)
    support *= (load.sum(-1) / (MAIN_WEIGHT_FRACTION * weight)).clamp(0, 1)
    symmetric = flat & (command[:, 1].abs() <= 0.02)
    symmetry = torch.where(
        symmetric,
        wide_narrow((legs[:, :2] - legs[:, 2:]).abs().amax(-1), (0.16, 0.06)),
        0.0,
    )
    density = (
        2.6 * x
        + 0.65 * w
        + 2.5 * h
        + 1.2 * posture
        + 0.8 * support
        + 0.40 * symmetry
        - 0.20 * tilt_speed.clamp(0, 4)
    )
    if tracking_cost:
        # End of the approach is a real task boundary. A positive living
        # reward would favor getting more steps by arriving late or not at all.
        density = density - (7.75 + 0.40 * symmetric)
    return density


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


class RelayEpisode:
    """Episode evidence stands apart from C ownership and receives only physical truth."""

    def __init__(self, rows, device, level):
        self.level = level
        self.second = STAGES[level].risers == 2
        self.depth = STAGES[level].first_tread_m
        self.clock = torch.zeros(rows, device=device, dtype=torch.long)
        self.hit = self.clock.new_zeros((rows, 2), dtype=torch.bool)
        self.matched_detection = torch.zeros_like(self.hit)
        self.adopted = torch.zeros_like(self.hit)
        self.caught = torch.zeros_like(self.hit)
        self.catch_dwell = torch.zeros_like(self.clock)
        self.support_dwell = torch.zeros_like(self.clock)
        self.ready = self.clock.bool().clone()
        self.raised = self.ready.clone()
        self.complete = self.ready.clone()
        self.false_flat = self.ready.clone()
        self.premature = self.ready.clone()
        self.started_second = self.ready.clone()
        self.ended = self.clock.new_zeros((len(STAGES), len(FIELDS)))
        self.frozen_ended = torch.zeros_like(self.ended)

    def reset(self, ids):
        for name, value in vars(self).items():
            if torch.is_tensor(value) and name not in ("ended", "frozen_ended"):
                value[ids] = 0

    def contacts(self, first, second, *, active, second_obstruction):
        self.hit[:, 0] |= active & first
        self.hit[:, 1] |= active & second
        self.premature |= active & second_obstruction & ~self.started_second

    def c_event(self, detected, adopted, *, is_flat):
        self.false_flat |= detected & is_flat
        k = self.started_second.long()[:, None]
        same_riser = k == self.clock.new_tensor([0, 1])
        self.matched_detection |= detected[:, None] & same_riser & self.hit
        self.adopted |= adopted[:, None] & same_riser & self.matched_detection

    def sample(self, sample, *, active, stair_owns, returns):
        second = self.started_second
        self.clock.add_(active)
        active_hit = (self.hit[:, 0] & ~second) | (self.hit[:, 1] & second)
        wheel_N = sample["wheel_top_N"].clamp_min(0)
        other_N = sample["other_up_N"].clamp_min(0)
        height = sample["body_height_rel_tread_m"]
        angles = sample["angles_rad"]
        vx = sample["speed_forward_mps"]
        centre = sample["wheel_fore_offset_m"].abs().amax(-1) <= 0.10
        geom = (sample["wheel_rear_rel_edge_m"] >= -0.005).all(-1)
        geom &= (sample["wheel_bottom_rel_tread_m"] >= -0.01).all(-1)
        good_load, settle = support_quality(
            wheel_N, other_N, sample["body_weight_N"], height - 0.25, angles, vx, first=False
        )
        planted = active & active_hit & good_load & geom
        still = vx.abs() <= READY_VX_MPS
        pose = (angles.abs() <= READY_TILT_RAD).all(-1)
        angular = sample["angular_speed_rad_s"] <= READY_OMEGA_RAD_S
        whole = sample["whole_rear_rel_edge_m"] >= 0.0
        room = (sample["whole_rear_rel_edge_m"] >= MIN_TREAD_MARGIN_M) & (
            sample["whole_front_rel_edge_m"] <= self.depth - MIN_TREAD_MARGIN_M
        )
        first_return = (returns >= 1) & ~second
        self.ready.copy_(
            planted
            & first_return
            & room
            & centre
            & pose
            & angular
            & still
            & (height >= HEIGHT_040_BOUNDS_M[0])
            & (height <= HEIGHT_040_BOUNDS_M[1])
        )
        final = (
            planted
            & second
            & (returns >= 2)
            & whole
            & centre
            & pose
            & angular
            & ((height - 0.25).abs() <= 0.025)
            & (vx >= -0.10)
            & (vx <= 2.50)
            & ((sample["planar_speed_mps"].square() - vx.square()).clamp_min(0) <= 0.25**2)
        )
        self.support_dwell.copy_(torch.where(final, self.support_dwell + 1, 0))
        self.complete |= (
            self.raised & self.adopted[:, 1] & (returns >= 2) & (self.support_dwell >= 500)
        )

        # The first step pays for quiet centred grip before the C dwell finishes.
        # Asymmetric one-wheel pulses and pushing into the second riser earn no stop reward.
        local_stop = settle * wide_narrow(vx, (0.50, READY_VX_MPS))
        buffer_loss = (
            sample["whole_front_rel_edge_m"] - (self.depth - MIN_TREAD_MARGIN_M)
        ).clamp_min(0)
        self.catch_dwell.copy_(torch.where(planted & stair_owns & centre, self.catch_dwell + 1, 0))
        caught_now = self.catch_dwell >= 60
        catch = torch.stack((caught_now & ~second, caught_now & second), -1)
        first_catch = (catch & ~self.caught).any(-1)
        self.caught |= catch
        dense = 2.0 * local_stop * planted * ~second - 0.35 * active_hit
        dense -= 1.1 * (buffer_loss / 0.05).clamp(0, 1) * planted * ~second
        return torch.where(active, 0.001 * dense, 0) + 0.8 * first_catch

    def raised_and_released(self, release):
        matched = release & self.ready & self.adopted[:, 0] & ~self.premature
        self.raised |= matched
        self.started_second |= release & self.second
        self.catch_dwell.masked_fill_(release, 0)
        return matched

    def record(self, *, done, unsafe, flat, frozen=None):
        values = (
            done,
            done & self.hit[:, 0],
            done & self.matched_detection[:, 0],
            done & self.adopted[:, 0],
            done & self.raised,
            done & self.complete,
            done & unsafe,
            done & flat,
            done & flat & self.false_flat,
        )
        values = torch.stack(values, -1)
        if frozen is not None:
            self.frozen_ended[self.level].add_((values & frozen[:, None]).sum(0))
            values = values & ~frozen[:, None]
        self.ended[self.level].add_(values.sum(0))

    def drain_counts(self):
        rows = self.ended.cpu().tolist()
        self.ended.zero_()
        return rows

    def drain_frozen_counts(self):
        rows = self.frozen_ended.cpu().tolist()
        self.frozen_ended.zero_()
        return rows
