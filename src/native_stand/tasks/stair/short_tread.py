"""Independent Stair preparation: physical reward and paired route evaluation design."""

import re
from pathlib import PurePosixPath

from . import firmware_relay as relay

ASSET = "stair_short_tread_preparation"
COURSE = "stair020_independent_short_tread_v1"
REWARD = "stair020_underbody_catch_short_tread_v1"
FIRST_TREAD_SLACK_M = 0.03
FIRST_TREAD_DRIFT_COST_PER_M = 4.0
FIRST_TREAD_DRIFT_COST_MAX = 3.0
CATCH_MS = 60
CONFIRM_MS = 500


def first_tread_drift_cost(advance_m):
    """Cost at forward high-water since catch; charge only the increase while Stair owns."""
    return min(
        FIRST_TREAD_DRIFT_COST_MAX,
        FIRST_TREAD_DRIFT_COST_PER_M * max(0.0, advance_m - FIRST_TREAD_SLACK_M),
    )


def reward_fields():
    return {
        "base_reward": "stair020_rolling_edge_catch025_v5",
        "actual_stair_adoption_only": True,
        "underbody_catch": {
            "dwell_ms": CATCH_MS,
            "wheel_fore_offset_abs_m": 0.10,
            "min_each_wheel_N": relay.MAIN_WHEEL_MIN_N,
            "min_sum_fraction_of_body_weight": relay.MAIN_WEIGHT_FRACTION,
            "min_fraction_of_all_upward_support": relay.MAIN_SUPPORT_SHARE,
            "award_max": 0.8,
            "clear_to_catch_wide_narrow_s": [0.35, 0.12],
        },
        "first_tread_drift_route_1": {
            "coordinate": "whole_body_front_projected_along_tread",
            "from": "first_continuous_underbody_catch",
            "until": "first_actual_motion_adoption_or_terminal",
            "aggregate": "forward_high_water_increment",
            "slack_m": FIRST_TREAD_SLACK_M,
            "cost_per_m": FIRST_TREAD_DRIFT_COST_PER_M,
            "max_cost": FIRST_TREAD_DRIFT_COST_MAX,
        },
    }


def design():
    return {
        "learning": "stair_actor_only_initialization_new_stair_critic_and_adam",
        "budget": "new_independent_stair_authorization",
        "runtime_admission": "new_frozen_motion_pair_and_route_qualification_required",
        "controller": "firmware_c",
        "rise_m": 0.20,
        "tread_width_m": 5.0,
        "final_tread_m": 5.0,
        "actual_impact_speed_bin_edges_mps": [1.0, 1.3, 1.6, 1.9, 2.2],
        "first_riser_min_per_speed_bin": 8,
        "second_5m_min_per_speed_bin": 8,
        "second_short_min_per_low_speed_bin": 8,
        "short_low_speed_bins_mps": [[1.0, 1.3], [1.3, 1.6]],
        "min_first_true_impacts": relay.MIN_IMPACTS,
        "min_matching_flat_episodes": relay.MIN_FLAT_EPISODES,
        "independent_windows_to_promote": relay.CONFIRMATIONS,
        "review_every_updates": relay.REVIEW_UPDATES,
        "max_unsafe_fraction": relay.MAX_UNSAFE_FRACTION,
        "max_flat_false_detection_fraction": relay.MAX_FALSE_DETECTION_FRACTION,
        "max_impact_to_confirmation_ms": 1000,
        "true_stable_support_ms": CONFIRM_MS,
        "route_comparison": {
            "same_seeds_and_weights": True,
            "min_tread_margin_m": relay.MIN_TREAD_MARGIN_M,
            "route_1": "first_stair_catch_motion_raise_to_040_then_second_approach",
            "route_2": "same_stair_actor_holds_through_second_riser_then_c_returns_motion",
            "route_2_requires": "explicit_c_mode_and_causal_second_impact_rearm",
            "route_2_eligible_when": "route_1_measured_clearance_below_raise_and_runup_need",
        },
    }


def validate_preparation(job):
    refs_key = "comparison_sources"
    value = job.assets.get(ASSET)
    if (
        job.assets.get("preparation_only") is not True
        or job.limits.smoke_updates != 0
        or job.limits.formal_updates != 0
        or relay.RUNTIME in job.assets
        or relay.ASSET in job.assets
        or not isinstance(value, dict)
        or {key: item for key, item in value.items() if key != refs_key} != design()
    ):
        raise ValueError("Independent short-tread design is a zero-update preparation only")
    refs = value.get(refs_key)
    if not isinstance(refs, dict) or refs.keys() != {
        "stair_start",
        "motion_approach",
        "motion_receive_paired_actor",
        "selection_evidence",
    }:
        raise ValueError(
            "Independent short-tread preparation needs its fixed comparison identities"
        )
    for ref in refs.values():
        if not isinstance(ref, dict) or ref.keys() != {"data_relative_file", "sha256"}:
            raise ValueError("Short-tread reference shape differs")
        name, digest = ref["data_relative_file"], ref["sha256"]
        if not isinstance(name, str) or not isinstance(digest, str):
            raise ValueError("Short-tread reference types differ")
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.name
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError("Short-tread references need a data-relative path and SHA256")
