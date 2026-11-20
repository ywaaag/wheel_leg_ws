"""The additional tuck reach depends only on policy clock and the current raw action."""

import torch

from .spec import (
    APPROACH_HEIGHT,
    CENTER_HOLD_SECONDS,
    CENTER_RAMP_SECONDS,
    CHANNELS,
    INTERFACE,
    STAND_HEIGHT,
    TARGET_BLEND_SECONDS,
    TUCK_ACTION,
)

FULL_REACH_UNTIL_S = 0.25
BASE_REACH_FROM_S = 0.55
EXTRA_REACH_RAD = 0.10
START_ABOVE = 0.50


def smoothstep(value):
    value = value.clamp(0, 1)
    return value.square() * (3 - 2 * value)


def tuck_offset(clipped_legs, age_s):
    """Per-side coordination; the old rearward-plus-extension action stays identical."""
    pair = clipped_legs.reshape(-1, 2, 2)
    hip, active = pair.unbind(-1)
    direction = hip.new_tensor((1.0, -1.0))
    band = 1 - START_ABOVE
    coordinated = smoothstep((hip * direction - START_ABOVE) / band) * smoothstep(
        (active - START_ABOVE) / band
    )
    scale = 1 - smoothstep((age_s - FULL_REACH_UNTIL_S) / (BASE_REACH_FROM_S - FULL_REACH_UNTIL_S))
    extra = EXTRA_REACH_RAD * coordinated * scale[:, None]
    return torch.stack((extra * direction, extra), -1).flatten(1)


def output_contract(center_definition, action_version):
    result = {
        "action_version": action_version,
        "input_version": INTERFACE,
        "output_order_model": list(CHANNELS),
        "leg_halfwidth_rad": 0.50,
        "wheel_halfwidth_rad_s": 80.0,
        "center_definition": center_definition,
        "center_schedule": {
            "entry_m": APPROACH_HEIGHT,
            "standing_m": STAND_HEIGHT,
            "hold_s": CENTER_HOLD_SECONDS,
            "ramp_s": CENTER_RAMP_SECONDS,
            "height_reference": "root_relative_to_support_surface",
        },
        "handoff_blend_seconds": TARGET_BLEND_SECONDS,
        "previous_source": "actual_locally_adopted_target",
    }
    if action_version == TUCK_ACTION:
        result["coordinated_tuck"] = {
            "extra_reach_rad": EXTRA_REACH_RAD,
            "max_leg_halfwidth_rad": 0.50 + EXTRA_REACH_RAD,
            "positive_coordinates": [1, 1, -1, 1],
            "both_side_coordinates_above": START_ABOVE,
            "age_s_full_through": FULL_REACH_UNTIL_S,
            "age_s_base_from": BASE_REACH_FROM_S,
            "envelope": "product of per-side smoothsteps times the decreasing age smoothstep",
        }
    return result
