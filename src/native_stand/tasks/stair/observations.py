"""Stair policy gets the delayed proprioceptive frame plus local task state."""

import torch

from .spec import (
    APPROACH_HEIGHT,
    CENTER_HOLD_SECONDS,
    CENTER_RAMP_SECONDS,
    FRAME_DIM,
    STAIR_SECONDS,
    STAND_HEIGHT,
)

ACTOR_FIELDS = (
    ("v4_motion22_proprio_with_adopted_previous", FRAME_DIM),
    ("stair_age_over3s", 1),
    ("center_height_over0p5m", 1),
    ("stand_goal_over0p5m", 1),
)

PRIVILEGED_FIELDS = (
    ("contact_latched", 1, 1.0),
    ("wheel_bottom_rel_tread_m", 2, 0.20),
    ("wheel_rear_rel_edge_m", 2, 0.30),
    ("wheel_top_N", 2, 100.0),
    ("wheel_riser_N", 2, 100.0),
    ("leg_length_m", 2, 0.40),
    ("leg_rear_m", 2, 0.40),
    ("body_height_rel_tread_m", 1, 0.50),
    ("wheel_up_N", 2, 100.0),
    ("stand_dwell_s", 1, 0.50),
    ("impact_lengths_m", 2, 0.40),
    ("impact_rear_m", 2, 0.40),
    ("impact_wheel_bottom_m", 2, 0.20),
    ("impact_wheel_load_N", 2, 100.0),
    ("completed_progress_by_wheel", 12, 1.0),
    ("handoff_adopted_legs_rad", 4, 1.5),
    ("handoff_adopted_wheels_rad_s", 2, 100.0),
    ("stand_roll_pitch_rms_rad", 2, 0.20),
    ("tuck_lift_by_wheel", 2, 1.0),
    ("crossed", 1, 1.0),
)


def center_height(age_s):
    # Stay at the entry center during the initial catch; smooth ramp toward
    # standing at the same physical height definition used by Motion.
    phase = ((age_s - CENTER_HOLD_SECONDS) / CENTER_RAMP_SECONDS).clamp(0, 1)
    return APPROACH_HEIGHT + (STAND_HEIGHT - APPROACH_HEIGHT) * phase


def actor_input(motion_proprio, time_since_handoff_s, height_m, *, stand_goal_m=STAND_HEIGHT):
    context = torch.stack(
        (
            time_since_handoff_s.clamp(0, STAIR_SECONDS) / STAIR_SECONDS,
            height_m / 0.50,
            torch.full_like(height_m, stand_goal_m / 0.50),
        ),
        dim=-1,
    )
    return torch.cat((motion_proprio[:, :FRAME_DIM], context), dim=-1)


def critic_input(v4_causal, stair_actor, values):
    extra = [
        values[name].reshape(len(stair_actor), width).to(stair_actor) / scale
        for name, width, scale in PRIVILEGED_FIELDS
    ]
    return torch.cat((v4_causal, stair_actor[:, FRAME_DIM:], *extra), dim=-1)
