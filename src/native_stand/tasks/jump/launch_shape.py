"""Bounded bilateral launch and aerial shape credit for the existing actuator."""

PROFILE = "jump_isaac_launch_shape_v1"
REWARD = "jump_stationary_launch_shape_reward_v6"
CRITIC = "jump_isaac_launch_shape_critic_v3"
LENGTH_SYMMETRY_M = 0.025
SWING_SYMMETRY_RAD = 0.15
RISE_REWARD_FLOOR_M = 0.08
BEST = (
    "entry_left_leg_m",
    "entry_right_leg_m",
    "compressed",
    "tuck",
    "best_guide_gap_m",
    "length_asymmetry_peak_m",
    "swing_asymmetry_peak_rad",
)


def enabled(job):
    value = job.assets.get("jump_launch_shape")
    if value not in (None, PROFILE):
        raise ValueError("Unknown Jump launch shape profile")
    return value is not None


def effective_effort(tau, dq, extension_rate, load_fraction, clip, minimum):
    """Credit per motor only for useful positive work; use the weaker leg."""
    motor = clip(abs(tau) / 40.0) * clip(tau * dq / 20.0)
    side = motor.mean(-1) * clip(extension_rate / 0.10) * clip(load_fraction / 0.15)
    return minimum(side)


def air_quality(gap, absolute_clearance, longer_leg, air_leg, swing, rise, tilt, clip):
    """Simultaneous wheel/guide, tuck and rearward shape, gated by true lift."""
    near_guide = clip((0.17 - abs(gap)) / 0.16)
    tuck = clip((0.28 - longer_leg) / (0.28 - air_leg))
    backward = clip(-swing / 0.9)
    return (
        (0.7 * near_guide + 0.2 * tuck + 0.1 * backward)
        * clip((absolute_clearance - 0.005) / 0.075)
        * clip(rise / 0.02)
        * clip((0.35 - tilt) / 0.25)
    )
