"""Versioned contract for the independent Stair 2A causal Teacher."""

from math import pi

from native_stand.tasks.motion.execution_limits import MotorLimits

from . import phase2_lift

ACTION = "stair_phase2a_physical022_v1"
ACTOR = "stair_phase2a_causal47_v1"
CRITIC = "stair_phase2a_causal84_v1"
KIND = "stair_phase2a_physical"
REWARD = "stair020_phase2a_vertical_catch_v1"
PLACEMENT_REWARD = "stair020_phase2a_productive_lift_v2"
SUPPORT_REWARD = "stair020_phase2a_support_priority_v3"
COURSE = "stair020_phase2a_wide_course_v1"
ASSET = "stair_phase2a_teacher"
BALANCE = "stair_phase2a_settled_balance_v1"
SUPPORT_GRANT = "stair_phase2a_support_priority_grant_v1"
REVIEW_ONLY = "stair_phase2a_advisory_reviews_v1"
ACTOR_DIM, CRITIC_DIM = 47, 84
STAND_HEIGHT = 0.22
CENTER = (0.641, 0.641, -0.641, 0.641)
# 20 cm fixed-weight feasibility control: wheel-centre target rear 81 mm,
# down 168 mm, mirrored on both sides, nominal wheel request -30 rad/s.
PLACEMENT_START_TARGET = (0.98722024, 0.08861808, -30.0, -0.98722024, 0.08861808, -30.0)
MEAN_RANGE = (-0.10, 0.707)
DIFFERENCE_RANGE = (-0.50, 0.50)
TORQUE_LIMITS = MotorLimits().caps
HOLD_MS = (350, 400, 450)
TIMEOUT_MS = (650, 1000)
MILESTONES_MS = (10, 25, 50)
MILESTONE_FRACTIONS = (0.20, 0.30, 0.50)
# Net gap reference for the bound native contact geometry (see CPU evidence).
# Must be checked on the loaded plant before the independent physical score.
CONTACT_REFERENCE = "phase2a_isaac_wheel_net_gap_v1"
REAR_MARGIN = 0.05
GAP_LIMIT = 0.005
HOLD_HEIGHT = (0.20, 0.23)
MAX_SWING = pi / 4
MIN_BUCKET_HITS, MIN_SIDE_HITS = 96, 12
SPEED_BOUNDS = (1.2, 1.6, 1.9, 2.2)
COMMAND_SPEED_RANGE = (1.18, 2.48)
COMMAND_YAW_RANGE = (-0.12, 0.12)
REVIEW_THRESHOLDS = (
    (0.95, 0.05, 0.65, 0.55),
    (0.98, 0.02, 0.80, 0.70),
    (0.98, 0.02, 0.85, 0.80),
)
LEVELS = tuple(
    ("stood", (0.70, 2.55 if level < 2 else 2.65), dr, REVIEW_THRESHOLDS[level][2])
    for level, dr in enumerate((0.0, 0.10, 0.25))
)
SPEED_KEYS = ("speed_12_16", "speed_16_19", "speed_19_22")
BUCKET_FIELDS = (
    "impact",
    "crossed",
    "guard",
    "stood",
    "joint_pass",
    "left",
    "right",
    "together",
    "load10",
    "load25",
    "load50",
)
RETURN_GROUPS = ("blocked", "tucked_only", "preclear_protection", "clear_without_hold", "stood")
METRICS = {
    "clear_ms": (5.0, 131),
    "preclear_rear_m": (0.005, 100),
    "preclear_tip_rad_s": (0.1, 100),
    "impact_to_load_ms": (10.0, 101),
    "postload_height_m": (0.005, 100),
    "com_drop_m": (0.005, 100),
    "com_rise_m": (0.005, 100),
    "net_air_m": (0.001, 100),
    "adoption_ms": (1.0, 51),
}
HIST_FIELDS = tuple(f"{key}_hist_{i}" for key, (_, n) in METRICS.items() for i in range(n))
TERM_WEIGHTS = {
    "lift_highwater": 2.6,
    "clear_highwater": 0.65,
    "rear_sweep": -3.0,
    "active_extension": -2.0,
    "tip_rate": -2.2,
    "pitch": -0.8,
    "roll": -0.6,
    "asymmetry": -0.25,
    "time": -0.70,
    "build_support": 3.0,
    "net_air": -5.0,
    "net_air_event": -0.15,
    "com_motion": -2.0,
    "nonmain_load": -1.0,
    "forward_speed": -1.6,
    "forward_accel": -0.55,
    "front_peak": -0.80,
    "rear_reserve": -2.0,
    "rear_speed": -0.8,
    "front_excess": -0.5,
    "hold_quality": 2.5,
    "support_loss": -1.2,
    "yaw_drift": -0.4,
    "lateral_speed": -0.4,
    "load_milestones": 4.0,
    "terminal_success": 1.0,
    "terminal_guard": -4.0,
    "terminal_missed": -2.0,
}
WEIGHTS = tuple(TERM_WEIGHTS.values())
PLACEMENT_WEIGHTS = tuple({**TERM_WEIGHTS, "clear_highwater": 3.75}.values())
SUPPORT_TERM_WEIGHTS = {
    **TERM_WEIGHTS,
    "clear_highwater": 1.35,
    "build_support": 8.0,
    "nonmain_load": -2.0,
    "hold_quality": 12.0,
    "load_milestones": 6.0,
    "terminal_success": 6.0,
    "terminal_guard": -13.0,
    "terminal_missed": -3.0,
    "support_deficit": -2.25,
}
REWARD_MARGIN = 0.50
APPROVED_UPDATES = 1000
SUPPORT_UPDATES = 10_000
ENGINEERING_UPDATES = 3
CHECKPOINT_REVIEWS = (100, 300, 500)


def reward_weights(version):
    if version == SUPPORT_REWARD:
        return tuple(SUPPORT_TERM_WEIGHTS.values())
    return PLACEMENT_WEIGHTS if version == PLACEMENT_REWARD else WEIGHTS


def reward_fields(version=REWARD):
    fields = {
        "term_names": list(SUPPORT_TERM_WEIGHTS if version == SUPPORT_REWARD else TERM_WEIGHTS),
        "true_hit_min_N": 5.0,
        "first_adoption_ms": [15, 40],
        "load_dwell_ms": list(MILESTONES_MS),
        "load_thresholds": [2.0, 0.60, 0.70],
        "rear_margin_m": REAR_MARGIN,
        "hold_ms": list(HOLD_MS),
        "hold_height_m": list(HOLD_HEIGHT),
        "net_air_m": GAP_LIMIT,
        "deadlines_ms": list(TIMEOUT_MS),
        "reward_order_margin": REWARD_MARGIN,
        "firmware_c": False,
    }
    if version in (PLACEMENT_REWARD, SUPPORT_REWARD):
        fields.update(
            productive_shorten_m=phase2_lift.SHORTEN_M,
            upright_pitch_scale_rad=phase2_lift.PITCH_RAD,
            forward_tip_scale_rad_s=phase2_lift.TIP_RAD_S,
            placement_start_bottom_m=phase2_lift.BOTTOM_START_M,
            placement_start_rear_m=phase2_lift.REAR_START_M,
            nonmain_load_share=phase2_lift.NONMAIN_LOAD_SHARE,
            nonmain_load_scale=phase2_lift.NONMAIN_LOAD_SCALE,
            nonmain_impulse_linear_coefficient=phase2_lift.NONMAIN_IMPULSE_COEFFICIENT,
            executed_extension_tolerance_m=phase2_lift.EXTENSION_TOLERANCE_M,
            executed_extension_scale_m=phase2_lift.EXTENSION_SCALE_M,
        )
    if version == PLACEMENT_REWARD:
        fields["early_forward_cost_fraction"] = phase2_lift.EARLY_FORWARD_COST_FRACTION
    if version == SUPPORT_REWARD:
        fields.update(
            post_clear_forward_cost_fraction=phase2_lift.SUPPORT_FORWARD_COST_FRACTION,
            support_credit_partial_cap=phase2_lift.PARTIAL_SUPPORT_CREDIT,
            milestone_time_floor=phase2_lift.SUPPORT_TIMING_FLOOR,
            milestone_after_clear_scale_ms=phase2_lift.SUPPORT_TIMING_MS,
            uncleared_missed_multiplier=phase2_lift.UNCLEARED_MISS_MULTIPLIER,
        )
    return fields


def curriculum_stages():
    return tuple(
        dict(
            spawn_edge_distance_m=list(bounds),
            max_dr_strength=dr,
            true_impacts_per_speed=MIN_BUCKET_HITS,
            impacts_per_side_per_speed=MIN_SIDE_HITS,
            thresholds=dict(zip(("crossed", "guard_max", "stood", "joint_pass"), cut, strict=True)),
        )
        for (_, bounds, dr, _), cut in zip(LEVELS, REVIEW_THRESHOLDS, strict=True)
    )


def asset_contract(version=REWARD, *, advisory=False):
    fields = {
        "version": ACTION,
        "engineering_updates": ENGINEERING_UPDATES,
        "block_ceiling_updates": SUPPORT_UPDATES if version == SUPPORT_REWARD else APPROVED_UPDATES,
        "checkpoint_reviews": list(CHECKPOINT_REVIEWS),
        "contact_reference": CONTACT_REFERENCE,
        "terrain": "20cm_wide_single_step",
    }
    if version in (PLACEMENT_REWARD, SUPPORT_REWARD):
        fields["scratch_output_bias_physical"] = list(PLACEMENT_START_TARGET)
    if advisory or version == SUPPORT_REWARD:
        fields["review_policy"] = REVIEW_ONLY
    return fields


def advisory_reviews(job):
    return job is not None and job.assets.get(ASSET, {}).get("review_policy") == REVIEW_ONLY


def from_settled_placement(job):
    return advisory_reviews(job) and job.reward.version == PLACEMENT_REWARD


def output_contract():
    from native_stand.tasks.motion.encoding import CHANNELS

    return {
        "action_version": ACTION,
        "input_version": ACTOR,
        "decoder": "stair_cubic_with_mirrored_closed_chain_projection_v1",
        "height_reference": "body root above tread",
        "stand_height_command_m": STAND_HEIGHT,
        "center_rad": list(CENTER),
        "center_slope_rad": 0.15,
        "leg_lower_rad": [-1.5] * 4,
        "leg_upper_rad": [1.5] * 4,
        "wheel_scale_rad_s": 100.0,
        "mirror_mean_rad": list(MEAN_RANGE),
        "mirror_half_difference_rad": list(DIFFERENCE_RANGE),
        "output_order_model": list(CHANNELS),
        "raw_action": "physical Gaussian; project the request before V4 interpolation",
        "previous": "actual_adopted_physical_target",
        "effort_limits_nm": list(TORQUE_LIMITS),
    }


def project_targets(physical):
    """Project requests in the same two crank coordinates on both model sides."""
    import torch

    hip_l, active_l, wheel_l, hip_r, active_r, wheel_r = physical.unbind(-1)
    hip = torch.stack((hip_l, -hip_r), dim=-1)
    active = torch.stack((active_l, active_r), dim=-1)
    mean = (0.5 * (hip + active)).clamp(*MEAN_RANGE)
    half_difference = (0.5 * (hip - active)).clamp(*DIFFERENCE_RANGE)
    hip = mean + half_difference
    active = mean - half_difference
    return torch.stack(
        (
            hip[..., 0],
            active[..., 0],
            wheel_l.clamp(-100, 100),
            -hip[..., 1],
            active[..., 1],
            wheel_r.clamp(-100, 100),
        ),
        dim=-1,
    )


def target_leg_length(physical):
    """Planar closed-chain length from adopted crank targets, on the certified branch."""
    import torch

    means = 0.5 * torch.stack(
        (physical[..., 0] + physical[..., 1], -physical[..., 3] + physical[..., 4]), dim=-1
    )
    angle = means + 0.5 * (47.1033888 + 47.1080837) * pi / 180
    return 0.21 * angle.cos() + (0.25**2 - (0.21 * angle.sin()).square()).sqrt()


def validate_job(job):
    from native_stand.tasks.motion.encoding import CHANNELS

    prepared = job.assets.get("preparation_only") is True
    placement = job.reward.version == PLACEMENT_REWARD
    support = job.reward.version == SUPPORT_REWARD
    continuation = from_settled_placement(job)
    reward_version = job.reward.version
    balance = job.assets.get(BALANCE)
    limit = job.limits.formal_updates
    if (
        (job.task, job.algorithm, job.backend, job.model.kind) != ("stair", "ppo", "isaac", "mlp")
        or (
            job.model.interface,
            job.model.critic_privileged_version,
            job.model.action_version,
            job.model.actor_input,
            job.model.critic_input,
        )
        != (ACTOR, CRITIC, ACTION, 47, 84)
        or job.model.actor_hidden_dims != (256, 256, 128)
        or job.model.critic_hidden_dims != (512, 256, 128)
        or (
            job.observation.frame_dim,
            job.observation.actor_dim,
            job.observation.critic_dim,
            job.observation.leg_input_scale_rad,
            job.observation.wheel_input_scale_rad_s,
        )
        != (22, 47, 84, 1.5, 100.0)
        or (
            job.action.version,
            job.action.order,
            job.action.leg_scale_rad,
            job.action.wheel_scale_rad_s,
        )
        != (ACTION, CHANNELS, 0.15, 100.0)
        or (
            job.control.physics_dt_s,
            job.control.pd_dt_s,
            job.control.policy_dt_s,
            job.control.leg_kp,
            job.control.leg_kd,
            job.control.wheel_kv,
            job.control.height_command_m,
        )
        != (0.001, 0.005, 0.010, 40.0, 2.0, 0.2, STAND_HEIGHT)
        or job.control.effort_limits_nm != TORQUE_LIMITS
        or reward_version not in (REWARD, PLACEMENT_REWARD, SUPPORT_REWARD)
        or (job.reward.weights, job.reward.fields)
        != (reward_weights(reward_version), reward_fields(reward_version))
        or (job.curriculum.version, job.curriculum.stage, tuple(job.curriculum.stages))
        != (COURSE, 0, curriculum_stages())
        or job.evaluation.protocol_version != "stair_training_only_v1"
        or job.evaluation.conditions
        or job.initialization.mode != ("full" if continuation else "scratch")
        or (continuation and prepared)
        or job.ppo.critic_warmup_updates != 0
        or not 8e-5 <= job.ppo.learning_rate <= 1e-4
        or (
            job.ppo.critic_learning_rate,
            job.ppo.kl_limit,
            job.ppo.exploration_leg_rad,
            job.ppo.exploration_wheel_rad_s,
            job.ppo.gamma,
            job.ppo.lam,
            job.ppo.clip,
            job.ppo.dq_gain_coefficient,
            job.ppo.boundary_coefficient,
        )
        != (3e-4, 0.02, 0.08, 6.0, 0.995, 0.97, 0.15, 0, 0)
        or job.assets.get(ASSET) != asset_contract(reward_version, advisory=continuation)
        or (balance is not None) != (placement and not prepared)
        or (SUPPORT_GRANT in job.assets) != (support and not prepared)
        or (
            not 0 < limit < APPROVED_UPDATES
            if placement and not prepared
            else limit != (0 if prepared else SUPPORT_UPDATES if support else APPROVED_UPDATES)
        )
        or job.limits.smoke_updates
        or job.limits.chain_wall_s is not None
    ):
        raise ValueError(
            "Stair 2A must use its isolated from-scratch observation, reward and budget contract"
        )
