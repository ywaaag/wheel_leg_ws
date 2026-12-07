"""Timed Jump relay contract and contact-only-in-training objective."""

import math
from dataclasses import dataclass

import torch

from native_stand.tasks.jump.geometry import CHANNELS
from native_stand.tasks.motion.encoding import LEGS, WHEELS
from native_stand.tasks.motion.execution_limits import MotorLimits

from . import relay_history as history

ACTION = "jump_relay_centered_150_80_v2"
INTERFACE = "jump_motion31_time33_v1"
CRITIC = "jump_relay_v4_causal580_v3"
COURSE = "jump_relay_flat_dr_v3"
REWARD = "jump_relay_catch_form_v3"
TUCK_CRITIC = "jump_relay_v4_causal585_v4"
TUCK_COURSE = "jump_relay_tuck_speed_dr_v4"
TUCK_REWARD = "jump_relay_tuck_clearance_catch_v4"
EXTENDED_TUCK_CRITIC = "jump_relay_v4_causal586_v5"
EXTENDED_TUCK_REWARD = "jump_relay_extended_tuck_catch_v5"
TEACHER_CRITIC = "jump_relay_v4_causal_history675_v6"
TEACHER_REWARD = "jump_relay_height_and_receive_v6"
TEACHER_COURSE = "jump_relay_independent_cohorts_v6"
HEIGHT_CRITIC = "jump_relay_v4_causal_height687_v7"
HEIGHT_REWARD = "jump_relay_supported_launch_height_v7"
HEIGHT_COURSE = "jump_relay_height_ladder_v7"
WHOLE_CRITIC = "jump_relay_v4_causal_whole_height694_v8"
WHOLE_REWARD = "jump_relay_whole_height_v8"
WHOLE_COURSE = "jump_relay_whole_height_dr_v8"
ROBUST_CRITIC = "jump_relay_v4_causal_robust730_v9"
ROBUST_REWARD = "jump_relay_supported_crouch_heading_landing_v9"
ROBUST_COURSE = "jump_relay_field_dr_v9"
HARDENING_REWARD = "jump_relay_lateral_soft_landing_v9_1"
HARDENING_COURSE = "jump_relay_targeted_c_v9_1"
PROTOCOL = "jump_relay_training_only_v3"
EXECUTION = "jump_relay_timed_candidate_c_equivalent_v2"
ACTOR_DIM = 33
BLEND_MS = 30
POLICY_MS = 10
QUICK_MS = 350
PREPARE_LANDING_MS = 150
STABLE_MS = 800
HEIGHT = 0.34
WHEEL_RADIUS_M = 0.06
# The two model wheel axes both have negative spin for forward rolling.
WHEEL_FORWARD_SIGN = -1.0
LEG_SCALE = 1.5
WHEEL_SCALE = 80.0
HANDOFF_CLEARANCE_M = 0.05
HANDOFF_TILT_RAD = math.radians(5)
HANDOFF_LEG_M = (0.28, 0.32)
SYMMETRY_LIMITS = (0.025, 0.15)  # length difference (m), wrapped swing difference (rad)
LEVEL_LIMITS_RAD = (math.radians(5), math.radians(8))  # roll, pitch
CATCH_TILT_RAD = math.radians(5)
TILT_RATE_SCALE_RAD_S = 1.0
FORWARD_ERROR_CAP_M_S = 2.0

# Explicit checkpoint layout. All histories contain past ticks, never future inputs.
FIELDS = (
    ("policy", 33),
    ("true_sensor", 16),
    ("root_velocity", 3),
    ("root_height", 1),
    ("wheel_normal", 2),
    ("adopted", 6),
    ("requested", 6),
    ("target_history20ms", 120),
    ("held_joint_sensor", 8),
    ("motor", 6),
    ("equivalent_spring", 6),
    ("v4_net", 6),
    ("modal_response24ms", 96),
    ("joint_sensor_history10ms", 80),
    ("wheel_torque_history15ms", 30),
    ("actor_sensor_history3steps", 48),
    ("v4_fit", 26),
    ("v4_reference", 4),
    ("timing_and_dr", 21),
    ("reward_memory", 18),
    ("geometry", 12),
    ("modal_motor_and_equivalent", 8),
    ("blend_anchor", 6),
    ("physical_stroke", 2),
    ("controller_state", 12),
    ("jump_form_peaks", 4),  # length, swing, roll, pitch; scaled by their respective limits
)
CRITIC_DIM = sum(n for _, n in FIELDS)
TUCK_FIELDS = (*FIELDS, ("tuck_progress_memory", 5))
TUCK_CRITIC_DIM = sum(n for _, n in TUCK_FIELDS)
EXTENDED_TUCK_FIELDS = (*TUCK_FIELDS, ("aligned_clearance_record", 1))
EXTENDED_TUCK_CRITIC_DIM = sum(n for _, n in EXTENDED_TUCK_FIELDS)
TEACHER_FIELDS = (
    ("policy", history.ACTOR_DIM),
    *EXTENDED_TUCK_FIELDS[1:],
    ("pd_and_motor_variation", 3),
    ("heading_and_entry_xy", 4),
)
TEACHER_CRITIC_DIM = sum(n for _, n in TEACHER_FIELDS)
HEIGHT_FIELDS = (*TEACHER_FIELDS, ("supported_launch_memory", 11), ("catch_window_s", 1))
HEIGHT_CRITIC_DIM = sum(n for _, n in HEIGHT_FIELDS)
WHOLE_FIELDS = (
    *((name, width) for name, width in HEIGHT_FIELDS if name != "aligned_clearance_record"),
    ("whole_height_memory", 8),
)
WHOLE_CRITIC_DIM = sum(n for _, n in WHOLE_FIELDS)
ROBUST_FIELDS = (*WHOLE_FIELDS, ("field_robustness_memory", 36))
ROBUST_CRITIC_DIM = sum(n for _, n in ROBUST_FIELDS)
TUCK_DWELL_MS = 20
TUCK_WHEEL_M = 0.04
TUCK_GUIDE_GAP_M = 0.12
TUCK_LEG_M = 0.27
TUCK_CATCH_BONUS = 5.0
SPAN_CATCH_BONUS = 3.0
EXTENDED_TUCK_MIN_VZ = -0.45
ALIGNED_CLEARANCE_BONUS = 8.0
EXTENDED_TUCK_CATCH_BONUS = 12.0
TEACHER_CATCH = 12.0
TEACHER_RISE = 64.0
TEACHER_WHEEL = 38.0
TEACHER_ALIGN = 26.0
TEACHER_TUCK = 8.0
TEACHER_MAX_JUMP_MS = 850
TEACHER_DR = ((0.0, 0.0, 0.0), (0.04, 0.002, 0.12), (0.10, 0.005, 0.30))
TEACHER_EXPLORATION = ((0.08, 3.5), (0.10, 4.5), (0.065, 3.0))
HEIGHT_EXPLORATION = ((0.14, 4.5), (0.12, 4.0), (0.08, 3.0), (0.08, 3.0))
HEIGHT_DR = ((0.0, 0.0, 0.0), (0.04, 0.002, 0.0), (0.04, 0.002, 0.0), TEACHER_DR[2])
HEIGHT_WINDOWS_MS = (800, 850)
HEIGHT_RISE = 110.0
HEIGHT_EXCESS = 160.0
HEIGHT_VZ = 4.0
HEIGHT_WORK = 4.0
HEIGHT_UTILIZATION = 2.0
HEIGHT_IMPACT_BW = 20.0
WHOLE_EXPLORATION = ((0.14, 4.5), (0.12, 4.0), (0.08, 3.0))
WHOLE_DR = ((0.0, 0.0, 0.0), (0.06, 0.003, 0.10), (0.10, 0.005, 0.25))
WHOLE_SPRING_RANGES = ((0.85, 1.15), (0.80, 1.20), (0.70, 1.30))
WHOLE_LEAD = 0.8
WHOLE_RISE_EXCESS = 250.0
WHOLE_CLEARANCE = 125.0
WHOLE_IMPACT_BW = 17.0
ROBUST_EXPLORATION = ((0.09, 3.0), (0.11, 4.0), (0.08, 3.0))
# Nonnegative caps and height slopes are part of the frozen training contract.
ROBUST_WEIGHTS = (
    0.8,
    -4.0,
    -4.0,
    -1.5,
    -2.0,
    -0.4,
    -4.0,
    -2.0,
    -2.0,
    12.0,
    -20.0,
    100.0,
    110.0,
    80.0,
    40.0,
)
# Shape budget, three extra bounded process terms, then settlement terms.
HARDENING_WEIGHTS = (*ROBUST_WEIGHTS, 2.0, 1.0, 0.55, 0.45, 8.0, 2.0, 7.0, 2.0, 1.0, 0.45)
LEGACY_FORM_WINDOW = "Jump trigger through last 1ms sample before return or termination"
WHOLE_FORM_WINDOW = "After 30ms blend through Jump return, including any earlier flight and flight extending past return"

(
    PUSH,
    LIFT,
    AIR_RISE,
    AIR_WHEEL,
    AIR_TUCK,
    FORWARD,
    SYMMETRY,
    ALIGN,
    CATCH,
    FAILURE,
    IMPACT,
    CAUGHT_RISE,
    CAUGHT_WHEEL,
    LANDING_POSE,
    TILT_RATE,
) = WEIGHTS = (0.5, 0.8, 0.8, 0.8, 0.4, -1.2, -4.5, -4.5, 20.0, -20.0, -0.8, 20.0, 16.0, -0.9, -1.0)
TUCK_WEIGHTS = (*WEIGHTS[:2], 0.60, 0.65, 0.75, *WEIGHTS[5:])
EXTENDED_TUCK_WEIGHTS = (*TUCK_WEIGHTS, ALIGNED_CLEARANCE_BONUS, EXTENDED_TUCK_CATCH_BONUS)
TEACHER_WEIGHTS = (
    *TUCK_WEIGHTS[:8],
    TEACHER_CATCH,
    FAILURE,
    IMPACT,
    TEACHER_RISE,
    TEACHER_WHEEL,
    LANDING_POSE,
    TILT_RATE,
    TEACHER_ALIGN,
    TEACHER_TUCK,
)
HEIGHT_WEIGHTS = (
    TEACHER_WEIGHTS[0],
    0.0,  # No early-lift credit.
    *TEACHER_WEIGHTS[2:11],
    HEIGHT_RISE,
    *TEACHER_WEIGHTS[12:],
    HEIGHT_EXCESS,
    HEIGHT_VZ,
    HEIGHT_WORK,
    HEIGHT_UTILIZATION,
)
WHOLE_WEIGHTS = (
    WHOLE_LEAD,
    *TEACHER_WEIGHTS[5:11],
    LANDING_POSE,
    TILT_RATE,
    HEIGHT_RISE,
    HEIGHT_EXCESS,
    WHOLE_RISE_EXCESS,
    WHOLE_CLEARANCE,
)
PUSH_SPEED_CAP = 2.4
POSITIVE_SHAPING_BOUND = PUSH_SPEED_CAP * PUSH + LIFT + AIR_RISE + AIR_WHEEL + AIR_TUCK
PROCESS_COST_RATE_BOUND = -(
    FORWARD * FORWARD_ERROR_CAP_M_S + SYMMETRY + ALIGN + LANDING_POSE + TILT_RATE
)
FORM_PEAK_FIELDS = (
    "max_leg_length_diff_m",
    "max_swing_diff_rad",
    "max_jump_roll_rad",
    "max_jump_pitch_rad",
    "max_hip_mirror_error_rad",
    "max_active_mirror_error_rad",
)
OUTCOME_FIELDS = (
    "attempted",
    "eligible",
    "took_off",
    "fast",
    "caught",
    "virtual_clear",
    "plant_fault",
    "landed",
    "fell_or_faulted",
    "entry_near_command",
    "failed_positive_return",
    "symmetric_takeoff",
    "level_takeoff",
    "quality_caught",
    "quality_virtual_clear",
)
TUCK_OUTCOME_FIELDS = (
    *OUTCOME_FIELDS,
    "tuck_milestone",
    "caught_tuck",
    "high_command_attempted",
    "high_actual_entry",
)
HEIGHT_OUTCOME_FIELDS = (
    *TUCK_OUTCOME_FIELDS,
    "height_anchor_attempted",
    "height_anchor_caught",
    "height_anchor_quality_caught",
    "height_anchor_caught_tuck_at_target",
    "height_anchor_plant_fault",
    "height_anchor_expected_entry",
    "high_jump_full_caught",
    "high_jump_short_missed",
    "short_shadow_caught",
    "short_shadow_false_positive",
)
WHOLE_OUTCOME_FIELDS = (
    *(name for name in HEIGHT_OUTCOME_FIELDS if "virtual_clear" not in name),
    "height_anchor_caught_dual_height",
    "short_shadow_paired",
    "moving_command_attempted",
)


def whole_height(job):
    return job.curriculum.version == WHOLE_COURSE or robust(job)


def robust(job):
    return job.curriculum.version in (ROBUST_COURSE, HARDENING_COURSE)


def hardening(job):
    return job.curriculum.version == HARDENING_COURSE


def height_course(job):
    return job.curriculum.version == HEIGHT_COURSE


def tuck_course(job):
    return job.curriculum.version in (
        TUCK_COURSE,
        TEACHER_COURSE,
        HEIGHT_COURSE,
        WHOLE_COURSE,
        ROBUST_COURSE,
        HARDENING_COURSE,
    )


def history_teacher(job):
    return job.action.version == history.ACTION


def extended_tuck(job):
    return tuck_course(job) and job.reward.version in (
        EXTENDED_TUCK_REWARD,
        TEACHER_REWARD,
        HEIGHT_REWARD,
        WHOLE_REWARD,
        ROBUST_REWARD,
        HARDENING_REWARD,
    )


def approach_reuses(job):
    """Bound training-only start sampling; the Actor and handover stay identical."""
    start = job.assets.get("jump_relay_start")
    if start is None and "jump_relay_start" not in job.assets:
        return 0
    bank = history_teacher(job)
    versions = (
        ("measured_motion_frame_bank_v2",)
        if bank
        else ("measured_motion_frame_v1", "rolling_motion_v1")
    )
    if (
        not tuck_course(job)
        or not isinstance(start, dict)
        or set(start) - {"version", "max_reuses", "high_speed_approach_ms", "bank_size"}
        or start.get("version") not in versions
        or "max_reuses" not in start
        or type(start["max_reuses"]) is not int
        or not 1 <= start["max_reuses"] <= 7
    ):
        raise ValueError("Jump relay accelerated start requires the tuck course and 1 to 7 reuses")
    if bank:
        size = start.get("bank_size")
        if type(size) is not int or not 2 <= size <= start["max_reuses"]:
            raise ValueError(
                "Jump frame bank needs at least 2 distinct cohorts and a full rotation before refresh"
            )
    elif "bank_size" in start:
        raise ValueError("Frame bank size requires the explicit history recipe")
    fast_window = start.get("high_speed_approach_ms")
    if (
        (fast_window is None and "high_speed_approach_ms" in start)
        or (start["max_reuses"] > 3 and fast_window is None)
        or (
            fast_window is not None
            and (
                not isinstance(fast_window, list | tuple)
                or len(fast_window) != 2
                or any(type(x) is not int or x % POLICY_MS for x in fast_window)
                or not 1600 <= fast_window[0] <= fast_window[1] <= 1800
            )
        )
    ):
        raise ValueError("Jump relay needs a 1.6–1.8 s full-speed approach window")
    return start["max_reuses"]


def fast_tick_options(job):
    options = job.assets.get("jump_relay_fast_tick")
    if options is None and "jump_relay_fast_tick" not in job.assets:
        return None
    if (
        not tuck_course(job)
        or not isinstance(options, dict)
        or (
            options != {"version": "batched_relay_tick_v1"}
            and not (history_teacher(job) and options == {"version": "batched_relay_tick_v2"})
        )
    ):
        raise ValueError("Jump relay fast tick requires its explicit tuck execution profile")
    return options


def critic_fields(job):
    if robust(job):
        return ROBUST_FIELDS
    if whole_height(job):
        return WHOLE_FIELDS
    if height_course(job):
        return HEIGHT_FIELDS
    if history_teacher(job):
        return TEACHER_FIELDS
    if extended_tuck(job):
        return EXTENDED_TUCK_FIELDS
    return TUCK_FIELDS if tuck_course(job) else FIELDS


def contract(job):
    rule = job.assets["jump_relay"]
    teacher = history_teacher(job)
    short = (
        dict(
            training_reused_catch_ms=rule["reused_catch_ms"],
            training_reused_catch_stable_ms=rule["reused_catch_stable_ms"],
        )
        if height_course(job) or whole_height(job)
        else {}
    )
    return dict(
        action_version=history.ACTION if teacher else ACTION,
        input_version=history.INTERFACE if teacher else INTERFACE,
        mean_activation="Tanh",
        actor_columns=[
            *(
                [
                    "five 22D Motion sensor/actual-adopted frames, oldest first, 10ms spacing",
                    "forward/yaw/height commands scaled by 4/4/0.5",
                ]
                if teacher
                else ["Motion31 unchanged"]
            ),
            "jump_time_seconds",
            "jump_time_fraction",
        ],
        output_order_model=list(CHANNELS),
        leg_halfwidth_rad=LEG_SCALE,
        wheel_halfwidth_rad_s=WHEEL_SCALE,
        input_leg_q_and_previous_scale_rad=1.5,
        input_wheel_previous_scale_rad_s=100.0,
        leg_target="frozen Motion050 0.34 m support center + 1.5*clipped raw",
        wheel_target="signed forward speed / wheel radius + 80*clipped raw; absolute cap ±80 rad/s",
        wheel_radius_m=WHEEL_RADIUS_M,
        model_forward_wheel_sign=WHEEL_FORWARD_SIGN,
        previous_source="actual locally adopted V4 target",
        schedule=dict(
            trigger="rising user key (training: simulated clock)",
            turnback="unconditional fixed clock on the 10ms boundary",
            training_approach_ms=[rule["approach_min_ms"], rule["approach_max_ms"]],
            jump_ms=rule["jump_ms"],
            training_catch_ms=rule["catch_ms"],
            training_catch_stable_ms=STABLE_MS,
            training_catch_tilt_rad=CATCH_TILT_RAD,
            blend_ms=BLEND_MS,
            **short,
        ),
        training_form=dict(
            leg_length_diff_m=SYMMETRY_LIMITS[0],
            swing_diff_rad=SYMMETRY_LIMITS[1],
            roll_rad=LEVEL_LIMITS_RAD[0],
            pitch_rad=LEVEL_LIMITS_RAD[1],
            tilt_rate_scale_rad_s=TILT_RATE_SCALE_RAD_S,
            quality_window=WHOLE_FORM_WINDOW if whole_height(job) else LEGACY_FORM_WINDOW,
        ),
        motion_actor_sha256=job.assets.get("jump_bindings", {})
        .get("motion_actor", {})
        .get("sha256"),
        motion_export_sha256=job.assets.get("jump_bindings", {})
        .get("motion_export", {})
        .get("sha256"),
        training_contact="rewards, safety, telemetry and Critic only",
        physical_effort_caps_Nm=list(job.control.effort_limits_nm),
        equivalent_exec=EXECUTION,
        deployment_verified=False,
    )


@dataclass(frozen=True)
class RelayTask:
    job: object
    contract: dict

    def evaluation_protocol(self):
        return dict(version=PROTOCOL, conditions=[], capability_accepted=False)


def build_task(job):
    reuses = approach_reuses(job)
    fast_tick_options(job)
    rule = job.assets.get("jump_relay", {})
    jump, catch = rule.get("jump_ms"), rule.get("catch_ms")
    approach_min, approach_max = rule.get("approach_min_ms"), rule.get("approach_max_ms")
    tuck = tuck_course(job)
    teacher = history_teacher(job)
    whole = whole_height(job)
    field_robust = robust(job)
    targeted = hardening(job)
    prepared = job.assets.get("preparation_only") is True
    high = height_course(job) or whole
    interface, actor_dim, action = (
        (history.INTERFACE, history.ACTOR_DIM, history.ACTION)
        if teacher
        else (INTERFACE, ACTOR_DIM, ACTION)
    )
    course = TEACHER_COURSE if teacher else TUCK_COURSE if tuck else COURSE
    critic, critic_dim = (TUCK_CRITIC, TUCK_CRITIC_DIM) if tuck else (CRITIC, CRITIC_DIM)
    reward, weights = (TUCK_REWARD, TUCK_WEIGHTS) if tuck else (REWARD, WEIGHTS)
    if extended_tuck(job):
        critic, critic_dim = EXTENDED_TUCK_CRITIC, EXTENDED_TUCK_CRITIC_DIM
        reward, weights = EXTENDED_TUCK_REWARD, EXTENDED_TUCK_WEIGHTS
    if teacher:
        critic, critic_dim = TEACHER_CRITIC, TEACHER_CRITIC_DIM
        reward, weights = TEACHER_REWARD, TEACHER_WEIGHTS
    rule_keys = {"version", "jump_ms", "catch_ms", "approach_min_ms", "approach_max_ms"}
    initializations = ("scratch", "full", "actor_only") if tuck else ("scratch", "full")
    if high:
        course, critic, critic_dim = HEIGHT_COURSE, HEIGHT_CRITIC, HEIGHT_CRITIC_DIM
        reward, weights = HEIGHT_REWARD, HEIGHT_WEIGHTS
        if whole:
            course, critic, critic_dim = WHOLE_COURSE, WHOLE_CRITIC, WHOLE_CRITIC_DIM
            reward, weights = WHOLE_REWARD, WHOLE_WEIGHTS
        if field_robust:
            course, critic, critic_dim = ROBUST_COURSE, ROBUST_CRITIC, ROBUST_CRITIC_DIM
            reward, weights = ROBUST_REWARD, ROBUST_WEIGHTS
            if targeted:
                course, reward, weights = HARDENING_COURSE, HARDENING_REWARD, HARDENING_WEIGHTS
        rule_keys |= {"reused_catch_ms", "reused_catch_stable_ms"}
        initializations = ("scratch",) if prepared else ("full",) if targeted else ("actor_only",)
        if (
            not teacher
            or not reuses
            or jump not in HEIGHT_WINDOWS_MS
            or (whole and jump != 850)
            or catch != 1200
            or type(rule.get("reused_catch_ms")) is not int
            or rule.get("reused_catch_ms") != (1200 if field_robust else 750)
            or type(rule.get("reused_catch_stable_ms")) is not int
            or rule.get("reused_catch_stable_ms") not in ((800,) if field_robust else (250, 300))
            or (whole and not field_robust and rule["reused_catch_stable_ms"] != 300)
            or (job.ppo.exploration_leg_rad, job.ppo.exploration_wheel_rad_s)
            != (
                ROBUST_EXPLORATION
                if field_robust
                else WHOLE_EXPLORATION
                if whole
                else HEIGHT_EXPLORATION
            )[0]
        ):
            raise ValueError(
                "Jump height relay needs its versioned ladder and explicit full/reused catch windows"
            )
    if (
        (job.task, job.algorithm, job.backend) != ("jump", "ppo", "isaac")
        or vars(job.observation)
        != dict(
            frame_dim=22,
            actor_dim=actor_dim,
            critic_dim=critic_dim,
            leg_input_scale_rad=1.5,
            wheel_input_scale_rad_s=100.0,
        )
        or (
            job.model.interface,
            job.model.actor_input,
            job.model.critic_input,
            job.model.critic_privileged_version,
            job.model.action_version,
        )
        != (interface, actor_dim, critic_dim, critic, action)
        or (
            job.action.version,
            job.action.order,
            job.action.leg_scale_rad,
            job.action.wheel_scale_rad_s,
        )
        != (action, CHANNELS, LEG_SCALE, WHEEL_SCALE)
        or (
            job.control.physics_dt_s,
            job.control.pd_dt_s,
            job.control.policy_dt_s,
            job.control.leg_kp,
            job.control.leg_kd,
            job.control.wheel_kv,
            job.control.height_command_m,
            job.control.effort_limits_nm,
        )
        != (0.001, 0.005, 0.01, 40.0, 2.0, 0.2, HEIGHT, MotorLimits().caps)
        or (job.reward.version, job.reward.weights, job.reward.dt) != (reward, weights, 0.01)
        or job.reward.fields
        or (job.curriculum.version, job.curriculum.stage) != (course, 2 if targeted else 0)
        or job.curriculum.stages
        or job.evaluation.protocol_version != PROTOCOL
        or job.evaluation.conditions
        or job.initialization.mode not in initializations
        or job.ppo.critic_warmup_updates != (8 if field_robust else 0)
        or job.ppo.dq_gain_coefficient
        or job.ppo.boundary_coefficient
        or job.runtime.device != "cuda:0"
        or not job.runtime.headless
        or set(rule) != rule_keys
        or rule.get("version") != EXECUTION
        or type(jump) is not int
        or not 550 <= jump <= (TEACHER_MAX_JUMP_MS if teacher else 750)
        or jump % POLICY_MS
        or type(catch) is not int
        or not 1000 <= catch <= 1200
        or catch % POLICY_MS
        or type(approach_min) is not int
        or type(approach_max) is not int
        or not (
            (approach_min, approach_max) == (2000, 2200)
            if targeted
            else 1700 <= approach_min <= approach_max <= 1800
            if field_robust
            else 800 <= approach_min <= approach_max <= 1200
        )
        or (targeted and "high_speed_approach_ms" in job.assets.get("jump_relay_start", {}))
        or approach_min % POLICY_MS
        or approach_max % POLICY_MS
        or job.runtime.steps_per_env * POLICY_MS != jump
        or (field_robust and job.ppo.gamma != 0.997)
        or (
            not field_robust
            and (
                jump * 0.001 * PROCESS_COST_RATE_BOUND * process_time_scale(jump, teacher) > 10.0
                or -FAILURE * job.ppo.gamma ** (job.runtime.steps_per_env - 1)
                <= (WHOLE_LEAD if whole else POSITIVE_SHAPING_BOUND)
                + jump * 0.001 * PROCESS_COST_RATE_BOUND * process_time_scale(jump, teacher)
            )
        )
        or any(
            x in job.assets
            for x in (
                "jump_contact_feedback",
                "jump_launch_shape",
                "jump_motor_request",
                "jump_physics_transition",
            )
        )
    ):
        raise ValueError(
            "Jump relay needs its explicit Actor/causal Critic, fixed-time and initialization contract"
        )
    return RelayTask(job, contract(job))


def actor_input(motion, elapsed_ms, jump_ms):
    age = motion.new_full((len(motion), 1), elapsed_ms * 0.001)
    return torch.cat((motion, age, age * (1000.0 / jump_ms)), -1)


def blend_target(anchor, target, elapsed_ms):
    """Same local, actually adopted starting target and 3-policy-step blend as Stair."""
    return anchor.lerp(target, min(1.0, (elapsed_ms + POLICY_MS) / BLEND_MS))


def jump_reference(leg_center, command_forward):
    target = leg_center.new_empty((len(command_forward), 6))
    target[:, LEGS] = leg_center
    target[:, WHEELS] = command_forward[:, None] * (WHEEL_FORWARD_SIGN / WHEEL_RADIUS_M)
    return target


def jump_action_bounds(reference):
    scale = reference.new_tensor([LEG_SCALE, LEG_SCALE, WHEEL_SCALE] * 2)
    cap = reference.new_tensor([math.inf, math.inf, WHEEL_SCALE] * 2)
    return scale, cap


def jump_target(raw, reference, scale, cap):
    """Absolute physical targets; previous/adopted targets are not a reference."""
    return (reference + raw.clamp(-1.0, 1.0) * scale).clamp(-cap, cap)


def landing_pose_error(sample):
    """Soft Gate 2 guidance; never used to route either policy."""
    wheel = (sample["clearance"].amax(-1) / HANDOFF_CLEARANCE_M - 1).clamp(0, 3)
    tilt = (sample["tilt"].abs().amax(-1) / HANDOFF_TILT_RAD - 1).clamp(0, 3)
    length = sample["length"]
    low, high = HANDOFF_LEG_M
    stroke = torch.maximum(low - length, length - high).amax(-1).div(0.04).clamp(0, 3)
    return (wheel + tilt + stroke) / 3.0


def process_time_scale(jump_ms, teacher):
    return min(1.0, 700.0 / jump_ms) if teacher else 1.0


class AirProgress:
    """Each episode credits one genuine takeoff and one first flight."""

    def __init__(
        self, reference, *, tuck_course=False, extended_tuck=False, teacher=False, high=False
    ):
        self.tuck_course = tuck_course
        self.extended_tuck = extended_tuck
        self.teacher = teacher
        self.high = high
        n = len(reference)
        marks = dict(device=reference.device, dtype=torch.bool)
        for name in ("supported", "taken", "landed"):
            setattr(self, name, torch.zeros(n, **marks))
        for name in ("streak", "takeoff_ms", "first_land_ms"):
            setattr(self, name, torch.zeros(n, dtype=torch.long, device=reference.device))
        for name in (
            "start_z",
            "rise",
            "wheel",
            "tuck",
            "push",
            "segment_start",
            "span",
            "land_peak",
            "touchdown_tilt",
            "touchdown_down",
            "takeoff_speed",
            "forward_loss",
        ):
            setattr(self, name, reference.new_zeros(n))
        self.in_clearance = torch.zeros(n, **marks)
        self.form_ticks = torch.zeros_like(self.streak)
        self.form_peak = reference.new_zeros((n, len(FORM_PEAK_FIELDS)))
        self.level_squares = reference.new_zeros((n, 2))
        self.form_limits = reference.new_tensor((*SYMMETRY_LIMITS, *LEVEL_LIMITS_RAD))
        self.process_cost = reference.new_zeros(n)
        if high:
            self.departure_vz = reference.new_zeros(n)
        if extended_tuck:
            self.aligned_clearance = reference.new_zeros(n)
        if tuck_course:
            self.guide_gap_min = reference.new_ones(n)
            self.longer_leg_min = reference.new_ones(n)
            self.tuck_measured = torch.zeros(n, **marks)
            self.tuck_ready = torch.zeros(n, **marks)
            self.tuck_streak = torch.zeros_like(self.streak)

    @staticmethod
    def form_errors(sample, leg_q):
        left, right = sample["length"].unbind(-1)
        forward_left, forward_right = sample["swing"].unbind(-1)
        delta = forward_left - forward_right
        swing = torch.atan2(delta.sin(), delta.cos())
        hip_l, active_l, hip_r, active_r = leg_q.unbind(-1)
        # CAD up +Y, forward -Z. Scene angles are projected (pitch X, roll Z).
        pitch, roll = sample["tilt"].unbind(-1)
        return torch.stack(
            (left - right, swing, roll, pitch, hip_l + hip_r, active_l - active_r), -1
        )

    def observe_form(self, sample, leg_q, observed):
        """Track measured form at the trigger and through the first terminal tick."""
        form = self.form_errors(sample, leg_q)
        measured = torch.where(observed[:, None], form.abs(), 0.0)
        self.form_peak.copy_(torch.maximum(self.form_peak, measured))
        self.level_squares.add_(measured[:, 2:4].square())
        self.form_ticks.add_(observed)
        return measured[:, :4] / self.form_limits

    def form_memory(self):
        return self.form_peak[:, :4] / self.form_limits

    def form_quality(self):
        peaks = self.form_memory()
        sym = peaks[:, :2].amax(-1)
        level = peaks[:, 2:].amax(-1)
        return sym <= 1, level <= 1, (sym.clamp_min(1) * level.clamp_min(1)).reciprocal()

    def level_rms(self):
        return (self.level_squares / self.form_ticks[:, None].clamp_min(1)).sqrt()

    def settle_interrupted_process_cost(self, ended, jump_ms):
        # The trigger is recorded at t=0. An early fall must not improve a
        # matched prefix by skipping any of the remaining process costs.
        missing = (jump_ms + 1 - self.form_ticks).clamp(0, jump_ms)
        rate = 0.001 * PROCESS_COST_RATE_BOUND * process_time_scale(jump_ms, self.teacher)
        debit = torch.where(ended, missing * rate, 0.0)
        self.process_cost.add_(debit)
        return debit

    def track_landing(self, sample, elapsed_ms, valid):
        contact = (sample["normal"] > 2.0).any(-1) | sample["guide_contact"] | sample["restricted"]
        first = valid & self.taken & ~self.landed & contact
        self.first_land_ms.copy_(torch.where(first, elapsed_ms, self.first_land_ms))
        self.touchdown_tilt.copy_(
            torch.where(first, sample["tilt"].abs().amax(-1), self.touchdown_tilt)
        )
        self.touchdown_down.copy_(torch.where(first, -sample["COMv"][:, 2], self.touchdown_down))
        self.landed |= first
        window = self.landed & (elapsed_ms - self.first_land_ms < 20) & valid
        force = sample.get("support_force_N")
        if force is None:
            force = sample["normal"].sum(-1)
        self.land_peak.copy_(
            torch.where(window, torch.maximum(self.land_peak, force), self.land_peak)
        )

    def _tuck_progress(self, wheel, guide, sample, open_window):
        gap = (guide - wheel).abs()
        length = sample["length"].amax(-1)
        rear = sample["swing"].amax(-1)
        lifted = open_window & (wheel >= TUCK_WHEEL_M)
        self.tuck_measured |= lifted
        self.guide_gap_min.copy_(
            torch.where(lifted, torch.minimum(gap, self.guide_gap_min), self.guide_gap_min)
        )
        self.longer_leg_min.copy_(
            torch.where(lifted, torch.minimum(length, self.longer_leg_min), self.longer_leg_min)
        )
        aligned = lifted & (gap <= TUCK_GUIDE_GAP_M) & (length <= TUCK_LEG_M)
        self.tuck_streak.copy_(
            torch.where(aligned, (self.tuck_streak + 1).clamp_max(TUCK_DWELL_MS), 0)
        )
        self.tuck_ready |= self.tuck_streak >= TUCK_DWELL_MS
        clearance = wheel.clamp_min(0.0)
        if self.extended_tuck:
            # Use the wheel height and guide gap from the same physical tick.
            far, near = (0.18, 0.02) if self.teacher else (0.16, TUCK_GUIDE_GAP_M)
            alignment = ((far - gap) / (far - near)).clamp(0.0, 1.0)
            score = torch.where(lifted, clearance * alignment, 0.0)
            self.aligned_clearance.copy_(torch.maximum(self.aligned_clearance, score))
        # Smooth from the measured ~16 cm gap. Independent shortening and rear
        # swing terms do not wait for either leg to qualify at the same tick.
        aligned_score = 0.10 / (0.10 + gap)
        short_score = ((0.30 - length) / 0.10).clamp(0.0, 1.0)
        rear_score = ((0.06 - rear) / 0.50).clamp(0.0, 1.0)
        shape = 0.50 * aligned_score + 0.35 * short_score + 0.15 * rear_score
        return clearance / (clearance + 0.05) * shape

    def tuck_memory(self):
        return torch.stack(
            (
                self.guide_gap_min,
                self.longer_leg_min,
                self.tuck_measured,
                self.tuck_streak / TUCK_DWELL_MS,
                self.tuck_ready,
            ),
            -1,
        )

    def tick(
        self, sample, elapsed_ms, jump_ms, valid, forward, command, *, leg_q, observed, travel=None
    ):
        z = sample["COM"][:, 2]
        vz = sample["COMv"][:, 2]
        present = sample["normal"] > 2.0
        ground = present.all(-1) & ~sample["restricted"] & ~sample["guide_contact"] & valid
        self.supported |= ground
        wheel = sample["clearance"].amin(-1)
        guide = sample["guide_clearance"]
        air = ~present.any(-1) & (wheel > 0.005) & (guide > 0.005) & ~sample["guide_contact"]
        air &= ~sample["restricted"] & valid
        start = (self.streak == 0) & air & self.supported & ~self.taken & (vz > 0.15)
        counted = air & (start | (self.streak > 0))
        self.streak.copy_(torch.where(counted & ~self.taken, self.streak + 1, 0))
        self.start_z.copy_(torch.where(start, z, self.start_z))
        self.takeoff_speed.copy_(torch.where(start, forward, self.takeoff_speed))
        if self.high:
            self.departure_vz.copy_(torch.where(start, vz, self.departure_vz))
        lift = counted & (self.streak == 20) & ~self.taken
        self.takeoff_ms.copy_(torch.where(lift, elapsed_ms - 19, self.takeoff_ms))
        self.taken |= lift
        self.track_landing(sample, elapsed_ms, valid)
        first_flight = air & self.taken & ~self.landed

        def credit(record, value, mask, *, bounded=False):
            delta = torch.where(mask, (value - record).clamp_min(0), 0.0)
            if bounded:
                # Increase of x/(x+0.10m); every positive contribution has a
                # finite total budget without capping the physical record.
                shaped = 0.10 * delta / ((record + 0.10) * (record + delta + 0.10))
            record.add_(delta)
            return shaped if bounded else delta

        forward_error = (forward - command).abs()
        self.forward_loss.copy_(
            torch.where(
                first_flight, torch.maximum(self.forward_loss, forward_error), self.forward_loss
            )
        )
        passed = first_flight & (wheel >= 0.05) & (guide >= 0.05)
        travel = sample["root"][:, 1] if travel is None else travel
        self.segment_start.copy_(
            torch.where(passed & ~self.in_clearance, travel, self.segment_start)
        )
        self.span.copy_(
            torch.where(
                passed,
                torch.maximum(self.span, travel - self.segment_start),
                self.span,
            )
        )
        self.in_clearance.copy_(passed)
        form = self.observe_form(sample, leg_q, observed)
        near_handoff = elapsed_ms > jump_ms - PREPARE_LANDING_MS
        tuck_min_vz = EXTENDED_TUCK_MIN_VZ if self.extended_tuck else 0.0
        tuck_open = first_flight & (vz >= tuck_min_vz) & (not near_handoff)
        if self.tuck_course:
            tucked = self._tuck_progress(wheel, guide, sample, tuck_open)
            weights = TUCK_WEIGHTS
        else:
            close_guide = (1.0 - (guide - wheel).abs() / 0.08).clamp_min(0.0)
            short = ((0.31 - sample["length"].amax(-1)) / 0.12).clamp(0, 1)
            rear = ((-sample["swing"].amax(-1) + 0.12) / 0.60).clamp(0, 1)
            tucked = wheel.clamp_min(0) * close_guide * (0.25 + 0.40 * short + 0.35 * rear)
            weights = WEIGHTS
        process = self.process_reward(sample, elapsed_ms, jump_ms, observed, forward_error, form)
        return (
            PUSH
            * credit(
                self.push,
                vz.clamp(0, PUSH_SPEED_CAP),
                ground & ~self.taken & (self.high or elapsed_ms <= QUICK_MS),
            )
            + (
                0.0
                if self.high
                else LIFT * lift * (0.25 + 0.75 * (1.0 - self.takeoff_ms / 500.0).clamp(0, 1))
            )
            + weights[2]
            * credit(self.rise, (z - self.start_z).clamp_min(0), first_flight, bounded=True)
            + weights[3] * credit(self.wheel, wheel, first_flight, bounded=True)
            + weights[4] * credit(self.tuck, tucked, tuck_open, bounded=not self.tuck_course)
            + process
        )

    def process_reward(self, sample, elapsed_ms, jump_ms, observed, forward_error, form):
        form_sq = form.square()
        symmetry = form_sq[:, :2].sum(-1)
        alignment = form_sq[:, 2:].sum(-1)
        # Angular rate about body X/Z damps pitch/roll; body Y is yaw.
        omega = sample["omega"]
        rate = (omega[:, 0].square() + omega[:, 2].square()) / TILT_RATE_SCALE_RAD_S**2
        near_handoff = elapsed_ms > jump_ms - PREPARE_LANDING_MS
        tuck_min_vz = EXTENDED_TUCK_MIN_VZ if self.extended_tuck else 0.0
        vz = sample["COMv"][:, 2]
        preparing = self.taken & ((~self.landed & (vz < tuck_min_vz)) | near_handoff)
        pose_cost = preparing * landing_pose_error(sample).clamp_max(1.0)
        if self.teacher:
            bounced = self.landed & (elapsed_ms >= self.first_land_ms + 25)
            bounce_cost = bounced * ((vz - 0.12) / 0.35).clamp(0.0, 1.0)
            # This replaces part of the landing cost, never increases its bound.
            pose_cost = torch.maximum(pose_cost, 0.65 * bounce_cost)
        process = (
            0.001
            * process_time_scale(jump_ms, self.teacher)
            * torch.where(
                observed,
                FORWARD * forward_error.clamp_max(FORWARD_ERROR_CAP_M_S)
                + SYMMETRY * symmetry / (1.0 + symmetry)
                + ALIGN * alignment / (1.0 + alignment)
                + TILT_RATE * rate / (1.0 + rate)
                + LANDING_POSE * pose_cost,
                0.0,
            )
        )
        self.process_cost.sub_(process)
        return process

    def terminal_reward(self, success, mass, *, launch=None):
        """Score the last Jump transition, after Motion proves the outcome."""
        quality = self.form_quality()[2]
        base, rise, wheel = (
            (TEACHER_CATCH, TEACHER_RISE, TEACHER_WHEEL)
            if self.teacher
            else (CATCH, CAUGHT_RISE, CAUGHT_WHEEL)
        )
        if self.high:
            rise = HEIGHT_RISE
        bonus = rise * self.rise + wheel * self.wheel
        if self.tuck_course:
            tuck_weight = EXTENDED_TUCK_CATCH_BONUS if self.extended_tuck else TUCK_CATCH_BONUS
            if self.teacher:
                tuck_weight = TEACHER_TUCK
            bonus = (
                bonus
                + tuck_weight * self.tuck
                + SPAN_CATCH_BONUS * (self.span / 0.20).clamp_max(1.0)
            )
            if self.extended_tuck:
                bonus = (
                    bonus
                    + (TEACHER_ALIGN if self.teacher else ALIGNED_CLEARANCE_BONUS)
                    * self.aligned_clearance
                )
        if self.high:
            bilateral_work = launch.work.amin(-1)
            bonus = (
                bonus
                + HEIGHT_EXCESS * (self.rise - 0.12).clamp_min(0.0)
                + HEIGHT_VZ * (self.departure_vz - 1.2).clamp(0.0, 1.2)
                + HEIGHT_WORK * (bilateral_work / 30.0).clamp(0.0, 1.0)
                + HEIGHT_UTILIZATION
                * launch.utilization().amin(-1)
                * (bilateral_work / 5.0).clamp(0.0, 1.0)
            )
        achievement = base + quality * bonus
        onset = HEIGHT_IMPACT_BW if self.high else 8.0
        impact = ((self.land_peak / (9.81 * mass) - onset) / 12.0).clamp(0, 3)
        return torch.where(success, achievement, FAILURE) + IMPACT * impact

    def memory(self):
        return torch.stack(
            (
                self.supported,
                self.taken,
                self.landed,
                self.streak / 20.0,
                self.takeoff_ms / 1000.0,
                self.first_land_ms / 1000.0,
                self.start_z,
                self.rise,
                self.wheel,
                self.tuck,
                self.push,
                self.segment_start / 5.0,
                self.span,
                self.land_peak / 1000.0,
                self.touchdown_tilt,
                self.touchdown_down,
                self.takeoff_speed,
                self.forward_loss,
            ),
            -1,
        )


class Catch:
    """Measurable Motion check after the switch; never used to select the next owner."""

    def __init__(self, ref):
        self.good = torch.zeros_like(ref, dtype=torch.long)
        self.dual = torch.zeros_like(self.good)
        self.last_good = torch.zeros_like(ref, dtype=torch.bool)

    def tick(self, sample, elapsed_ms, catch_ms, forward, command, *, lateral=None):
        if elapsed_ms > catch_ms - STABLE_MS:
            self.dual.add_((sample["normal"] > 2.0).all(-1))
            self.last_good.copy_(catch_pose_ok(sample, forward, command, lateral))
            self.good.add_(self.last_good)

    def success(self, air, valid):
        return (
            valid
            & air.taken
            & air.landed
            & (self.dual > 3 * STABLE_MS // 5)
            & (self.good >= 95 * STABLE_MS // 100)
            & self.last_good
        )


def catch_pose_ok(sample, forward, command, lateral):
    lateral = sample["COMv"][:, 0] if lateral is None else lateral
    return (
        (sample["tilt"].abs().amax(-1) <= CATCH_TILT_RAD)
        & (sample["omega"].norm(dim=-1) <= 0.55)
        & (sample["COMv"][:, 2].abs() <= 0.18)
        & ((sample["root"][:, 2] - HEIGHT).abs() <= 0.05)
        & ((forward - command).abs() <= 0.35)
        & (lateral.abs() <= 0.25)
    )


def summarise_outcomes(
    speed_band, marks, statistics, *, tuck_course=False, height_course=False, whole=False
):
    """Reduce on the device, read one small receipt, keep empty populations null."""
    fields = (
        WHOLE_OUTCOME_FIELDS
        if whole
        else HEIGHT_OUTCOME_FIELDS
        if height_course
        else TUCK_OUTCOME_FIELDS
        if tuck_course
        else OUTCOME_FIELDS
    )
    counts = torch.stack(tuple(marks[key] for key in fields), -1).long()
    bands = counts.new_zeros((3, counts.shape[1]))
    bands.index_add_(0, speed_band, counts)
    values = torch.stack(tuple(value for value, _ in statistics.values()), -1)
    masks = torch.stack(tuple(mask for _, mask in statistics.values()), -1)
    samples = masks.sum(0)
    totals = torch.where(masks, values, 0.0).sum(0)
    maxima = values.masked_fill(~masks, -torch.inf).amax(0)
    impact = values.new_empty(0)
    if whole:
        vs, seen = statistics["impact_peak_BW"]
        ordered = vs.masked_fill(~seen, torch.inf).sort().values
        ranks = (seen.sum().clamp_min(1) - 1) * vs.new_tensor([0.5, 0.9])
        impact = torch.lerp(
            ordered[ranks.floor().long()], ordered[ranks.ceil().long()], ranks.frac()
        )
    packed = torch.cat((bands.flatten().float(), samples, totals, maxima, impact)).cpu().tolist()
    width = len(fields)
    band_counts = [list(map(int, packed[i * width : (i + 1) * width])) for i in range(3)]
    total_counts = dict(zip(fields, map(sum, zip(*band_counts, strict=True)), strict=True))
    n = len(statistics)
    samples, totals, maxima = (
        packed[3 * width + i * n : 3 * width + (i + 1) * n] for i in range(3)
    )

    def ratio(a, b):
        return total_counts[a] / total_counts[b] if total_counts[b] else None

    summary = dict(
        speed_bands=[dict(zip(fields, row, strict=True)) for row in band_counts],
        counts=total_counts,
        rates=dict(
            takeoff_rate=ratio("took_off", "attempted"),
            catch_rate=ratio("caught", "attempted"),
            catch_given_takeoff_rate=ratio("caught", "took_off"),
            plant_fault_rate=ratio("plant_fault", "attempted"),
            entry_near_command_rate=ratio("entry_near_command", "eligible"),
            fell_or_faulted_rate=ratio("fell_or_faulted", "attempted"),
            symmetric_takeoff_rate=ratio("symmetric_takeoff", "took_off"),
            level_takeoff_rate=ratio("level_takeoff", "took_off"),
            quality_catch_rate=ratio("quality_caught", "attempted"),
        ),
        statistic_samples=dict(zip(statistics, map(int, samples), strict=True)),
        means={
            key: total / size if size else None
            for key, total, size in zip(statistics, totals, samples, strict=True)
        },
        maxima={
            key: peak if size else None
            for key, peak, size in zip(statistics, maxima, samples, strict=True)
        },
    )
    if tuck_course:
        summary["rates"].update(
            tuck_given_takeoff_rate=ratio("tuck_milestone", "took_off"),
            caught_tuck_rate=ratio("caught_tuck", "attempted"),
            high_actual_entry_rate=ratio("high_actual_entry", "high_command_attempted"),
        )
        if not whole:
            summary["rates"]["quality_virtual_clear_rate"] = ratio(
                "quality_virtual_clear", "attempted"
            )
    if whole:
        seen = summary["statistic_samples"]["impact_peak_BW"]
        summary["percentiles"] = dict(
            impact_peak_p50_BW=packed[-2] if seen else None,
            impact_peak_p90_BW=packed[-1] if seen else None,
        )
        summary["rates"].update(
            short_shadow_false_positive_rate=ratio(
                "short_shadow_false_positive", "short_shadow_paired"
            ),
            moving_command_fraction=ratio("moving_command_attempted", "attempted"),
        )
    return band_counts, summary


class CourseWindow:
    """Advance DR only on completed relay episodes, in all sampled speed bands."""

    hard_level = 1

    def __init__(self):
        self.level = 0
        self.cohorts = 0
        self.counts = [[0] * len(OUTCOME_FIELDS) for _ in range(3)]

    def commands(self, rng, n):
        speed = rng.uniform(0.0, 2.0, n)
        speed[::8] = 0.0
        return speed

    def record(self, rows):
        self.cohorts += 1
        self.counts = [
            [a + b for a, b in zip(x, y, strict=True)]
            for x, y in zip(self.counts, rows, strict=True)
        ]

        def ready(i, row):
            counts = dict(zip(OUTCOME_FIELDS, row, strict=True))
            seen = counts["attempted"]
            return (
                seen >= 128
                and counts["fast"] >= 0.60 * seen
                and counts["quality_caught"] >= 0.45 * seen
                and (i == 0 or counts["quality_virtual_clear"] >= 0.30 * seen)
                and counts["plant_fault"] <= 0.01 * seen
            )

        if (
            self.level == 0
            and self.cohorts >= 20
            and all(ready(i, row) for i, row in enumerate(self.counts))
        ):
            self.level = 1
        if self.cohorts >= 20:
            self.cohorts = 0
            self.counts = [[0] * len(OUTCOME_FIELDS) for _ in range(3)]

    def state_dict(self):
        return dict(
            version=COURSE,
            level=self.level,
            cohorts=self.cohorts,
            counts=[list(x) for x in self.counts],
        )

    def restore(self, state):
        rows = state["counts"]
        if (
            state.get("version") != COURSE
            or state["level"] not in (0, 1)
            or not 0 <= state["cohorts"] < 20
            or len(rows) != 3
            or any(
                len(row) != len(OUTCOME_FIELDS) or any(type(x) is not int or x < 0 for x in row)
                for row in rows
            )
        ):
            raise ValueError("Jump relay saved course differs")
        self.level, self.cohorts = state["level"], state["cohorts"]
        self.counts = [list(x) for x in rows]


class TuckCourseWindow(CourseWindow):
    """Use normal completed PPO cohorts to unlock speed and only then harder DR."""

    window = 10
    hard_level = 2
    levels = ("low_mid_tuck", "full_speed_clearance", "full_speed_dr")
    approach_extra_ms = 600
    version = TUCK_COURSE
    fields = TUCK_OUTCOME_FIELDS

    def __init__(self):
        self.level = self.cohorts = self.qualified_windows = 0
        self._clear_counts()

    def _clear_counts(self):
        self.counts = [[0] * len(self.fields) for _ in range(3)]

    def commands(self, rng, n):
        if self.level:
            return super().commands(rng, n)
        speed = rng.uniform(0.32, 1.32, n)
        speed[::8] = 0.0
        # Keep a small high-command rehearsal slice and evaluate it separately.
        speed[1::8] = rng.uniform(1.34, 2.0, len(speed[1::8]))
        return speed

    def _qualifies(self):
        for i, row in enumerate(self.counts[: 2 + self.level]):
            c = dict(zip(TUCK_OUTCOME_FIELDS, row, strict=True))
            seen = c["attempted"]
            if not (
                seen >= 128
                and c["fast"] >= 0.60 * seen
                and c["caught"] >= 0.50 * seen
                and c["quality_caught"] >= 0.20 * seen
                and c["caught_tuck"] >= 0.25 * seen
                and c["plant_fault"] <= 0.01 * seen
            ):
                return False
            if self.level and i and c["quality_virtual_clear"] < 0.25 * seen:
                return False
            if i == 2 and (
                c["high_command_attempted"] < 128
                or c["high_actual_entry"] < 0.55 * c["high_command_attempted"]
            ):
                return False
        return True

    def record(self, rows):
        self.cohorts += 1
        self.counts = [
            [a + b for a, b in zip(x, y, strict=True)]
            for x, y in zip(self.counts, rows, strict=True)
        ]
        if self.cohorts == self.window:
            if self.level < self.hard_level and self._qualifies():
                self.qualified_windows += 1
                if self.qualified_windows == 2:
                    self.level += 1
                    self.qualified_windows = 0
            else:
                self.qualified_windows = 0
            self.cohorts = 0
            self._clear_counts()

    def state_dict(self):
        return dict(
            version=self.version,
            level=self.level,
            cohorts=self.cohorts,
            counts=[list(row) for row in self.counts],
            qualified_windows=self.qualified_windows,
        )

    def restore(self, state):
        if (
            state.get("version") != self.version
            or state["level"] not in range(len(self.levels))
            or not 0 <= state["cohorts"] < self.window
            or state["qualified_windows"] not in (0, 1)
            or (state["level"] == self.hard_level and state["qualified_windows"])
            or len(state["counts"]) != 3
            or any(
                len(row) != len(self.fields) or any(type(x) is not int or x < 0 for x in row)
                for row in state["counts"]
            )
        ):
            raise ValueError("Jump tuck course saved state differs")
        self.level = state["level"]
        self.cohorts = state["cohorts"]
        self.qualified_windows = state["qualified_windows"]
        self.counts = [list(row) for row in state["counts"]]


class TeacherCourseWindow(TuckCourseWindow):
    """Two four-cohort windows only count genuinely new physical starts."""

    window = 4
    version = TEACHER_COURSE
