"""Versioned inputs, physical outputs and finite training objective for Stair."""

from dataclasses import dataclass

from native_stand.experiments.config import JobConfig
from native_stand.tasks.motion.execution_limits import MotorLimits

INTERFACE = "stair_proprio25_v1"
ACTION = "stair_contact_handoff_050_80_v1"
TUCK_ACTION = "stair_contact_handoff_tuck060_80_v1"
NEW_ACTION = "stair_new_continuous_physical_v1"
ATOMIC_ACTION = "stair_atomic_physical025_v1"
PHYSICAL_ACTIONS = (NEW_ACTION, ATOMIC_ACTION)
CRITIC = "stair_v4_causal562_v1"
REWARD = "stair_contact_tuck_tread_stand_v1"
COURSE = "stair020_contact_stand_course_v1"
TREAD_REWARD = "stair_retract_dual_tread_hold_v2"
TREAD_COURSE = "stair020_dual_tread_then_stand_v2"
RECENTER_REWARD = "stair_coordinated_tuck_recenter_v3"
RECENTER_COURSE = "stair020_recenter_then_stand_v3"
NEW_REWARD = "stair020_continuous_support_v1"
NEW_COURSE = "stair020_edge_to_stand_v1"
ATOMIC_REWARD = "stair020_supported_rise025_v1"
ATOMIC_COURSE = "stair020_edge_to_stand025_v1"
ATOMIC_FAST_REWARD = "stair020_fluent_rise025_v2"
ATOMIC_FAST_COURSE = "stair020_impact_to_stand025_v2"
ATOMIC_ROLLING_REWARD = "stair020_rolling_rise025_v3"
POST_CLEAR_REWARD = "stair020_rolling_recenter025_v4"
ATOMIC_ROLLING_COURSE = "stair020_impact_to_rolling025_v3"
EDGE_CATCH_REWARD = "stair020_rolling_edge_catch025_v5"
EDGE_CATCH_COURSE = "stair020_impact_to_rolling_catch025_v4"
SHORT_TREAD_STOP_REWARD = "stair020_short_tread_stop025_v6"
SHORT_TREAD_STOP_COURSE = "stair020_impact_to_short_tread_stop025_v5"
MOTION_RECEIVE_REWARD = "stair020_motion_receive025_v7"
MOTION_RECEIVE_COURSE = "stair020_impact_to_motion_receive025_v6"
MOTION_RECEIVE_TRANSFER = "stair_motion_receive_balance_v1"
MOTION_RECEIVE_DENSE_REWARD = "stair020_motion_receive_dense025_v8"
MOTION_RECEIVE_DENSE_COURSE = "stair020_support_to_motion_receive025_v7"
MOTION_RECEIVE_DENSE_TRANSFER = "stair_motion_receive_reseed_balance_v1"
MOTION_RECEIVE_SYM_REWARD = "stair020_motion_receive_sym_v9"
MOTION_RECEIVE_SYM_COURSE = "stair020_support_to_motion_receive_sym025_v8"
MOTION_RECEIVE_SYM_TRANSFER = "stair_motion_receive_sym_reseed_new_grant_v1"
MOTION_RECEIVE_EARLY_REWARD = "stair020_early_handoff025_v10"
MOTION_RECEIVE_EARLY_COURSE = "stair020_early_handoff025_v9"
MOTION_RECEIVE_EARLY_TRANSFER = "stair_early_handoff_balance_v1"
MOTION_RECEIVE_QUICK_TUCK_REWARD = "stair020_quick_tuck_stick025_v11"
MOTION_RECEIVE_QUICK_TUCK_COURSE = "stair020_quick_tuck_stick025_v10"
MOTION_RECEIVE_QUICK_TUCK_TRANSFER = "stair_quick_tuck_stick_balance_v1"
MOTION_RECEIVE_SETTLE_REWARD = "stair020_settle_early_support025_v12"
MOTION_RECEIVE_SETTLE_COURSE = "stair020_settle_early_support025_v11"
MOTION_RECEIVE_SETTLE_GRANT = "stair_settle_v12_actor_new_grant_v1"
MOTION_RECEIVE_HOLD_REWARD = "stair020_handoff_hold025_v13"
MOTION_RECEIVE_HOLD_COURSE = "stair020_handoff_hold025_v12"
MOTION_RECEIVE_HOLD_GRANT = "stair_handoff_hold_v13_actor_new_grant_v1"
MOTION_RECEIVE_PURE_SUPPORT_REWARDS = (MOTION_RECEIVE_SETTLE_REWARD, MOTION_RECEIVE_HOLD_REWARD)
MOTION_RECEIVE_QUICK_TUCK_REWARDS = (
    MOTION_RECEIVE_QUICK_TUCK_REWARD,
    *MOTION_RECEIVE_PURE_SUPPORT_REWARDS,
)
MOTION_RECEIVE_EARLY_REWARDS = (MOTION_RECEIVE_EARLY_REWARD, *MOTION_RECEIVE_QUICK_TUCK_REWARDS)
MOTION_RECEIVE_SYMMETRIC_REWARDS = (MOTION_RECEIVE_SYM_REWARD, *MOTION_RECEIVE_EARLY_REWARDS)
MOTION_RECEIVE_TRAINING_REWARDS = (MOTION_RECEIVE_DENSE_REWARD, *MOTION_RECEIVE_SYMMETRIC_REWARDS)
MOTION_RECEIVE_REWARDS = (MOTION_RECEIVE_REWARD, *MOTION_RECEIVE_TRAINING_REWARDS)
SHORT_TREAD_GRANT_KEY = "stair_short_tread_grant"
SHORT_TREAD_GRANT_VERSION = "stair_short_tread_stop_grant_v1"
CONTINUATION_KEY = "stair_tread_continuation"
SERIAL_CONTINUATION = "stair_rolling_full_execution_v1"
POST_CLEAR_CONTINUATION = "stair_rolling_recenter_full_v1"
EDGE_CATCH_CONTINUATION = "stair_rolling_edge_catch_full_v1"
GRANT_CONTINUATION = "stair_rolling_full_new_grant_v1"
FAULT_CONTINUATION = "stair_rolling_full_after_fault_v1"
ROLLING_REWARD_TRANSITIONS = {
    POST_CLEAR_CONTINUATION: (ATOMIC_ROLLING_REWARD, POST_CLEAR_REWARD),
    EDGE_CATCH_CONTINUATION: (POST_CLEAR_REWARD, EDGE_CATCH_REWARD),
}
ROLLING_FULL_CONTINUATIONS = (
    SERIAL_CONTINUATION,
    *ROLLING_REWARD_TRANSITIONS,
    GRANT_CONTINUATION,
    FAULT_CONTINUATION,
)
SERIAL_EXECUTION_KEY = "stair_execution_optimization"
SERIAL_EXECUTION = "stair_serial_compact_v1"
PIPELINED_EXECUTION = "stair_pipelined_geometry_v2"
ROLLING_EXECUTIONS = (SERIAL_EXECUTION, PIPELINED_EXECUTION)
ROLLING_REWARDS = (ATOMIC_ROLLING_REWARD, POST_CLEAR_REWARD, EDGE_CATCH_REWARD)
DELAYED_HANDOFF_REWARDS = (SHORT_TREAD_STOP_REWARD, *MOTION_RECEIVE_REWARDS)
EDGE_CATCH_REWARDS = (EDGE_CATCH_REWARD, *DELAYED_HANDOFF_REWARDS)
PIPELINED_REWARDS = (*ROLLING_REWARDS, *DELAYED_HANDOFF_REWARDS)
ATOMIC_TIMED_REWARDS = (ATOMIC_FAST_REWARD, *PIPELINED_REWARDS)
ATOMIC_REWARDS = (ATOMIC_REWARD, *ATOMIC_TIMED_REWARDS)
CONTINUOUS_REWARDS = (NEW_REWARD, *ATOMIC_REWARDS)
STAIR_IMPACT_SOLVER = {
    "version": "stair_impact_tgs64_v1",
    "position_iterations": 64,
    "velocity_iterations": 6,
}
TREAD_TICKS = 150
FRAME_DIM = 22
ACTOR_DIM = 25
CRITIC_DIM = 562
PHYSICS_DT = 0.001
POLICY_DT = 0.01
STAND_HEIGHT = 0.34
ATOMIC_STAND_HEIGHT = 0.25
ATOMIC_STAND_TOLERANCE_M = 0.025
ROLLING_FORWARD_BOUNDS_MPS = (-0.10, 2.50)
ROLLING_LATERAL_MAX_MPS = 0.25
STOP_FORWARD_BOUNDS_MPS = (-0.15, 0.25)
STOP_LATERAL_MAX_MPS = 0.20
SHORT_TREAD_LENGTH_M = 0.50
SHORT_TREAD_REAR_MARGIN_M = 0.02
SHORT_TREAD_FRONT_TARGET_M = 0.48
HANDOFF_DELAY_MS_BOUNDS = (15, 40)
APPROACH_SPEED_RANGE_MPS = (1.10, 2.05)
APPROACH_YAW_RANGE_RAD_S = (-0.10, 0.10)
ATTITUDE_GUARD_PITCH_RAD = 0.85
ATTITUDE_GUARD_ROLL_RAD = 0.50
APPROACH_HEIGHT = 0.40
APPROACH_SPEED = 2.0
APPROACH_SECONDS = 6.0
STAIR_SECONDS = 3.0
NEW_STAIR_SECONDS = 5.0
STAND_TICKS = 500
HEIGHT_RAMP = 0.50
SPEED_RAMP = 0.50
TARGET_BLEND_SECONDS = 0.03
CENTER_HOLD_SECONDS = 0.30
CENTER_RAMP_SECONDS = 0.50
CONTACT_MIN_N = 5.0
CONTACT_PATCH = {"normal_min": 0.5, "point_margin_m": 0.015, "separation_m": 0.006}
# Unload, shorten, rearward swing, lift, cross, regain support; then posture,
# effort against the riser, standing density, terminal success and failure.
WEIGHTS = (0.35, 1.20, 0.75, 2.10, 2.50, 1.0, -0.6, -0.6, 2.0, 5.0, -3.0)
# Six best-progress terms, then posture / wall motor costs, standing density
# and terminal outcomes. V2 also has a one-time true load transfer award.
TREAD_WEIGHTS = (0.50, 2.25, 1.50, 1.75, 0.50, 3.0, -0.6, -1.0, 2.0, 5.0, -3.0, 3.0)
NEW_WEIGHTS = (0.50, 2.25, 1.50, 1.75, 1.25, 3.0, -0.6, -1.0, 0.40, 8.0, -5.0, 2.0)
ATOMIC_WEIGHTS = (0.50, 2.25, 1.50, 1.75, 1.25, 0.75, -0.85, -1.0, 0.50, 8.0, -5.0, 0.0)
SETTLE_WEIGHTS = (*ATOMIC_WEIGHTS[:4], 0.50, *ATOMIC_WEIGHTS[5:])
REWARD_CONTRACTS = {
    REWARD: (COURSE, WEIGHTS),
    TREAD_REWARD: (TREAD_COURSE, TREAD_WEIGHTS),
    RECENTER_REWARD: (RECENTER_COURSE, TREAD_WEIGHTS),
    NEW_REWARD: (NEW_COURSE, NEW_WEIGHTS),
    ATOMIC_REWARD: (ATOMIC_COURSE, ATOMIC_WEIGHTS),
    ATOMIC_FAST_REWARD: (ATOMIC_FAST_COURSE, ATOMIC_WEIGHTS),
    ATOMIC_ROLLING_REWARD: (ATOMIC_ROLLING_COURSE, ATOMIC_WEIGHTS),
    POST_CLEAR_REWARD: (ATOMIC_ROLLING_COURSE, ATOMIC_WEIGHTS),
    EDGE_CATCH_REWARD: (EDGE_CATCH_COURSE, ATOMIC_WEIGHTS),
    SHORT_TREAD_STOP_REWARD: (SHORT_TREAD_STOP_COURSE, ATOMIC_WEIGHTS),
    MOTION_RECEIVE_REWARD: (MOTION_RECEIVE_COURSE, ATOMIC_WEIGHTS),
    MOTION_RECEIVE_DENSE_REWARD: (MOTION_RECEIVE_DENSE_COURSE, ATOMIC_WEIGHTS),
    MOTION_RECEIVE_SYM_REWARD: (MOTION_RECEIVE_SYM_COURSE, ATOMIC_WEIGHTS),
    MOTION_RECEIVE_EARLY_REWARD: (MOTION_RECEIVE_EARLY_COURSE, ATOMIC_WEIGHTS),
    MOTION_RECEIVE_QUICK_TUCK_REWARD: (MOTION_RECEIVE_QUICK_TUCK_COURSE, ATOMIC_WEIGHTS),
    MOTION_RECEIVE_SETTLE_REWARD: (MOTION_RECEIVE_SETTLE_COURSE, SETTLE_WEIGHTS),
    MOTION_RECEIVE_HOLD_REWARD: (MOTION_RECEIVE_HOLD_COURSE, SETTLE_WEIGHTS),
}
CHANNELS = (
    "left_hip_pitch",
    "left_active_link_pitch",
    "left_wheel_spin",
    "right_hip_pitch",
    "right_active_link_pitch",
    "right_wheel_spin",
)


@dataclass(frozen=True)
class StairTask:
    job: JobConfig

    @property
    def actor_dim(self):
        return self.job.model.actor_input

    @property
    def critic_dim(self):
        return self.job.model.critic_input

    @property
    def action_dim(self):
        return len(CHANNELS)


def build_task(job):
    if job.algorithm == "distillation":
        if job.action.version == ATOMIC_ACTION:
            from .atomic import validate_job

            validate_job(job)
            return StairTask(job)
        from . import autonomous_supervision, bridge_supervision

        contract = (
            autonomous_supervision
            if job.action.version
            in (autonomous_supervision.OUTPUT, autonomous_supervision.COMPOSED_OUTPUT)
            else bridge_supervision
        )
        contract.validate_job(job)
        return StairTask(job)
    from . import firmware_relay, motion_receive, phase2, short_tread

    if job.action.version == phase2.ACTION or job.reward.version in (
        phase2.REWARD,
        phase2.PLACEMENT_REWARD,
        phase2.SUPPORT_REWARD,
    ):
        phase2.validate_job(job)
        return StairTask(job)

    course, weights = REWARD_CONTRACTS.get(job.reward.version, (None, None))
    prepared = job.assets.get("preparation_only") is True
    relay = (
        job.curriculum.version == firmware_relay.COURSE
        or job.reward.version == firmware_relay.REWARD
        or firmware_relay.ASSET in job.assets
    )
    independent = (
        job.curriculum.version == short_tread.COURSE
        or job.reward.version == short_tread.REWARD
        or short_tread.ASSET in job.assets
    )
    fields = {}
    stages = ()
    if independent:
        short_tread.validate_preparation(job)
        if job.reward.version != short_tread.REWARD:
            raise ValueError("Independent short-tread reward version differs")
        course, weights = short_tread.COURSE, firmware_relay.WEIGHTS
        fields, stages = short_tread.reward_fields(), firmware_relay.stages()
    elif relay:
        if (
            job.limits.smoke_updates
            or job.reward.version != firmware_relay.REWARD
            or job.assets.get(firmware_relay.ASSET) != firmware_relay.recipe()
            or (
                not prepared
                and job.assets.get(firmware_relay.RUNTIME, {}).get("paired")
                not in tuple(
                    firmware_relay.paired_recipe(v) for v in firmware_relay.PAIRED_VERSIONS
                )
            )
        ):
            raise ValueError(
                "Stair firmware relay requires the declared live paired execution contract"
            )
        course, weights = firmware_relay.COURSE, firmware_relay.WEIGHTS
        fields, stages = firmware_relay.reward_fields(), firmware_relay.stages()
    receive = job.reward.version in MOTION_RECEIVE_REWARDS
    symmetric = job.reward.version in MOTION_RECEIVE_SYMMETRIC_REWARDS
    quick_tuck = job.reward.version in MOTION_RECEIVE_QUICK_TUCK_REWARDS
    settle = job.reward.version in MOTION_RECEIVE_PURE_SUPPORT_REWARDS
    hold = job.reward.version == MOTION_RECEIVE_HOLD_REWARD
    warmup = (
        40
        if receive
        else 2
        if job.reward.version in CONTINUOUS_REWARDS or relay or independent
        else 0
    )
    if settle:
        from .landing_settle import CRITIC_ONLY_UPDATES

        warmup = CRITIC_ONLY_UPDATES
    if receive:
        options = {
            "dense": job.reward.version in MOTION_RECEIVE_TRAINING_REWARDS,
            "symmetric": symmetric,
            "early": job.reward.version in MOTION_RECEIVE_EARLY_REWARDS,
            "quick_tuck": quick_tuck,
            "settle": settle,
        }
        fields, stages = (
            motion_receive.reward_fields(**options, hold=hold),
            motion_receive.stages(**options),
        )
    new = job.reward.version in CONTINUOUS_REWARDS
    atomic = job.reward.version in ATOMIC_REWARDS
    new, atomic = new or relay or independent, atomic or relay or independent
    interface, actor_dim, action, leg, wheel = INTERFACE, ACTOR_DIM, ACTION, 0.50, 80.0
    if new:
        from .autonomous_supervision import DIM, INPUT

        interface, actor_dim, action, leg, wheel = INPUT, DIM, NEW_ACTION, 0.15, 100.0
        if atomic:
            from . import atomic as atomic_contract

            interface, actor_dim, action = atomic_contract.INPUT, atomic_contract.DIM, ATOMIC_ACTION
    elif job.reward.version == RECENTER_REWARD:
        action = TUCK_ACTION
    continuation_mode = job.assets.get(CONTINUATION_KEY, {}).get("mode")
    rolling_full = job.assets.get(SERIAL_EXECUTION_KEY) in ROLLING_EXECUTIONS and (
        (
            continuation_mode in (SERIAL_CONTINUATION, GRANT_CONTINUATION, FAULT_CONTINUATION)
            and job.reward.version in ROLLING_REWARDS
        )
        or ROLLING_REWARD_TRANSITIONS.get(continuation_mode, (None, None))[1] == job.reward.version
    )
    init_mode = "scratch"
    if not prepared:
        if relay or rolling_full or job.reward.version in (TREAD_REWARD, RECENTER_REWARD):
            init_mode = "full"
        elif new:
            init_mode = "actor_only"
    if (
        (job.task, job.algorithm, job.backend) != ("stair", "ppo", "isaac")
        or job.model.kind != "mlp"
        or (
            job.model.interface,
            job.model.actor_input,
            job.model.critic_input,
            job.model.critic_privileged_version,
            job.model.action_version,
        )
        != (interface, actor_dim, CRITIC_DIM, CRITIC, action)
        or (
            job.observation.frame_dim,
            job.observation.actor_dim,
            job.observation.critic_dim,
            job.observation.leg_input_scale_rad,
            job.observation.wheel_input_scale_rad_s,
        )
        != (FRAME_DIM, actor_dim, CRITIC_DIM, 1.5, 100.0)
        or (
            job.action.version,
            job.action.order,
            job.action.leg_scale_rad,
            job.action.wheel_scale_rad_s,
        )
        != (action, CHANNELS, leg, wheel)
        or job.control.effort_limits_nm != MotorLimits().caps
        or (
            job.control.physics_dt_s,
            job.control.pd_dt_s,
            job.control.policy_dt_s,
            job.control.leg_kp,
            job.control.leg_kd,
            job.control.wheel_kv,
            job.control.height_command_m,
        )
        != (
            PHYSICS_DT,
            0.005,
            POLICY_DT,
            40.0,
            2.0,
            0.2,
            ATOMIC_STAND_HEIGHT if atomic else STAND_HEIGHT,
        )
        or job.reward.weights != weights
        or job.reward.fields != fields
        or (
            job.reward.version in (POST_CLEAR_REWARD, EDGE_CATCH_REWARD)
            and not (prepared or rolling_full)
        )
        or (job.curriculum.version, job.curriculum.stage) != (course, 0)
        or tuple(job.curriculum.stages) != stages
        or job.initialization.mode != init_mode
        or job.ppo.critic_warmup_updates != warmup
        or (
            receive
            and (
                job.ppo.learning_rate,
                job.ppo.exploration_leg_rad,
                job.ppo.exploration_wheel_rad_s,
            )
            != (
                (1.0e-5, 0.015, 2.0)
                if hold
                else (1.2e-5, 0.018, 2.0)
                if quick_tuck
                else (1e-5, 0.015, 2.0)
                if symmetric
                else (7.5e-6, 0.012, 1.5)
            )
        )
        or (
            symmetric
            and (job.ppo.critic_learning_rate, job.ppo.gamma, job.ppo.lam, job.ppo.clip)
            != (9e-5, 0.995, 0.97, 0.12)
        )
        or job.ppo.dq_gain_coefficient != 0
        or job.ppo.boundary_coefficient != 0
        or job.evaluation.protocol_version != "stair_training_only_v1"
        or job.evaluation.conditions
    ):
        raise ValueError(
            "独立 Stair 需要与配方匹配的观测、动作、奖励、课程与初始化合同（25D / 49D / 31D）"
        )
    return StairTask(job)
