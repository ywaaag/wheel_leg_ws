"""Versioned inputs, physical outputs and finite training objective for Stair."""

from dataclasses import dataclass

from native_stand.experiments.config import JobConfig
from native_stand.tasks.motion.execution_limits import MotorLimits

INTERFACE = "stair_proprio25_v1"
ACTION = "stair_contact_handoff_050_80_v1"
TUCK_ACTION = "stair_contact_handoff_tuck060_80_v1"
CRITIC = "stair_v4_causal562_v1"
REWARD = "stair_contact_tuck_tread_stand_v1"
COURSE = "stair020_contact_stand_course_v1"
TREAD_REWARD = "stair_retract_dual_tread_hold_v2"
TREAD_COURSE = "stair020_dual_tread_then_stand_v2"
RECENTER_REWARD = "stair_coordinated_tuck_recenter_v3"
RECENTER_COURSE = "stair020_recenter_then_stand_v3"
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
APPROACH_HEIGHT = 0.40
APPROACH_SPEED = 2.0
APPROACH_SECONDS = 6.0
STAIR_SECONDS = 3.0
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
REWARD_CONTRACTS = {
    REWARD: (COURSE, WEIGHTS),
    TREAD_REWARD: (TREAD_COURSE, TREAD_WEIGHTS),
    RECENTER_REWARD: (RECENTER_COURSE, TREAD_WEIGHTS),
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
        from . import autonomous_supervision, bridge_supervision

        contract = (
            autonomous_supervision
            if job.action.version
            in (autonomous_supervision.OUTPUT, autonomous_supervision.COMPOSED_OUTPUT)
            else bridge_supervision
        )
        contract.validate_job(job)
        return StairTask(job)
    course, weights = REWARD_CONTRACTS.get(job.reward.version, (None, None))
    prepared = job.assets.get("preparation_only") is True
    init_mode = (
        "full"
        if job.reward.version in (TREAD_REWARD, RECENTER_REWARD) and not prepared
        else "scratch"
    )
    action = TUCK_ACTION if job.reward.version == RECENTER_REWARD else ACTION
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
        != (INTERFACE, ACTOR_DIM, CRITIC_DIM, CRITIC, action)
        or (
            job.observation.frame_dim,
            job.observation.actor_dim,
            job.observation.critic_dim,
            job.observation.leg_input_scale_rad,
            job.observation.wheel_input_scale_rad_s,
        )
        != (FRAME_DIM, ACTOR_DIM, CRITIC_DIM, 1.5, 100.0)
        or (
            job.action.version,
            job.action.order,
            job.action.leg_scale_rad,
            job.action.wheel_scale_rad_s,
        )
        != (action, CHANNELS, 0.50, 80.0)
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
        != (PHYSICS_DT, 0.005, POLICY_DT, 40.0, 2.0, 0.2, STAND_HEIGHT)
        or job.reward.weights != weights
        or job.reward.fields
        or (job.curriculum.version, job.curriculum.stage) != (course, 0)
        or job.curriculum.stages
        or job.initialization.mode != init_mode
        or job.ppo.critic_warmup_updates != 0
        or job.ppo.dq_gain_coefficient != 0
        or job.ppo.boundary_coefficient != 0
        or job.evaluation.protocol_version != "stair_training_only_v1"
        or job.evaluation.conditions
    ):
        raise ValueError("独立 Stair 需要显式 25D／562D 及匹配的动作、奖励、课程与初始化合同")
    return StairTask(job)
