"""Versioned inputs, physical outputs and finite training objective for Stair."""

from dataclasses import dataclass

from native_stand.experiments.config import JobConfig
from native_stand.tasks.motion.execution_limits import MotorLimits

INTERFACE = "stair_proprio25_v1"
ACTION = "stair_contact_handoff_050_80_v1"
CRITIC = "stair_v4_causal562_v1"
REWARD = "stair_contact_tuck_tread_stand_v1"
COURSE = "stair020_contact_stand_course_v1"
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
        return ACTOR_DIM

    @property
    def critic_dim(self):
        return CRITIC_DIM

    @property
    def action_dim(self):
        return len(CHANNELS)


def build_task(job):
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
        != (INTERFACE, ACTOR_DIM, CRITIC_DIM, CRITIC, ACTION)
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
        != (ACTION, CHANNELS, 0.50, 80.0)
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
        or job.reward.version != REWARD
        or job.reward.weights != WEIGHTS
        or job.reward.fields
        or (job.curriculum.version, job.curriculum.stage) != (COURSE, 0)
        or job.curriculum.stages
        or job.initialization.mode != "scratch"
        or job.ppo.critic_warmup_updates != 0
        or job.ppo.dq_gain_coefficient != 0
        or job.ppo.boundary_coefficient != 0
        or job.evaluation.protocol_version != "stair_training_only_v1"
        or job.evaluation.conditions
    ):
        raise ValueError("独立 Stair 需要显式 25D／562D、050/80、有限训练和 scratch 合同")
    return StairTask(job)
