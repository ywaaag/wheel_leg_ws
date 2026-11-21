"""Reachable Jump objectives with physical event rewards and explicit goals."""

import math
from dataclasses import dataclass, replace

from . import launch_shape
from .adaptive_course import AdaptiveCourse, Level
from .dense_reward import RewardConfig, TaskSpec

PROFILE = "jump_first_takeoff_course_v1"
REWARD = "jump_physical_skill_events_reward_v1"
STATIONARY = "stationary_jump_motion_limits_v1"
STATIONARY_REWARD = "jump_stationary_skill_events_reward_v2"
PUSH_EFFORT = "leg_motor_upward_record_v1"
PUSH_EFFORT_REWARD = "jump_stationary_push_effort_reward_v3"
MECHANICAL_STOPS_REWARD = "jump_stationary_mechanical_stops_reward_v4"
CONFIRMED_LAUNCH = "leg_motor_confirmed_launch_v2"
LANDING_RECOVERY_REWARD = "jump_stationary_landing_recovery_reward_v5"
LANDING_RESTART = "preserve_stage_new_landing_scoring"
COMPLETE_PRACTICE_RESTART = "preserve_stage_add_complete_practice"
CRITIC = "jump_isaac_skill_execution_critic_v2"
EXPLORATION = "fixed_physical_Normal_v1"
TAKEOFF, LANDING, COMPLETE = range(3)


@dataclass(frozen=True)
class SkillLevel(Level):
    objective: int = COMPLETE

    def __post_init__(self):
        if type(self.objective) is not int or self.objective not in (TAKEOFF, LANDING, COMPLETE):
            raise ValueError("Explicit takeoff/landing/complete Jump objective required")


@dataclass(frozen=True)
class SkillTaskSpec(TaskSpec):
    objective: int = COMPLETE
    takeoff_clearance_m: float = 0.005

    def __post_init__(self):
        super().__post_init__()
        if type(self.objective) is not int or self.objective not in (TAKEOFF, LANDING, COMPLETE):
            raise ValueError("Unknown Jump skill objective")
        if not 0.002 < self.takeoff_clearance_m <= self.target_clearance_m:
            raise ValueError("Explicit real-wheel clearance for active takeoff required")


def enabled(job):
    return job.assets.get("jump_objective") == PROFILE


def stationary(job):
    value = job.assets.get("jump_stationary_motion")
    if value not in (None, STATIONARY):
        raise ValueError("Unknown explicit stationary Jump motion limits")
    if value is not None and not enabled(job):
        raise ValueError("Stationary motion limits require the physical Jump skill course")
    if (
        value is not None
        and job.assets.get("jump_entry_profile") != "stationary_supported_attempt_v1"
    ):
        raise ValueError("Stationary motion limits require matching C entry profile")
    return value == STATIONARY


def push_effort(job):
    value = job.assets.get("jump_push_effort")
    if value not in (None, PUSH_EFFORT, CONFIRMED_LAUNCH):
        raise ValueError("Unknown explicit Jump motor effort profile")
    if value is not None and not stationary(job):
        raise ValueError("Jump motor effort profile requires stationary skill course")
    return value is not None


def config_version(config):
    if config.launch_shape:
        return launch_shape.REWARD
    if config.landing_recovery_credit:
        return LANDING_RECOVERY_REWARD
    if config.airborne_recovery:
        return MECHANICAL_STOPS_REWARD
    if config.w_push_effort:
        return PUSH_EFFORT_REWARD
    return STATIONARY_REWARD if config.maximum_horizontal_speed_m_s else REWARD


def reward_version(job):
    if launch_shape.enabled(job):
        from .outcome import isaac_contact

        if (
            not push_effort(job)
            or job.assets.get("jump_push_effort") != CONFIRMED_LAUNCH
            or not isaac_contact(job)
            or job.assets.get("jump_ground") != "native_plane_v1"
            or job.assets.get("jump_balance_collection") is not None
        ):
            raise ValueError(
                "Jump launch shape needs native Plane and measured-contact skill practice"
            )
        return launch_shape.REWARD
    if job.assets.get("jump_push_effort") == CONFIRMED_LAUNCH:
        from .outcome import isaac_contact

        if not push_effort(job) or not isaac_contact(job):
            raise ValueError("Landing recovery credit requires the Isaac measured-contact profile")
        return LANDING_RECOVERY_REWARD
    if job.assets.get("jump_mechanical_stops") is not None:
        if not push_effort(job):
            raise ValueError("Mechanical stop course requires the stationary push-effort profile")
        return MECHANICAL_STOPS_REWARD
    return (
        PUSH_EFFORT_REWARD if push_effort(job) else STATIONARY_REWARD if stationary(job) else REWARD
    )


def reward_config(job=None):
    config = replace(
        RewardConfig(),
        require_crouch=False,
        goal_gate_landing=False,
        no_takeoff_deadline_s=3.0,
        airborne_dwell_s=0.020,
        takeoff_min_vz_m_s=0.15,
        w_crouch=0.0,
        w_push=0.0,
        w_extension=0.0,
        w_air_shape=0.0,
        w_cushion=0.0,
        w_settle=0.0,
        w_velocity_potential=1.0,
        potential_events=False,
        w_takeoff=6.0,
        w_air_rise=4.0,
        w_apex=2.0,
        w_landing=10.0,
        w_handover=42.0,
        complete_partial_reward_scale=0.25,
        failure_cost=40.0,
        timeout_cost=40.0,
        w_time=1.0,
        stable_vxy_m_s=0.5,
        w_drift=0.05,
    )

    if job is not None and stationary(job):
        config = replace(
            config,
            maximum_horizontal_speed_m_s=1.0,
            maximum_body_omega_rad_s=1.0,
            w_horizontal_speed=2.0,
            w_body_omega=1.0,
            w_wheel_speed=0.2,
            wheel_speed_reference_rad_s=1.0 / 0.06,
        )
    if job is not None and push_effort(job):
        config = replace(
            config,
            w_push=4.0,
            w_push_effort=4.0,
            push_cost_scale=0.0,
            w_air_rise=8.0,
            failure_cost=80.0,
            timeout_cost=80.0,
            airborne_recovery=job.assets.get("jump_mechanical_stops") is not None,
        )
    if job is not None and job.assets.get("jump_push_effort") == CONFIRMED_LAUNCH:
        config = replace(
            config,
            landing_recovery_credit=True,
            w_velocity_potential=0.0,
            w_push=3.0,
            w_push_effort=3.0,
            w_air_rise=6.0,
            w_air_shape=1.0,
            w_cushion=1.5,
            w_settle=1.5,
        )
    if job is not None and launch_shape.enabled(job):
        config = replace(
            config,
            launch_shape=True,
            w_push_effort=8.0,
            w_air_tuck=4.0,
            w_pre_extension=4.0,
            w_symmetry=3.0,
            failure_cost=120.0,
            timeout_cost=120.0,
        )
    return config


def critic_version(job):
    from .isaac_contract import CRITIC as BASE

    return launch_shape.CRITIC if launch_shape.enabled(job) else CRITIC if enabled(job) else BASE


def landing_scoring_source(source_course, target_course):
    """Only the landing-practice quota may change across this course migration."""
    cfg = dict(target_course["config"])
    if cfg.pop("takeoff_landing_every", 0) != 2:
        return False
    return source_course == dict(target_course, config=cfg)


def complete_practice_source(source_course, target_course):
    """Only change sampling frequency; preserve goals, windows and plant/DR."""
    if not isinstance(source_course, dict) or not isinstance(target_course, dict):
        return False
    old, new = dict(source_course.get("config", {})), dict(target_course.get("config", {}))
    every = new.pop("landing_complete_every", 0)
    return (
        old.pop("landing_complete_every", 0) == 0
        and type(every) is int
        and every >= 2
        and dict(source_course, config=old) == dict(target_course, config=new)
    )


def validate(job):
    if not enabled(job):
        if launch_shape.enabled(job):
            raise ValueError("Jump launch shape requires the explicit Isaac skill course")
        if job.assets.get("jump_course", {}).get("config", {}).get("landing_complete_every"):
            raise ValueError("Complete practice requires the explicit Jump skill course")
        return
    course = job.assets["jump_course"]
    validated_course = AdaptiveCourse(seed=0, **course)
    levels = [SkillLevel(**row) for row in course["levels"]]
    for row in levels:
        SkillTaskSpec(
            "ground_active_jump",
            course.get("config", {}).get("active_horizon_s", 16.0),
            1.0,
            target_rise_m=row.rise_m,
            target_clearance_m=row.clearance_m,
            air_leg_m=row.air_leg_m,
            objective=row.objective,
        )
    if (
        len(levels) < 3
        or [row.objective for row in levels[:2]] != [TAKEOFF, LANDING]
        or any(row.objective != COMPLETE for row in levels[2:])
        or any(row.active_time_share != 1.0 for row in levels)
        or course.get("config", {}).get("require_landing_rehearsal", True)
    ):
        raise ValueError("Jump skill course must progress takeoff -> landing -> complete")
    c = reward_config(job)
    practice_every = validated_course.config.takeoff_landing_every
    if practice_every != (2 if c.landing_recovery_credit else 0):
        raise ValueError(
            "Landing recovery requires every second takeoff lesson to practice landing"
        )
    if validated_course.config.landing_complete_every and (
        job.reward.version not in (LANDING_RECOVERY_REWARD, launch_shape.REWARD)
        or job.assets.get("jump_statistics") != "cohort_sufficient_statistics_v1"
        or replace(levels[1], name=levels[2].name, objective=COMPLETE) != levels[2]
    ):
        raise ValueError("Complete practice requires landing recovery and matching low goals")
    if c.launch_shape and any(row.air_leg_m >= 0.28 for row in levels):
        raise ValueError("Jump launch shape needs a tuck target shorter than the standing legs")
    partial = (
        c.w_push
        + c.w_push_effort
        + c.w_takeoff
        + c.w_air_rise
        + c.w_apex
        + c.w_air_shape
        + c.w_cushion
        + c.w_settle
        + c.w_air_tuck
    )
    complete_partial = (partial + c.w_landing) * c.complete_partial_reward_scale
    terminal = min(c.failure_cost, c.timeout_cost) * math.exp(
        -c.discount_rate_s * validated_course.config.active_horizon_s
    )
    if terminal <= max(partial, complete_partial):
        raise ValueError("Discounted terminal cost must exceed all incomplete skill credit")
    if job.assets.get("jump_exploration") != EXPLORATION:
        raise ValueError("New Jump skill course requires explicit fixed physical exploration")
    if job.ppo.entropy_coef != 0:
        raise ValueError("Fixed Normal std has no mean entropy gradient; declare coefficient zero")
    if any(
        not math.isfinite(v) or v <= 0
        for v in (job.ppo.exploration_leg_rad, job.ppo.exploration_wheel_rad_s)
    ):
        raise ValueError("Finite positive physical exploration std required")
    if job.reward.version != reward_version(
        job
    ) or job.model.critic_privileged_version != critic_version(job):
        raise ValueError("Jump skill reward and causal Critic must have distinct identities")
    width = 5593 + (len(launch_shape.BEST) + 2 if c.launch_shape else 0)
    if job.backend != "isaac" or (job.model.critic_input, job.observation.critic_dim) != (
        width,
        width,
    ):
        raise ValueError("Jump skill Critic requires its explicit Isaac layout")
