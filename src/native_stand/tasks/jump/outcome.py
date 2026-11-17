"""Unassisted result-based Jump recipe; no trainer, control replacement or IO."""

from dataclasses import replace

from .dense_reward import RewardConfig

PROFILE = "jump_unassisted_outcome_v1"
REWARD = "jump_unassisted_outcome_reward_v3"
CONFIG_ID = 0x4A050402
REQUEST_AFTER_MS = 300
ATTEMPT_PROFILE = "supported_attempt_entry_v1"
ATTEMPT_CONFIG_ID = 0x4A050403


def attempt_entry(job):
    profile = job.assets.get("jump_entry_profile")
    if profile not in (None, ATTEMPT_PROFILE):
        raise ValueError("Unknown explicit Jump entry profile")
    if profile is not None:
        from . import skill_course

        if not skill_course.enabled(job):
            raise ValueError("Supported attempts require the physical Jump skill course")
    return profile == ATTEMPT_PROFILE


def request_phase(phase, *, supported_attempt=False):
    return (phase == 9) | (supported_attempt & ((phase == 3) | (phase == 4) | (phase == 5)))


def enabled(job):
    from .skill_course import PROFILE as SKILL_PROFILE

    value = job.assets.get("jump_objective")
    if value not in (None, PROFILE, SKILL_PROFILE):
        raise ValueError("Unknown explicit Jump objective")
    attempt_entry(job)
    return value is not None


def reward_config(job=None):
    from . import skill_course

    if job is not None and skill_course.enabled(job):
        return skill_course.reward_config()
    return replace(
        RewardConfig(),
        require_crouch=False,
        goal_gate_landing=True,
        no_takeoff_deadline_s=2.0,
        w_crouch=0.0,
        w_push=0.0,
        w_extension=0.0,
        w_air_shape=0.0,
        w_cushion=0.0,
        w_settle=0.0,
        w_velocity_potential=1.0,
        potential_events=True,
        w_takeoff=4.0,
        w_air_rise=6.0,
        w_apex=4.0,
        w_landing=8.0,
        w_handover=42.0,
        failure_cost=24.0,
        timeout_cost=32.0,
        w_time=1.0,
        # Moderate drift is allowed. Real landing/contact/posture remain gates.
        stable_vxy_m_s=0.5,
        w_drift=0.05,
    )


def controller_record(job=None):
    from . import skill_course

    result = dict(
        version=skill_course.PROFILE if job is not None and skill_course.enabled(job) else PROFILE,
        config_id=CONFIG_ID,
        request_after_ms=REQUEST_AFTER_MS,
        request="pending_until_safe_acceptance_or_episode_end",
        crouch="no_mandatory_pose_or_phase",
        push_timeout_ms=1200,
        no_takeoff_deadline_s=reward_config(job).no_takeoff_deadline_s,
        external_assist=False,
    )

    if job is not None and attempt_entry(job):
        result.update(
            entry_profile=ATTEMPT_PROFILE,
            config_id=ATTEMPT_CONFIG_ID,
            request_after_ms=50,
            request="pending_across_balance_flight_land_settle_until_first_acceptance",
            entry=dict(
                support="both_C_estimated_contacts_confirmed",
                gravity_y_below=-0.8660254,
                gyro_L1_below_rad_s=3.0,
                wheel_speed_gate_rad_s=None,
                dwell_ms=10,
            ),
            completion="unchanged_legacy_landing_and_settle_gates",
        )
    return result
