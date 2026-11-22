"""Unassisted result-based Jump recipe; no trainer, control replacement or IO."""

from dataclasses import replace

from .dense_reward import RewardConfig

PROFILE = "jump_unassisted_outcome_v1"
REWARD = "jump_unassisted_outcome_reward_v3"
CONFIG_ID = 0x4A050402
REQUEST_AFTER_MS = 300
ATTEMPT_PROFILE = "supported_attempt_entry_v1"
ATTEMPT_CONFIG_ID = 0x4A050403
STATIONARY_PROFILE = "stationary_supported_attempt_v1"
STATIONARY_CONFIG_ID = 0x4A050404
ISAAC_CONTACT_CONFIG_ID = 0x4A050405
ISAAC_CONTACT_PROFILE = "isaac_measured_contact_after_entry_v1"
V4_PD_ONLY = "v4_pd_only_v1"


def isaac_contact(job):
    value = job.assets.get("jump_contact_feedback")
    if value is not None and (
        value != ISAAC_CONTACT_PROFILE
        or job.backend != "isaac"
        or job.assets.get("jump_mechanical_stops") is None
        or job.assets.get("jump_entry_profile") != STATIONARY_PROFILE
        or job.assets.get("jump_compute") != "cuda_firmware_warp_inverse_v1"
    ):
        raise ValueError("Measured contact FSM requires the explicit Isaac mechanical stop profile")
    return value is not None


def motor_request_mode(job):
    value = job.assets.get("jump_motor_request")
    if value is None:
        return None
    if value != V4_PD_ONLY:
        raise ValueError("Unknown Jump motor request profile")
    if (
        not isaac_contact(job)
        or job.assets.get("jump_ground") != "native_plane_v1"
        or job.assets.get("jump_balance_collection") is not None
        or job.algorithm != "ppo"
    ):
        raise ValueError("Jump V4 PD-only requires measured-contact Isaac PPO on native Plane")
    if job.assets.get("jump_physics_transition") is not None:
        raise ValueError(
            "Jump V4 PD-only requires a new execution cohort, with no legacy full migration"
        )
    return value


def attempt_entry(job):
    profile = job.assets.get("jump_entry_profile")
    if profile not in (None, ATTEMPT_PROFILE, STATIONARY_PROFILE):
        raise ValueError("Unknown explicit Jump entry profile")
    if profile is not None:
        from . import skill_course

        if not skill_course.enabled(job):
            raise ValueError("Supported attempts require the physical Jump skill course")
    if profile == STATIONARY_PROFILE:
        from .skill_course import stationary

        if not stationary(job):
            raise ValueError("Stationary entry requires matching task motion limits")
    return profile in (ATTEMPT_PROFILE, STATIONARY_PROFILE)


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
        return skill_course.reward_config(job)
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
    if job is not None and job.assets.get("jump_entry_profile") == STATIONARY_PROFILE:
        result.update(
            entry_profile=STATIONARY_PROFILE,
            config_id=STATIONARY_CONFIG_ID,
            motion_limits=dict(
                horizontal_COM_speed_m_s=1.0,
                body_omega_norm_rad_s=1.0,
                vertical_takeoff_speed="independent; not horizontal drift",
                task_violation="first1ms_violation_ends_episode_without_positive_events",
            ),
        )
        result["entry"].update(
            gyro_norm_at_most_rad_s=1.0,
            wheel_speed_gate_rad_s=None,
        )
        result["entry"].pop("gyro_L1_below_rad_s")
    if job is not None and isaac_contact(job):
        result.update(
            config_id=ISAAC_CONTACT_CONFIG_ID,
            after_entry_contact=ISAAC_CONTACT_PROFILE,
            deployment_compatible=False,
        )
        result["motion_limits"]["task_violation"] = "supported_before_takeoff_only"
    if job is not None and (mode := motor_request_mode(job)) is not None:
        result["sim_motor_request"] = mode
    return result
