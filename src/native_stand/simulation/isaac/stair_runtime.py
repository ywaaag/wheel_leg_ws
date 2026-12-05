"""Stair semantics inside the production environment, using its only physics loop."""

from __future__ import annotations

import fnmatch
import math

import torch

from native_stand.tasks.motion.stair_course import CRUISE_TIMING
from native_stand.tasks.motion.stair_learning import (
    CONTACT_TUCK_VERSION,
    CRUISE_VERSION,
    CRUISE_VERSIONS,
    PHASED_VERSIONS,
    SPEED_RECOVERY_VERSION,
    SUPPORT_VERSION,
    ContactTuckStairLearning,
    CruiseStairLearning,
    QualifiedStairLearning,
    SpeedRecoveryStairLearning,
    StairLearning,
    SupportedStairLearning,
    configuration,
    wide_narrow,
)

from .observability import section

STAIR_FIELDS = (
    "impact_qualified_fraction",
    "unloading_progress",
    "lift_progress",
    "edge_progress",
    "mean_peak_guide_force_N",
    "full_stair_pass_fraction",
)
QUALIFIED_FIELDS = (
    "contact_fraction",
    "precontact_history_missing_fraction",
    "precontact_speed_rejected_fraction",
    "precontact_height_rejected_fraction",
    "precontact_timing_rejected_fraction",
    "wheel_clear_fraction",
    "whole_body_clear_fraction",
    "upper_support_fraction",
    "approach_progress",
    "body_edge_progress",
    "stable_hold_progress",
    "safety_or_external_end_fraction",
)
SUPPORT_FIELDS = (
    "riser_pair_fraction",
    "guide_or_chassis_support_fraction",
    "support_acquisition_pass_fraction",
    "main_wheel_transfer_pass_fraction",
    "mean_peak_guide_top_N",
    "mean_peak_chassis_top_N",
    "support_dwell_progress",
    "stair_contact_buffer_invalid_fraction",
)
SPEED_FIELDS = (
    "approach_reached_speed_fraction",
    "approach_reached_but_rejected_fraction",
    "approach_first_reached_mean_s",
    "precontact_complete_speed_history_fraction",
    "precontact_speed_mean_mps",
    "tread_cruise_resumed_fraction",
)
TUCK_FIELDS = (
    "tuck_obstruction_detected_fraction",
    "tuck_and_lift_fraction",
    "mean_peak_bilateral_shorten_m",
    "mean_peak_bilateral_rear_m",
    "tuck_shorten_progress",
    "tuck_rear_swing_progress",
    "tuck_near_face_lift_progress",
    "tuck_tread_load_progress",
    "stair_pose_sampled_fraction",
    "stair_mean_episode_pitch_rms_deg",
    "stair_mean_episode_roll_rms_deg",
    "stair_mean_episode_pitch_peak_deg",
    "stair_mean_episode_roll_peak_deg",
)


def command_program(age, target, goals, stair, wait, *, timing=None, foundation=None):
    from native_stand.tasks.motion.maneuver_program import extended_tensor_program

    command, rate = extended_tensor_program(age, target, goals)
    if timing is not None:
        raise_time, accelerate_time = timing["height_ramp_s"], timing["speed_ramp_s"]
        h = 0.34 + (goals - 0.34) * (age / raise_time).clamp(0, 1)
        ramp = ((age - raise_time) / accelerate_time).clamp(0, 1)
        vx = target[:, 0] * ramp
        if timing["version"] != CRUISE_TIMING:
            brake = (1 - (age - timing["brake_start_s"] - wait) / timing["brake_ramp_s"]).clamp(
                0, 1
            )
            vx = vx * torch.where(stair, brake, 1.0)
        values = torch.stack((vx, target[:, 1] * ramp, h), -1)
        fast = stair if foundation is None else stair | foundation
        return torch.where(fast[:, None], values, command), torch.where(
            fast, torch.where(age < raise_time, (goals - 0.34) / raise_time, 0.0), rate
        )
    h = 0.34 + 0.06 * ((age - 1) / 3).clamp(0, 1)
    ramp = ((age - 6 - wait) / 2).clamp(0, 1)
    brake = (1 - (age - 10.5 - wait)).clamp(0, 1)
    values = torch.stack((2 * ramp * brake, torch.zeros_like(h), h), -1)
    return torch.where(stair[:, None], values, command), torch.where(
        stair, torch.where((age > 1) & (age < 4), 0.02, 0), rate
    )


class StairGeometry:
    """Shared collider readback for the historical and independent stair policies."""

    def bounds(self):
        e = self.env
        tick = e.motion_timing.base.tick
        epoch = getattr(e, "_motion_reset_epoch", 0)
        if self.bounds_cache is not None and self.bounds_cache[:2] == (tick, epoch):
            return self.bounds_cache[2:]
        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        from native_stand.simulation.terrain_geometry import primitive_bounds

        helper = getattr(e, "DR_geometry_support", None)
        if helper is None:
            from native_stand.students.motion_runtime_reduction import GeometryGaps

            # Stair sampling precedes the first ordinary _get_dones geometry
            # query. Build the same shared cache from actual authored colliders.
            helper = e.DR_geometry_support = GeometryGaps(
                e.geometry, e.body_ids, e.device, e.robot.data.body_pos_w.torch.dtype
            )
        bounds = getattr(self, "bounds_kernel", primitive_bounds)
        low, high = bounds(
            helper,
            e.robot.data.body_pos_w.torch,
            e.robot.data.body_quat_w.torch,
            quat_apply_inverse,
            quat_apply,
        )
        self.bounds_cache = (tick, epoch, low, high)
        return low, high


class StairRuntime(StairGeometry):
    def __init__(self, env, config, *, speed_config=None):
        self.env = env
        self.phased = config["version"] in PHASED_VERSIONS
        learning = {
            SUPPORT_VERSION: SupportedStairLearning,
            CRUISE_VERSION: CruiseStairLearning,
            SPEED_RECOVERY_VERSION: SpeedRecoveryStairLearning,
            CONTACT_TUCK_VERSION: ContactTuckStairLearning,
        }.get(config["version"], QualifiedStairLearning if self.phased else StairLearning)
        self.model = learning(env.num_envs, env.device, config)
        self.tuck = config.get("contact_tuck")
        self.speed_tracking = config.get("speed_tracking")
        self.speed_config = speed_config
        if self.speed_tracking is not None and self.speed_config is None:
            raise ValueError("Continuous stair tracking requires the shared Motion speed reward")
        support = env.stage_spec.get("stair_support_phase")
        self.support_phase = support["name"] if support else None
        self.contact_pairs = None
        if bool(support) != (config.get("contact_geometry") is not None):
            raise ValueError(
                "Stair support stages and actual contact pairs must be enabled together"
            )
        self.last_tick = -1
        n = env.num_envs
        self.wait = torch.zeros(n, device=env.device)
        self.timing = env.stage_spec.get("stair_approach_timing")
        self.cruise = self.timing is not None and self.timing["version"] == CRUISE_TIMING
        if self.cruise != (config["version"] in CRUISE_VERSIONS):
            raise ValueError("Stair command timing and moving recovery reward must agree")
        self.foundation = (
            torch.tensor(
                [
                    axis in ("stair_approach_cruise", "stair_approach_stand")
                    for axis in env.stage_spec["maneuver_tasks"]
                ],
                device=env.device,
                dtype=torch.bool,
            )
            if self.timing is not None
            else None
        )
        self.gravity_w = torch.zeros(n, 3, device=env.device)
        self.gravity_w[:, 2] = -1
        self.flat_n = torch.zeros(n, device=env.device)
        self.flat_pose = torch.zeros(n, 2, device=env.device)
        self.flat_peak = self.flat_pose.clone()
        self.flat_mirror = self.flat_pose.clone()
        self.flat_speed = torch.zeros(n, device=env.device)
        self.flat_drift = torch.zeros(n, device=env.device)
        self.extra_count = torch.zeros(len(env.stage_spec["commands"]), device=env.device)
        self.extra_fields = STAIR_FIELDS + (QUALIFIED_FIELDS if self.phased else ())
        if self.support_phase is not None:
            self.extra_fields += SUPPORT_FIELDS
        if self.speed_tracking is not None:
            self.extra_fields += SPEED_FIELDS
        if self.tuck is not None:
            self.extra_fields += TUCK_FIELDS
            self.tuck_anchors = None
        self.extra_sums = torch.zeros(
            len(env.stage_spec["commands"]), len(self.extra_fields), device=env.device
        )
        self.bounds_cache = None
        self.forbidden = None
        self.guide = None
        self.chassis = None
        self.reward_keep = None

    def commands(self, age, target):
        env = self.env
        return command_program(
            age,
            target,
            env.maneuver_goal_height,
            env.motion_stair_rows,
            self.wait,
            timing=self.timing,
            foundation=None if self.foundation is None else self.foundation[env.command_index],
        )

    def phase_flags(self, age, quiet, ramp):
        stair = self.env.motion_stair_rows
        if self.timing is None:
            return torch.where(stair, (age >= 4) & (age < 6 + self.wait), quiet), torch.where(
                stair,
                ((age >= 6 + self.wait) & (age < 8 + self.wait))
                | ((age >= 10.5 + self.wait) & (age < 11.5 + self.wait)),
                ramp,
            )
        fast = stair | self.foundation[self.env.command_index]
        raise_time = self.timing["height_ramp_s"]
        accelerating = (
            (age >= raise_time)
            & (age < raise_time + self.timing["speed_ramp_s"])
            & (self.env.target_xy[:, 0] > 0)
        )
        if not self.cruise:
            brake_time = self.timing["brake_start_s"] + self.wait
            accelerating |= (
                stair & (age >= brake_time) & (age < brake_time + self.timing["brake_ramp_s"])
            )
        return quiet & ~fast, torch.where(fast, accelerating, ramp)

    def reset(self, ids):
        self.model.reset(ids)
        for name in ("flat_n", "flat_pose", "flat_peak", "flat_mirror", "flat_speed", "flat_drift"):
            getattr(self, name)[ids] = 0
        if self.cruise:
            return
        from runtime_support import noise

        jitter = 0.70 if self.timing is None else self.timing["brake_jitter_s"]
        self.wait[ids] = (jitter / 2) * (
            noise(self.env.motion_timing.dr.episodes[ids], ids, 1, 24802)[:, 0] + 1
        )

    def sample(self):
        e = self.env
        tick = e.motion_timing.base.tick
        if tick == self.last_tick:
            return
        self.last_tick = tick
        from isaaclab.utils.math import quat_apply_inverse

        data = e.robot.data
        low, high = self.bounds()
        helper = e.DR_geometry_support
        if self.forbidden is None:
            names = e.sensor.body_names
            allowed = e.recovery_config["contacts"]["allowed_candidate"]
            self.forbidden = torch.tensor(
                [i for i, n in enumerate(names) if not any(fnmatch.fnmatch(n, p) for p in allowed)],
                device=e.device,
                dtype=torch.long,
            )
            self.guide = torch.tensor(
                [i for i, n in enumerate(names) if n.startswith("guide_wheel_")],
                device=e.device,
                dtype=torch.long,
            )
            self.chassis = torch.tensor([names.index("robot")], device=e.device, dtype=torch.long)
            sensor_body_ids = [e.robot.body_names.index(name) for name in names]
            self.sensor_body_ids = torch.tensor(sensor_body_ids, device=e.device, dtype=torch.long)
            readback = getattr(e, "motion_stair_readback", None)
            if readback is not None:
                readback["contact_sensor_body_mapping"] = dict(
                    zip(names, sensor_body_ids, strict=True)
                )
            self.wheel_shapes = torch.tensor(
                [int((helper.ids == b).nonzero(as_tuple=True)[0][0]) for b in e.wheel_body_ids],
                device=e.device,
            )
        forces = e.sensor.data.net_forces_w.torch
        magnitudes = forces.norm(dim=-1)

        def force(ids):
            return magnitudes[:, ids].amax(-1) if len(ids) else magnitudes.new_zeros(e.num_envs)

        gravity = quat_apply_inverse(data.root_quat_w.torch, self.gravity_w)
        velocity_body = quat_apply_inverse(data.root_quat_w.torch, data.root_lin_vel_w.torch)
        angles = torch.stack(
            (
                torch.atan2(gravity[:, 2], -gravity[:, 1]),
                torch.atan2(gravity[:, 0], -gravity[:, 1]),
            ),
            -1,
        )
        wheel_z = forces[:, e.wheel_sensor_ids, 2].clamp_min(0)
        edge = e.motion_stair_edges
        origin = e.scene.env_origins
        bottom = low[:, self.wheel_shapes, 2] - origin[:, None, 2]
        rear = low[:, self.wheel_shapes, 1] - edge[:, None]
        near = (
            (high[..., 1] >= edge[:, None] - 0.01)
            & (low[..., 1] <= edge[:, None] + 0.08)
            & (low[..., 2] < origin[:, None, 2] + e.motion_stair_rise[:, None])
        ).any(-1)
        contact_centers = data.body_pos_w.torch[:, self.sensor_body_ids, 1]
        bodies_near = (contact_centers - edge[:, None]).abs() < 0.4
        riser = near & (
            ((-forces[..., 1]).clamp_min(0) * bodies_near).sum(-1)
            > self.model.config["contact_force_N"]
        )
        upper = torch.where(
            (rear >= -0.01) & (bottom >= e.motion_stair_rise[:, None] - 0.015), wheel_z, 0
        )
        caps = e.motion_timing.dr.caps[:, [2, 5]]
        active = e.student_actor_valid & data.root_pos_w.torch.isfinite().all(-1)
        x = dict(
            height=data.root_pos_w.torch[:, 2] - origin[:, 2],
            speed=data.root_lin_vel_w.torch[:, 1],
            yaw=data.root_ang_vel_w.torch[:, 2],
            rise=e.motion_stair_rise,
            angles=angles,
            wheel_bottom=bottom,
            wheel_rear=rear,
            whole_rear=low[..., 1].amin(-1) - edge,
            wheel_force=wheel_z,
            upper_force=upper,
            riser_contact=riser,
            guide_force=force(self.guide),
            chassis_force=force(self.chassis),
            forbidden_force=force(self.forbidden),
            wheel_effort=(e.motion_timing.base.motor_actual[:, [2, 5]].abs() / caps).mean(-1),
        )
        if self.support_phase is not None:
            if self.contact_pairs is None:
                from .stair_contacts import StairContactPairs

                self.contact_pairs = StairContactPairs(e, self.model.config["contact_geometry"])
            top, wall, pair = self.contact_pairs.read()
            minimum = self.model.config["contact_force_N"]
            x.update(
                step_contact=pair.sum(-1) > minimum,
                riser_contact=wall.sum(-1) > minimum,
                guide_top_N=top[:, self.guide].sum(-1),
                chassis_top_N=top[:, self.chassis].sum(-1),
                upper_force=top[:, e.wheel_sensor_ids],
                invalid_contact_buffer=(pair < 0).any(-1),
            )
        if self.phased:
            command = e.motion_action_command[:, 0]
            deadline = (
                self.model.config["task_horizon_s"]
                if self.cruise
                else self.timing["brake_start_s"] + self.wait
            )
            x.update(
                drive_commanded=command > 0.05,
                command_speed=command,
                approach_deadline=self.model.age + self.model.config["physics_dt_s"] >= deadline,
                riser_distance=edge - data.root_pos_w.torch[:, 1],
                lateral_speed=data.root_lin_vel_w.torch[:, 0],
                planar_speed=data.root_lin_vel_w.torch[:, :2].norm(dim=-1),
            )
        if self.tuck is not None:
            root = data.root_pos_w.torch
            if self.tuck_anchors is None:
                self.tuck_anchors = root.new_tensor(
                    e.recovery_config["standing_task"]["hip_anchors_root_m"]
                )
            centers = data.body_link_pos_w.torch[:, e.wheel_body_ids] - root[:, None, :]
            vectors = torch.cat((centers, data.root_ang_vel_w.torch[:, None, :]), dim=1)
            local = quat_apply_inverse(
                data.root_quat_w.torch[:, None, :].expand(-1, 3, -1), vectors
            )
            leg = local[:, :2] - self.tuck_anchors
            # Native robot axes: X pitch rotation, +Y up, +Z rearward.
            x.update(
                tuck_hip_to_wheel=torch.stack((leg.norm(dim=-1), leg[..., 2]), dim=-1),
                tuck_pitch_rate_rad_s=local[:, 2, 0],
                tuck_wheel_front_m=high[:, self.wheel_shapes, 1] - edge[:, None],
            )
        self.model.observe(x, active & e.motion_stair_rows)
        # Strict flat quality is measured on the same real1ms clock, with each
        # mirrored joint scored separately. It does not replace banking scoring.
        age = e.rise_hold.episode.steps.float() * 0.01
        from native_stand.tasks.motion.maneuver_program import extended_scored_start

        mask = (
            active
            & ~e.motion_stair_rows
            & (age >= extended_scored_start(e.target_xy, e.maneuver_goal_height))
        )
        q = data.joint_pos.torch[:, e.ids]
        mirror = torch.stack((q[:, 0] + q[:, 3], q[:, 1] - q[:, 4]), -1)
        self.flat_n += mask
        self.flat_pose += angles.square() * mask[:, None]
        self.flat_peak = torch.maximum(self.flat_peak, angles.abs() * mask[:, None])
        self.flat_mirror += mirror.square() * mask[:, None]
        self.flat_speed += (-velocity_body[:, 2] - e.motion_action_command[:, 0]).abs() * mask
        self.flat_drift = torch.maximum(
            self.flat_drift,
            data.root_lin_vel_w.torch[:, :2].norm(dim=-1) * (active & ~e.motion_stair_rows),
        )

    def finish(self, terminated, truncated):
        if self.phased:
            success = self.model.finalize(
                terminated | self.env.recovery_snapshot[:, 4].bool(), phase=self.support_phase
            )
            terminated = terminated | self.model.failed | success
            truncated = truncated & ~self.env.motion_stair_rows
        else:
            timed = self.model.age >= self.model.config["episode_seconds"]
            terminated = terminated | self.model.failed
            truncated = torch.where(self.env.motion_stair_rows, timed & ~terminated, truncated)
        return terminated, truncated

    def outcomes(self, ids, full, quality, passed, *, terminated, modes):
        e = self.env
        model = self.model
        stair = e.motion_stair_rows[ids]
        if self.phased:
            done_good = model.counted_success[ids]
            if self.support_phase is not None:
                done_good = done_good | model.counted_milestone[ids]
            done_full = done_good | (
                model.task_completed[ids] & ~e.recovery_snapshot[ids, 4].bool()
            )
        else:
            done_full = (
                (model.age[ids] >= model.config["episode_seconds"] - 0.02)
                & ~model.failed[ids]
                & ~e.recovery_snapshot[ids, 4].bool()
                & ~terminated
            )
            done_good = done_full & model.success[ids]
        full = torch.where(stair, done_full, full)
        quality = torch.where(stair, done_good, quality)
        passed = torch.where(stair, done_good, passed)
        mode = modes
        n = self.flat_n[ids].clamp_min(1)
        level = ((self.flat_pose[ids] / n[:, None]).sqrt() <= math.radians(3)).all(-1) & (
            self.flat_peak[ids] <= math.radians(5)
        ).all(-1)
        sym = ((self.flat_mirror[ids] / n[:, None]).sqrt() <= 0.06).all(-1)
        flat = e.motion_flat_terrain[ids]
        pose_ok = torch.where(flat & ~mode["travel_turn"][ids], level, True)
        symmetry_ok = torch.where(mode["symmetry_required"][ids], sym, True)
        speed_ok = ~mode["symmetry_required"][ids] | (
            self.flat_speed[ids] / n
            <= torch.maximum(0.15 * e.motion_action_command[ids, 0].abs(), n.new_full(n.shape, 0.2))
        )
        spin_ok = ~mode["spin"][ids] | (self.flat_drift[ids] <= 1)
        quality &= pose_ok & symmetry_ok
        passed &= quality & torch.where(~stair, speed_ok & spin_ok, True)
        index = e.command_index[ids]
        weight = stair.to(model.age.dtype)
        self.extra_count.index_add_(0, index, weight)
        full_stage = self.support_phase in (None, "full_single_step")
        values = (
            model.qualified[ids],
            model.best[ids, 0],
            model.best[ids, 1],
            model.best[ids, 2],
            model.peak_guide[ids],
            done_good & full_stage,
        )
        if self.phased:
            history, speed, height, timing = model.approach_checks[ids].unbind(-1)
            contact = model.contacted[ids]
            values += (
                contact,
                contact & ~history,
                contact & history & ~speed,
                contact & history & ~height,
                contact & ~timing,
                model.wheels_cleared[ids],
                model.body_cleared[ids],
                model.supported_upper[ids],
                model.approach_best[ids],
                model.body_best[ids],
                model.hold_best[ids],
                ~done_full,
            )
        if self.support_phase is not None:
            values += (
                model.riser_seen[ids],
                model.support_seen[ids],
                model.support_acquired[ids],
                model.transfer_done[ids],
                model.peak_guide_top[ids],
                model.peak_chassis_top[ids],
                model.support_best[ids],
                model.invalid_contact_seen[ids],
            )
        if self.speed_tracking is not None:
            reached_time = model.first_approach_speed_s[ids]
            reached = reached_time >= 0
            observed = contact & history
            values += (
                reached,
                reached & observed & ~speed,
                reached_time.clamp_min(0),
                observed,
                model.impact_speed[ids] * observed,
                model.cruise_resumed[ids],
            )
        if self.tuck is not None:
            t = model.tuck
            rms = torch.rad2deg((t.pose_squares[ids] / t.pose_ticks[ids, None].clamp_min(1)).sqrt())
            peaks = torch.rad2deg(t.pose_peaks[ids])
            values += (
                t.recoil_m[ids] >= self.tuck["obstruction_rear_m"],
                t.acquired[ids],
                t.retracted_m[ids],
                t.rear_both_m[ids],
                *t.best[ids, 1:5].unbind(-1),
                t.pose_ticks[ids] > 0,
                *rms.unbind(-1),
                *peaks.unbind(-1),
            )
        self.extra_sums.index_add_(0, index, torch.stack(values, -1) * weight[:, None])
        return full, quality, passed

    def row_statistics(self, index):
        count = float(self.extra_count[index])
        values = (self.extra_sums[index] / max(1, count)).cpu().tolist()
        result = {
            name: value if count else None
            for name, value in zip(self.extra_fields, values, strict=True)
        }
        if self.speed_tracking is not None:
            for name, coverage in (
                ("approach_first_reached_mean_s", "approach_reached_speed_fraction"),
                ("precontact_speed_mean_mps", "precontact_complete_speed_history_fraction"),
            ):
                result[name] = result[name] / result[coverage] if result[coverage] else None
        if self.tuck is not None:
            coverage = result["stair_pose_sampled_fraction"]
            for name in TUCK_FIELDS[-4:]:
                result[name] = result[name] / coverage if coverage else None
        return result

    def apply_reward(self):
        e = self.env
        r = e.student_reward_result
        phase = (
            (self.model.drive_started | self.model.contacted)
            if self.phased and self.speed_tracking is None
            else self.model.contacted
        )
        mask = e.motion_stair_rows & phase
        # Keep actual motor/target effort and the already-integrated physical HF.
        if self.reward_keep is None:
            self.reward_keep = torch.tensor(
                [
                    (
                        "effort" in name
                        or "target" in name
                        or "torque" in name
                        or "hf" in name.lower()
                        or "antiosc" in name.lower()
                    )
                    for name in r["fields"]
                ],
                device=e.device,
                dtype=torch.bool,
            )
        old = r["dt"].sum(-1)
        retained = ~mask[:, None] | self.reward_keep[None, :]
        for field in ("raw", "density", "dt"):
            r[field].masked_fill_(~retained, 0)
        if self.speed_tracking is not None:
            self._track_forward_after_contact(r, mask)
        # Dense recovery and one-shot progress events have explicit units and dt.
        delta = r["dt"].sum(-1) - old
        r["total"] += delta + torch.where(e.motion_stair_rows, self.model.reward(), 0)
        mode = r["maneuver_modes"]
        symmetry = mode["symmetry_required"] & r["eligible"]
        angles = e.standing_snapshot[:, :2].abs().amax(-1)
        mirror = e.standing_snapshot[:, 4:6]
        # Explicit new-recipe refinement; no hard symmetry projection/PD change.
        pose_cost = 2 * (wide_narrow(angles, configuration()["widths"]["attitude_rad"]) - 1)
        mirror_cost = -0.5 * ((mirror / 0.06).square() / (1 + (mirror / 0.06).square())).mean(-1)
        r["total"] += symmetry * (pose_cost + mirror_cost) * configuration()["policy_dt_s"]
        r["stair_reward_version"] = self.model.config["version"]

    def _track_forward_after_contact(self, result, postcontact):
        from native_stand.tasks.motion.scale_corrections import tracking_terms

        # Use actual progress along the approach axis, not wheel speed or a
        # body-axis projection that changes as the chassis pitches at impact.
        sample = self.model.final
        error = sample["speed"] - sample["command_speed"]
        track, tail = tracking_terms(error, config=self.speed_config)
        gain = torch.where(self.model.transfer_done, 1.0, self.speed_tracking["climb_gain"])
        dt = self.model.config["policy_dt_s"]
        for name, density in (("linear_tracking", track), ("linear_error", tail)):
            column = result["fields"].index(name)
            value = torch.where(result["eligible"], density * gain, 0.0)
            for field, updated in (("raw", value), ("density", value), ("dt", dt * value)):
                buffer = result[field][:, column]
                buffer.copy_(torch.where(postcontact, updated, buffer))


def environment_class(base):
    class StairEnvironment(base):
        def close(self):
            runtime = getattr(self, "stair_runtime", None)
            for name in ("close_second_contact_view", "close_approach_contact_view"):
                release = getattr(runtime, name, None)
                if release is not None:
                    release()
            if runtime is not None and runtime.contact_pairs is not None:
                runtime.contact_pairs.close()
                runtime.contact_pairs = None
            return super().close()

        def _apply_action(self):
            runtime = getattr(self, "stair_runtime", None)
            if runtime is not None:
                runtime.sample()
                apply_control = getattr(runtime, "before_v4_apply", None)
                if apply_control is not None:
                    apply_control()
                after_control = getattr(runtime, "after_v4_apply", None)
                if getattr(runtime, "fused_geometry", False):
                    with section(getattr(self, "measurement", None), "stair.v4_control_dispatch"):
                        result = super()._apply_action()
                else:
                    result = super()._apply_action()
                if after_control is not None:
                    after_control()
                return result
            return super()._apply_action()

        def _reset_idx(self, ids):
            result = super()._reset_idx(ids)
            runtime = getattr(self, "stair_runtime", None)
            if isinstance(runtime, StairRuntime):
                chosen = torch.arange(self.num_envs, device=self.device) if ids is None else ids
                runtime.reset(chosen)
            return result

        def _get_dones(self):
            result = super()._get_dones()
            if getattr(self, "student_fault_diagnostics_enabled", False) and hasattr(
                self, "_stair_geometry_values"
            ):
                from native_stand.students.motion_runtime_reduction import diagnostic_snapshot

                # _get_dones is before automatic reset. Later observations and
                # resets may query geometry again; keep this independent copy.
                self.student_stair_geometry_data = diagnostic_snapshot(
                    self,
                    {
                        **self._stair_geometry_values,
                        "body_positions_w": self.robot.data.body_pos_w.torch,
                        "body_quaternions_xyzw_w": self.robot.data.body_quat_w.torch,
                        "net_contact_forces_w": self.sensor.data.net_forces_w.torch,
                    },
                    slot="_stair_geometry_fault_buffers",
                )
            return result

        def _geometry_gaps(self):
            gaps, chassis = super()._geometry_gaps()
            if getattr(self, "stair_runtime", None) is None:
                return gaps, chassis
            low, high = self.stair_runtime.bounds()
            origin = self.scene.env_origins
            edge = self.motion_stair_edges
            # Include the Capsule and Cylinder edge features and all oriented-box axes.
            # Clearance proxies are distinct from actual solver contact depths.
            from isaaclab.utils.math import quat_apply, quat_apply_inverse

            from native_stand.simulation.terrain_geometry import (
                prepare_stair_shape_indices,
                primitive_box_gaps,
            )

            bottom = torch.stack((origin[:, 0] - 2.5, edge, origin[:, 2]), -1)
            first_depth = getattr(self, "motion_stair_first_depth", 5.0)
            top = torch.stack(
                (origin[:, 0] + 2.5, edge + first_depth, origin[:, 2] + self.motion_stair_rise), -1
            )
            runtime = self.stair_runtime
            if getattr(runtime, "fused_geometry", False):
                helper = self.DR_geometry_support
                prepare_stair_shape_indices(helper)
                box_gaps = runtime.box_gaps_kernel
                geometry = {"bounds": (low, high)}
            else:
                box_gaps, geometry = primitive_box_gaps, {}
            box = box_gaps(
                self.DR_geometry_support,
                self.robot.data.body_pos_w.torch,
                self.robot.data.body_quat_w.torch,
                bottom,
                top,
                quat_apply_inverse,
                quat_apply,
                **geometry,
            )
            if second_depth := getattr(self, "motion_stair_second_depth", 0.0):
                second_low = bottom.clone()
                second_low[:, 1] = top[:, 1]
                second_high = top.clone()
                second_high[:, 1] += second_depth
                second_high[:, 2] += self.motion_stair_rise
                second = box_gaps(
                    self.DR_geometry_support,
                    self.robot.data.body_pos_w.torch,
                    self.robot.data.body_quat_w.torch,
                    second_low,
                    second_high,
                    quat_apply_inverse,
                    quat_apply,
                    **geometry,
                )
                box = torch.minimum(box, second)
            floor = low[..., 2] - origin[:, None, 2]
            actual = torch.minimum(floor, box)
            gaps = torch.where(self.motion_stair_rows[:, None], actual, gaps)
            self._stair_geometry_values = {
                "box_lower_w": bottom,
                "box_upper_w": top,
                "floor_z_w": origin[:, 2],
                "stair_rows": self.motion_stair_rows,
                "gaps_m": gaps,
                "floor_gaps_m": floor,
                "box_gaps_m": box,
            }
            return gaps, gaps[:, self.DR_geometry_support.chassis].amin(-1)

    return StairEnvironment


def attach(env, config, *, speed_config=None):
    env.stair_runtime = StairRuntime(env, config, speed_config=speed_config)
    if env.stair_runtime.phased != (env.stair_runtime.timing is not None):
        raise ValueError("The stair reward, course and approach timing must agree")

    def command(target, age, training):
        values, rate = env.stair_runtime.commands(age, target)
        env.maneuver_height_rate.copy_(rate)
        env.height_adapter.target.copy_(values[:, 2])
        env.height_adapter.rate.copy_(rate)
        return values

    env.height_adapter.command = command
