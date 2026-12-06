"""The 2A consumer of the existing StairSkill, contact and V4 plant paths."""

import torch

from native_stand.tasks.stair import phase2 as p
from native_stand.tasks.stair.course import PHASE2_FIELDS
from native_stand.tasks.stair.phase2_events import Phase2Progress, Sample
from native_stand.tasks.stair.phase2_observations import (
    ContactedLip,
    SnapshotHistory,
    encode_snapshot,
    visible_prefix,
)
from native_stand.tasks.stair.spec import CONTACT_PATCH

from .stair_skill import StairSkill, heading_from_quat, stair_packet_tick


def as_body_flu(vector):
    # Native robot x is right, y is up, z is back.
    return torch.stack((-vector[..., 2], -vector[..., 0], vector[..., 1]), dim=-1)


def without_unseen_step(net_force, ground_force, permitted):
    """Keep ground contacts; never expose a pre-hit obstacle contact on the chassis."""
    return torch.where(permitted[:, None, None], net_force, ground_force)


class StairPhase2Skill(StairSkill):
    # No performance claim for the new 1 ms consumer until engineering smoke.
    compile_progress = False

    def make_progress(self, env):
        return Phase2Progress(
            env.num_envs,
            env.device,
            PHASE2_FIELDS,
            productive_placement=self.reward_version == p.PLACEMENT_REWARD,
        )

    def initialize(self, env, info):
        super().initialize(env, info)
        self.approach_pairs = None
        self.snapshots = SnapshotHistory(self.entry_target)
        self.first_heading = self.progress.reward.clone()
        self.nominal_mass = env.identified_dr.mass0.sum(-1)

    def attach(self, env):
        super().attach(env)
        lower = env.scene.env_origins[:, 2]
        self.local_lip = ContactedLip(
            torch.stack((env.motion_stair_edges, lower + env.motion_stair_rise, lower), dim=-1)
        )
        # Exclude environment axes from actor input and keep physical reset legal.
        data = env.robot.data
        self.phase2_mass = data.body_mass.torch.clone()
        self.phase2_wheel_shapes = None
        self.non_main_phase2 = torch.as_tensor(
            [i for i in range(len(env.sensor.body_names)) if i not in env.wheel_sensor_ids],
            device=env.device,
            dtype=torch.long,
        )

    def receiver_readback(self, env):
        env.motion_stair_readback["phase2a"] = dict(
            output_contract=p.output_contract(),
            reward=p.reward_fields(self.reward_version),
            course=p.curriculum_stages(),
            command_range=list(p.COMMAND_SPEED_RANGE),
            contact_reference=p.CONTACT_REFERENCE,
            net_gap_rest_offset_m=0.0,
            world_com_mass_weighted=True,
        )

    def reset(self, env, ids):
        super().reset(env, ids)
        try:
            from runtime_support import noise
        except ImportError:
            draws = torch.rand((len(ids), 3), device=env.device)
        else:
            draws = (noise(env.identified_dr.episodes[ids], ids, 3, 26039) + 1) * 0.5
        v0, v1 = p.COMMAND_SPEED_RANGE
        _, y1 = p.COMMAND_YAW_RANGE
        self.approach_target[ids, 0] = v0 + (v1 - v0) * draws[:, 0]
        y = 2 * draws[:, 1] - 1
        self.approach_target[ids, 1] = torch.where(y.abs() < 0.35, 0.0, y.clamp(-1, 1) * y1)
        self.progress.select_duration(ids, draws[:, 2])
        self.snapshots.reset(ids)
        self.first_heading[ids] = heading_from_quat(env.robot.data.root_quat_w.torch[ids])
        self.phase2_mass[ids] = env.robot.data.body_mass.torch[ids]

    def physical_targets(self, raw, checks):
        checks.require(torch.isfinite(raw), "Stair 2A physical sample")
        return p.project_targets(raw)

    @staticmethod
    def terminal_flags(decision):
        return decision.ended, decision.success

    def close_approach_contact_view(self):
        if self.approach_pairs is not None:
            self.approach_pairs.close()
            self.approach_pairs = None

    def sample(self):
        env = self.env
        tick = env.motion_timing.base.tick
        if tick == self.last_tick:
            return
        self.last_tick = tick
        if self.contact_pairs is None:
            from .stair_contacts import StairContactPairs

            self.contact_pairs = StairContactPairs(env, CONTACT_PATCH)
            self.approach_pairs = StairContactPairs(env, CONTACT_PATCH, vectors=True, approach=True)
        top, wall, valid_pairs = self.read_step_pairs()
        _, _, ground_pairs = self.approach_pairs.read()
        ground_force = self.approach_pairs.pairs[..., 7:10]
        invalid = (
            (valid_pairs < 0)
            | (ground_pairs < 0)
            | ~torch.isfinite(valid_pairs)
            | ~torch.isfinite(top)
            | ~torch.isfinite(wall)
        ).any(-1)
        invalid |= ~torch.isfinite(ground_force).all(dim=(1, 2))
        self.wheel_top.copy_(top[:, env.wheel_sensor_ids])
        self.wheel_wall.copy_(wall[:, env.wheel_sensor_ids])
        from isaaclab.utils.math import quat_apply_inverse

        self._measure_progress(tick, top, ground_force, invalid, quat_apply_inverse)

    def _measure_progress(self, tick, top, ground_force, invalid, quat_apply_inverse):
        e, state = self.env, self.progress
        data = e.robot.data
        real_speed = data.root_lin_vel_w.torch
        touch = state.observe_contact(
            tick,
            self.wheel_wall,
            real_speed[:, 1],
            approach=self.motion_owned & ~state.impact,
            invalid=invalid,
        )
        request = stair_packet_tick(tick, e.motion_timing.dr.target_delay, self.handoff_draw)
        state.handoff_delay_ticks.copy_(
            torch.where(touch, request - tick, state.handoff_delay_ticks)
        )
        self.impact_origin.masked_fill_(touch, tick)
        permitted, coords = self.local_lip.resolve(tick, state.hit_tick, ~state.contact_fault)
        edge, top_z, lower_z = coords.unbind(-1)
        low, high = self.bounds()
        if self.phase2_wheel_shapes is None:
            helper = e.DR_geometry_support
            self.phase2_wheel_shapes = torch.as_tensor(
                [
                    int((helper.ids == body).nonzero(as_tuple=True)[0][0])
                    for body in e.wheel_body_ids
                ],
                device=e.device,
            )
        shapes = self.phase2_wheel_shapes
        root_pos, orient = data.root_pos_w.torch, data.root_quat_w.torch
        wheel_pos = data.body_link_pos_w.torch[:, e.wheel_body_ids]
        wheel_native = quat_apply_inverse(
            orient[:, None, :].expand(-1, 2, -1), wheel_pos - root_pos[:, None]
        )
        wheel_body = as_body_flu(wheel_native)
        leg = wheel_native - self.anchors
        # Project onto the horizontal projection of the body heading, as the old
        # diagnostic reports do; the Actor's actual wheel vectors stay body-fixed.
        grav = quat_apply_inverse(orient, self.angles_gravity)
        fwd = torch.nn.functional.normalize(self.local_forward + grav[:, 2:3] * grav, dim=-1)
        fore = (wheel_native * fwd[:, None]).sum(-1)
        pitch = torch.atan2(grav[:, 2], -grav[:, 1])
        roll = torch.atan2(grav[:, 0], -grav[:, 1])
        omega_body = quat_apply_inverse(orient, data.root_ang_vel_w.torch)
        base_body = as_body_flu(quat_apply_inverse(orient, real_speed))
        heading = heading_from_quat(orient)
        total_mass = self.phase2_mass.sum(-1)
        fractions = self.phase2_mass[..., None] / total_mass[:, None, None]
        com_pos = (data.body_com_pos_w.torch * fractions).sum(1)
        com_vel = (data.body_com_lin_vel_w.torch * fractions).sum(1)
        fh = self.first_heading
        com_velocity = torch.stack(
            (
                -fh.sin() * com_vel[:, 0] + fh.cos() * com_vel[:, 1],
                -fh.cos() * com_vel[:, 0] - fh.sin() * com_vel[:, 1],
                com_vel[:, 2],
            ),
            dim=-1,
        )
        timing = e.motion_timing
        adopted = timing.base.adopted
        effort = timing.base.motor_actual
        dq = data.joint_vel.torch[:, e.ids]
        # Signs are in model order. Positive power here requires actual extension,
        # not wheel spin or a commanded/transported leg position.
        effort_extend = torch.stack((-effort[:, 0] - effort[:, 1], effort[:, 3] - effort[:, 4]), -1)
        velocity_extend = torch.stack((-dq[:, 0] - dq[:, 1], dq[:, 3] - dq[:, 4]), -1)
        force = without_unseen_step(e.sensor.data.net_forces_w.torch, ground_force, permitted)
        up = force[..., 2].clamp_min(0)
        chassis = force[:, self.chassis_sensor_id]
        other_up = up.index_select(1, self.non_main_phase2).sum(-1)
        wheel_up = up[:, e.wheel_sensor_ids]
        bottom = low[:, shapes, 2] - top_z[:, None]
        rear = low[:, shapes, 1] - edge[:, None]
        front = high[..., 1].amax(-1) - edge
        height = root_pos[:, 2] - top_z
        centers = wheel_pos[..., 1] - edge[:, None]
        lengths = leg.norm(dim=-1)
        targets = p.target_leg_length(adopted)
        sample = Sample(
            geometry_valid=permitted,
            wheel_bottom=bottom,
            wheel_rear=rear,
            wheel_center=centers,
            wheel_load=self.wheel_top,
            weight=self.body_weight_N,
            up_total=up.sum(-1),
            chassis_up=torch.maximum(chassis[:, 2].clamp_min(0), top[:, self.chassis_sensor_id]),
            front=front,
            wheel_fore=fore,
            swing=torch.atan2(-leg[..., 2], -leg[..., 1]),
            target_length=targets,
            extension_power=effort_extend.clamp_min(0) * velocity_extend.clamp_min(0),
            length=lengths,
            root_height=height,
            com_height=com_pos[:, 2],
            com_vz=com_vel[:, 2],
            pitch=pitch,
            roll=roll,
            pitch_rate=omega_body[:, 0],
            omega=omega_body.norm(dim=-1),
            heading=heading,
            vx=real_speed[:, 1],
            vy=-real_speed[:, 0],
            net_gap=bottom.clamp_min(0),  # Frozen native, zero geometric rest offset.
        )
        with torch.no_grad():
            state.observe(sample, touch=touch, stair=self.stair_owned)
            values = {
                "base_velocity_body_forward_left_up": base_body,
                "main_wheel_riser_force_L_R": self.wheel_wall,
                "main_wheel_tread_force_L_R": self.wheel_top,
                "chassis_force_body_forward_left_up": as_body_flu(
                    quat_apply_inverse(orient, chassis)
                ),
                "dr_mass_ratio_minus_one": total_mass / self.nominal_mass - 1,
                "dr_wheel_friction_ratio_minus_one_L_R": timing.dr.mu / 0.5 - 1,
                "dr_com_offset_body_forward_left_up": as_body_flu(timing.dr.com),
                "contacted_lip_valid": permitted.to(base_body.dtype),
                "wheel_bottom_minus_contacted_lip_height_L_R": bottom,
                "wheel_center_minus_contacted_lip_plane_L_R": centers,
                "contacted_rise": top_z - lower_z,
                "com_velocity_initial_heading_forward_left_world_up": com_velocity,
                "com_displacement_world_up": com_pos[:, 2] - state.com_ref,
                "root_height_above_contacted_tread": height,
                "wheel_body_forward_left_up_L_R": wheel_body,
                "front_of_robot_minus_contacted_lip": front,
                "rearmost_main_wheel_minus_contacted_lip": rear.amin(-1),
                "actual_effort_Lh_La_Lw_Rh_Ra_Rw": effort,
                "main_wheel_up_load_L_R_over_weight": wheel_up / self.body_weight_N[:, None],
                "nonmain_up_load_over_weight": other_up / self.body_weight_N,
                "measured_leg_lengths_L_R": lengths,
                "adopted_leg_lengths_L_R": targets,
                "time_since_hit_s": (tick - state.hit_tick) * 0.001,
                "time_since_clear_s": (tick - state.clear_tick) * 0.001,
                "raw_load_dwell_s": state.dwell * 0.001,
                "time_since_first_hold_s": (tick - state.hold_tick) * 0.001,
                "main_up_support_fraction": wheel_up.sum(-1) / up.sum(-1).clamp_min(1e-6),
                "forward_highwater_since_clear": state.front_peak,
                "rear_sweep_highwater_until_clear": state.rear_peak,
                "com_drop_and_rise_peaks": torch.stack((state.com_drop, state.com_rise), dim=-1),
                "first_hold_latched": (state.hold_tick >= 0).to(base_body.dtype),
                "raw_load_time_in_hold_s": state.held_load_ticks * 0.001,
            }
            self.snapshots.write(
                tick,
                encode_snapshot(
                    values,
                    observed_tick=tick,
                    hit_tick=state.hit_tick,
                    clear_tick=state.clear_tick,
                    hold_tick=state.hold_tick,
                    geometry_valid=permitted,
                ),
                dq,
            )

    def queue_phase2_observation_checks(self, critic, owned):
        from native_stand.students.step_checks import StepChecks

        checks = StepChecks()
        checks.require(torch.isfinite(critic), "Stair 2A causal snapshot")
        checks.require(
            ~owned | (self.progress.hit_tick >= 0), "Stair 2A adopted rows need an impact"
        )
        if self.defer_observation_checks:
            self.queue_observation_checks(checks)
        else:
            checks.verify(ValueError)

    def value_input(self, env, motion_obs):
        # Packets have already sampled joint and IMU history for this observation.
        # Use the older physical source age if their respective queues differ.
        fifo = env.identified_packets
        tick = env.motion_timing.base.tick
        age = torch.maximum(fifo.age, fifo.leg_age).long()
        feedback = env.identified_dr.dq
        if hasattr(feedback, "extra_age"):
            calibrated = (feedback.mode == 1) | (feedback.mode == 3)
            extra = torch.minimum(
                feedback.extra_age[:, 0].long(), (tick - feedback.birth).clamp_min(0) // 10 * 10
            )
            age = age + extra * calibrated
        source_tick = tick - age
        # Keep true joint dq from the same committed physical tick as the
        # privilege; the unrelated Motion feedback estimator remains unchanged.
        measured_dq = self.snapshots.measured_dq(source_tick, motion_obs[:, 10:16] * 20.0)
        prefix = visible_prefix(
            motion_obs,
            env.motion_timing.base.adopted,
            env.reference,
            env.motion_observation_command[:, :3],
            true_dq=measured_dq,
        )
        return torch.cat((prefix, self.snapshots.read(source_tick)), dim=-1)
