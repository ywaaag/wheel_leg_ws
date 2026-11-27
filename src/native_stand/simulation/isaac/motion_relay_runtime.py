"""Write receive-only initial states at the existing V4 reset boundary."""

from __future__ import annotations

import torch

from native_stand.tasks.motion import relay_receive as rule
from native_stand.tasks.motion.maneuver_program import (
    RELAY_HEIGHT_RAMP_MS,
    RELAY_SPEED_RAMP_MS,
    receive_tensor_program,
    relay_phase_flags,
    relay_times,
)


class RelayRuntime:
    def __init__(self, env, bank):
        self.env = env
        self.n = env.num_envs
        self.response = rule.Response(self.n, env.device)
        self.cohort = torch.zeros(self.n, dtype=torch.long, device=env.device)
        self.level_table = torch.tensor(env.stage_spec["relay_receive_levels"], device=env.device)
        self.total_weight = self.response.height.new_ones(self.n)
        self.load_min = self.response.height.new_full((self.n, 2), float("inf"))
        self.load_max = torch.zeros_like(self.load_min)
        joint_names = env.robot.joint_names
        order = [bank["joint_names"].index(n) for n in joint_names]
        if len(order) != len(bank["joint_names"]):
            raise ValueError("Motion receive bank articulation layout differs")
        value = self.response.height.new_tensor
        self.height = value([[p["height_m"] for p in level] for level in bank["levels"]])
        self.quat = value([[p["quaternion"] for p in level] for level in bank["levels"]])
        self.position = value([[p["q"] for p in level] for level in bank["levels"]])[:, :, order]
        self.velocity = value([[p["dq"] for p in level] for level in bank["levels"]])[:, :, order]
        self.angular = value([[p["angular_w"] for p in level] for level in bank["levels"]])
        self.vertical = value([[p["vertical_mps"] for p in level] for level in bank["levels"]])
        self.wheel_gain = value([[p["wheel_gain"] for p in level] for level in bank["levels"]])
        self.wheels = (env.ids[2], env.ids[5])
        self.legs = (env.ids[0], env.ids[1], env.ids[3], env.ids[4])

    def reset_pose(self, ids):
        from isaaclab.utils.math import quat_mul
        from runtime_support import noise

        e = self.env
        self.cohort[ids] = e.maneuver_relay_cohort[e.command_index[ids]]
        self.response.reset(ids)
        self.load_min[ids] = float("inf")
        self.load_max[ids] = 0
        take = ids[self.cohort[ids] == 4]
        if not len(take):
            return take
        # Reset-only deterministic perturbations, independent of the plant DR.
        counter = e.motion_timing.base.episodes[take] + 1
        draws = noise(counter, take, 3, 1431)
        row = (((draws[:, 0] + 1) * 0.5) * self.height.shape[1]).long()
        row = row.clamp_max(self.height.shape[1] - 1)
        level = self.level_table[e.command_index[take]]
        init_height = self.height[level, row]
        forward = 0.72 + draws[:, 1] * (0.12 + 0.055 * level)
        lateral = draws[:, 2] * (0.025 + 0.015 * level)
        nominal = self.quat[level, row]
        roll = e.DR_static_ground_angle[take]
        slope = torch.stack((torch.sin(roll / 2), roll * 0, roll * 0, torch.cos(roll / 2)), -1)
        root = torch.cat((e.scene.env_origins[take].clone(), quat_mul(slope, nominal)), -1)
        root[:, 2] += init_height
        q, dq = self.position[level, row], self.velocity[level, row]
        # The authored wheel velocity is maintained by the adopted transport target
        # during the native first PD delay, then by actual Motion actions.
        rolling = forward[:, None] * self.wheel_gain[level, row]
        dq[:, self.wheels] = rolling
        z, ang = self.vertical[level, row], self.angular[level, row]
        co, si = roll.cos(), roll.sin()
        velocity = torch.cat(
            (
                torch.stack((lateral, co * forward - si * z, si * forward + co * z), -1),
                torch.stack((ang[:, 0], co * ang[:, 1], si * ang[:, 1]), -1),
            ),
            -1,
        )
        robot = e.robot
        robot.write_root_pose_to_sim_index(root_pose=root, env_ids=take)
        robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=take)
        robot.write_joint_position_to_sim_index(position=q, env_ids=take)
        robot.write_joint_velocity_to_sim_index(velocity=dq, env_ids=take)
        initial_legs = q[:, self.legs]
        e.initial_leg_targets[take] = initial_legs
        e.leg_target[take] = initial_legs
        e.wheel_target[take] = rolling
        e.executed_leg[take] = initial_legs
        e.executed_wheel[take] = rolling
        e.student_previous_physical[take] = torch.cat(
            (initial_legs[:, :2], rolling[:, :1], initial_legs[:, 2:], rolling[:, 1:]), -1
        )
        e.student_h0[take] = init_height
        self.response.height[take] = init_height
        self.response.speed[take] = forward.clamp_max(e.target_xy[take, 0])
        self.response.last_position[take] = root[:, 1]
        e._motion_reset_epoch += 1
        return take

    def after_execution_reset(self, ids, take):
        e = self.env
        if len(take):
            buffers = e.motion_timing.base
            # This *is* the initialized actuator target, including its queue.
            # The sensor history still uses the true reset q,dq and age=0.
            targets = buffers.adopted[take].clone()
            targets[:, [2, 5]] = e.executed_wheel[take]
            buffers.adopted[take] = targets
            buffers.requested[take] = targets
            buffers.targets[:, take] = targets[None]
            buffers.prev_target[take] = targets
            buffers.older_target[take] = targets
        # Read native, reset-time DR mass cache once; force values remain the
        # PhysX pre-reset contact samples, never reset-written.
        self.total_weight[ids] = e.robot.data.body_mass.torch[ids].sum(-1) * 9.81

    def command(self, age, target, goals):
        r = self.response
        return receive_tensor_program(
            age, target, goals, self.cohort, r.height, r.speed, r.rise, r.launch
        )

    def phase_flags(self, age, goals):
        r = self.response
        quiet, ramp = relay_phase_flags(age, goals, self.cohort)
        _, _, plan_high, _ = relay_times(self.cohort, age)
        low = self.cohort == 4
        focus = self.cohort > 0
        high = torch.where(low, r.rise + RELAY_HEIGHT_RAMP_MS / 1000, plan_high)
        waiting = (low & (r.rise < 0)) | ((age >= high) & (r.launch < 0))
        return (
            torch.where(focus, waiting, quiet),
            torch.where(
                focus, (r.launch >= 0) & (age - r.launch < RELAY_SPEED_RAMP_MS / 1000), ramp
            ),
        )

    def observe(self, done):
        e = self.env
        s, posture = e.recovery_snapshot, e.standing_snapshot
        data = e.robot.data
        load = e.sensor.data.net_forces_w.torch[:, e.wheel_sensor_ids, 2].clamp_min(0.0)
        planar = data.root_lin_vel_w.torch[:, [1, 0]]  # authored Motion lane is world +Y
        alive = e.student_actor_valid & s[:, 29].bool()
        age = e.rise_hold.episode.steps.float() * rule.DT
        early = (self.cohort == 4) & alive & (age <= rule.CATCH_DEADLINE_S)
        self.load_min.copy_(
            torch.where(early[:, None], torch.minimum(self.load_min, load), self.load_min)
        )
        self.load_max.copy_(
            torch.where(early[:, None], torch.maximum(self.load_max, load), self.load_max)
        )
        stable, fraction = rule.quality(load, self.total_weight, posture, s[:, 13], planar)
        self.response.observe(
            age,
            self.cohort,
            alive=alive,
            ended=done[0] | done[1],
            state=s,
            healthy=stable,
            planar_velocity=planar,
            forward_position=data.root_pos_w.torch[:, 1],
            command=e.target_xy[:, 0],
        )
        rule.reward(
            e.student_reward_result,
            age,
            self.cohort,
            s,
            posture,
            load,
            fraction,
            e.motion_action_command,
            e.target_xy[:, 0],
            self.response,
        )

    def readback(self):
        from ground_height import from_env

        e = self.env
        data = e.robot.data
        rows = self.cohort == 4
        heights = from_env(e)[rows]
        q, dq = data.joint_pos.torch[rows], data.joint_vel.torch[rows]
        before_step = e.motion_timing.tick == 0
        target = e.motion_timing.base.adopted[rows]
        checked = {
            "initial_Motion_owns_seeded_rows": bool(e.actor_valid_pre()[rows].all()),
            "warm_target_is_adopted": (
                bool(torch.equal(target[:, [2, 5]], dq[:, self.wheels])) if before_step else None
            ),
            "initial_height_reached_declared_band": (
                bool(torch.allclose(heights, self.response.height[rows], atol=2e-5, rtol=0))
                if before_step
                else None
            ),
            "finite": bool(torch.isfinite(q).all() & torch.isfinite(dq).all()),
        }
        if before_step and (not bool(rows.any()) or not all(checked.values())):
            raise RuntimeError("Motion relay physical reset/readback differs: " + str(checked))
        sampled = rows & torch.isfinite(self.load_min).all(-1)
        sampled_count = int(sampled.sum())
        return {
            "version": rule.VERSION,
            "checks": checked,
            "rows": int(rows.sum()),
            "reset_pitch_roll_sampled": True,
            "wide_receive_state_is_simulated_not_stair_replay": True,
            "real_wheel_load_source": "PhysX net contact force world Z, native after physics",
            "reset_height_m": [float(heights.min()), float(heights.max())]
            if len(heights)
            else None,
            "reset_forward_mps": [
                float(data.root_lin_vel_w.torch[rows, 1].amin()),
                float(data.root_lin_vel_w.torch[rows, 1].amax()),
            ]
            if len(heights)
            else None,
            "only_Motion_weights": True,
            "native_contact_seen_current_receive_episodes": sampled_count,
            "maximum_observed_load_swing_n_per_main_wheel": (
                (self.load_max[sampled] - self.load_min[sampled]).amax(0).cpu().tolist()
                if sampled_count
                else None
            ),
        }
