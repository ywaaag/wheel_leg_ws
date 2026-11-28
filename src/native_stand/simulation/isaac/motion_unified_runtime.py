"""Use the existing V4 reset, sensor and delay boundaries for Motion050 v3/v4."""

from __future__ import annotations

import torch

from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion import unified_v4 as v4
from native_stand.tasks.motion.unified_progress import Progress
from native_stand.tasks.motion.unified_reward import drop_masks, stair_down_masks


class UnifiedRuntime:
    def __init__(self, env, banks):
        self.env = env
        stage = env.stage_spec
        self.is_v4 = stage.get("command_program_version") == v4.PROGRAM
        self.progress = Progress(env.num_envs, device=env.device, is_v4=self.is_v4)
        make = self.progress.brake_tick.new_tensor
        resolver = v4.axis_id if self.is_v4 else u.axis_id
        self.axis_table = make([resolver(a) for a in stage["maneuver_tasks"]])
        self.level_table = make(stage["unified_levels"])
        self.profile_table = make(
            stage.get("identified_profiles", [-1] * len(stage["maneuver_tasks"]))
        )
        slots = make(stage["sampling_slots"])
        self.axis = self.axis_table[slots].clone()
        self.is_dr = (self.profile_table[slots] >= 0).clone()
        if self.is_v4:
            self.dynamic_kind_table = make(stage["dynamic_kinds"])
            self.dynamic_kind = self.dynamic_kind_table[slots].clone()
        else:
            self.dynamic_kind_table = None
            self.dynamic_kind = None
        self.drop_ids = (self.axis == u.DROP).nonzero(as_tuple=True)[0]
        if self.is_v4:
            self.stair_down_ids = (self.axis == v4.STAIR_DOWN).nonzero(as_tuple=True)[0]
            self.native_ids = ((self.axis == u.DROP) | (self.axis == v4.STAIR_DOWN)).nonzero(
                as_tuple=True
            )[0]
            self.native_is_stair = self.axis[self.native_ids] == v4.STAIR_DOWN
        else:
            self.stair_down_ids = self.drop_ids.new_empty((0,))
            self.native_ids = self.drop_ids
            self.native_is_stair = None
        self.weight = torch.ones(env.num_envs, device=env.device)
        self.wave = self.weight.new_zeros(env.num_envs, 4)
        self.receive_limits = self.weight.new_tensor(u.RECEIVE_LEVELS)
        self.drop_limits = self.weight.new_tensor(u.DROP_LEVELS)
        self.banks = [self._bank(bank) for bank in banks]
        self.legs = tuple(env.ids[i] for i in (0, 1, 3, 4))
        self.wheels = tuple(env.ids[i] for i in (2, 5))
        wheel_ids = {int(x) for x in env.wheel_sensor_ids}
        self.nonwheels = make(
            [
                i
                for i, name in enumerate(env.sensor.body_names)
                if i not in wheel_ids and not name.startswith("guide_wheel_")
            ]
        )
        # Optional one-shot zero-PPO cases. The ordinary config never supplies a probe.
        self.probe_cases = None
        self.probe_capture = None
        self.last_native_tick = -1
        self.expected_height = self.weight.new_zeros(env.num_envs)

    def _bank(self, bank):
        names = self.env.robot.joint_names
        order = [bank["joint_names"].index(n) for n in names]
        if len(order) != len(bank["joint_names"]):
            raise ValueError("Unified release bank and instantiated articulation differ")
        columns = ("height_m", "quaternion", "q", "dq", "wheel_gain", "angular_w")
        if "vertical_mps" in bank["levels"][0][0]:
            columns += ("vertical_mps",)
        out = {
            name: self.weight.new_tensor([[p[name] for p in group] for group in bank["levels"]])
            for name in columns
        }
        for name in ("q", "dq"):
            out[name] = out[name][:, :, order].contiguous()
        return out

    def reset_pose(self, ids):
        from runtime_support import noise

        e = self.env
        r = self.progress
        self.axis[ids] = self.axis_table[e.command_index[ids]]
        self.is_dr[ids] = self.profile_table[e.command_index[ids]] >= 0
        if self.is_v4:
            self.dynamic_kind[ids] = self.dynamic_kind_table[e.command_index[ids]]
        r.reset(ids, e.motion_timing.tick, e.robot.data.root_pos_w.torch[ids, 1])
        counter = e.motion_timing.base.episodes[ids] + 1
        draw = noise(counter, ids, 10, 1477)
        pick = (draw[:, 0] + 1) * 0.5
        level = self.level_table[e.command_index[ids]].clamp_min(0)
        # Deterministic episode-varying waves: fixed direction or correlated sine.
        signs = torch.where(draw[:, 1] > 0, 1.0, -1.0)
        self.wave[ids] = torch.stack(
            (
                signs * (0.05 + (draw[:, 2] + 1) * 0.10),
                2.0 + (draw[:, 3] + 1) * 0.95,
                (draw[:, 4] + 1) * torch.pi,
                draw[:, 5],
            ),
            -1,
        )
        receive = ((self.axis[ids] == u.BRAKE) | (self.axis[ids] == u.LAUNCH)).nonzero(
            as_tuple=True
        )[0]
        drops = (self.axis[ids] == u.DROP).nonzero(as_tuple=True)[0]
        if len(receive):
            receive_ids = ids[receive]
            lv = level[receive]
            bank = self.banks[0]
            row = (
                (pick[receive] * bank["height_m"].shape[1])
                .long()
                .clamp_max(bank["height_m"].shape[1] - 1)
            )
            limits = self.receive_limits[lv]
            v = limits[:, 5] + (limits[:, 6] - limits[:, 5]) * (draw[receive, 6] + 1) * 0.5
            self._seed(
                receive_ids,
                bank,
                lv,
                row,
                forward=v,
                lateral=draw[receive, 7] * 0.07,
                vertical=bank["vertical_mps"][lv, row],
                extra_height=v * 0.0,
                yaw=draw[receive, 9] * 0.04,
                slip=v * 0.0,
            )
        if len(drops):
            drop_ids = ids[drops]
            lv = level[drops]
            bank = self.banks[1]
            row = (
                (pick[drops] * bank["height_m"].shape[1])
                .long()
                .clamp_max(bank["height_m"].shape[1] - 1)
            )
            limits = self.drop_limits[lv]
            equivalent = limits[:, 0] + (limits[:, 1] - limits[:, 0]) * (draw[drops, 6] + 1) * 0.5
            injected = (drop_ids + counter[drops]).remainder(2) == 0
            gap = 0.02 + (draw[drops, 8] + 1) * 0.02
            v = e.target_xy[drop_ids, 0]
            lateral, yaw, slip = (
                draw[drops, 7] * 0.09,
                draw[drops, 9] * 0.10,
                draw[drops, 3] * 0.045,
            )
            if self.probe_cases is not None:
                cases = self.probe_cases[drop_ids]
                lv, row = cases[:, 0].long(), cases[:, 1].long()
                equivalent, injected, gap = cases[:, 2], cases[:, 3].bool(), cases[:, 4]
                lateral, yaw, slip = v * 0.0, v * 0.0, v * 0.0
            clearance, vz = u.drop_release(equivalent, gap, injected)
            r.release_height[drop_ids], r.injected[drop_ids] = equivalent, injected
            self._seed(
                drop_ids,
                bank,
                lv,
                row,
                forward=v,
                lateral=lateral,
                vertical=vz,
                extra_height=clearance,
                yaw=yaw,
                slip=slip,
            )
        return torch.cat((ids[receive], ids[drops]))

    def _seed(self, ids, bank, level, row, *, forward, lateral, vertical, extra_height, yaw, slip):
        from isaaclab.utils.math import quat_mul

        e = self.env
        base_angle = e.DR_static_ground_angle[ids]
        z = bank["height_m"][level, row] + extra_height
        nominal = bank["quaternion"][level, row]
        slope = torch.stack(
            (torch.sin(base_angle / 2), base_angle * 0, base_angle * 0, torch.cos(base_angle / 2)),
            -1,
        )
        root = torch.cat((e.scene.env_origins[ids].clone(), quat_mul(slope, nominal)), -1)
        root[:, 2] += z
        q = bank["q"][level, row]
        dq = bank["dq"][level, row]
        angular = bank["angular_w"][level, row]
        co, si = base_angle.cos(), base_angle.sin()
        velocity = torch.stack(
            (
                lateral,
                co * forward - si * vertical,
                si * forward + co * vertical,
                angular[:, 0],
                co * angular[:, 1] - si * yaw,
                si * angular[:, 1] + co * yaw,
            ),
            -1,
        )
        wheel = forward[:, None] * bank["wheel_gain"][level, row]
        dq[:, self.wheels] = wheel * torch.stack((1 + slip, 1 - slip), -1)
        e.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
        e.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
        e.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
        e.robot.write_joint_velocity_to_sim_index(velocity=dq, env_ids=ids)
        e.initial_leg_targets[ids] = e.leg_target[ids] = e.executed_leg[ids] = q[:, self.legs]
        e.wheel_target[ids] = e.executed_wheel[ids] = dq[:, self.wheels]
        e.student_previous_physical[ids] = torch.cat(
            (
                q[:, self.legs[:2]],
                dq[:, self.wheels[:1]],
                q[:, self.legs[2:]],
                dq[:, self.wheels[1:]],
            ),
            -1,
        )
        self.progress.last_x[ids] = root[:, 1]
        e.student_h0[ids] = z
        self.expected_height[ids] = z
        e._motion_reset_epoch += 1

    def after_execution_reset(self, ids, seeded):
        e = self.env
        if len(seeded):
            b = e.motion_timing.base
            target = b.adopted[seeded].clone()
            target[:, [2, 5]] = e.executed_wheel[seeded]
            for slot in (b.adopted, b.requested, b.prev_target, b.older_target):
                slot[seeded] = target
            b.targets[:, seeded] = target[None]
        self.weight[ids] = e.robot.data.body_mass.torch[ids].sum(-1) * 9.81

    def sample_native(self):
        ids = self.native_ids
        e = self.env
        tick = e.motion_timing.tick
        if self.last_native_tick == tick or not len(ids):
            return
        self.last_native_tick = tick
        force = e.sensor.data.net_forces_w.torch
        loads = force[ids[:, None], e.wheel_sensor_ids, 2].clamp_min(0)
        body = force[ids[:, None], self.nonwheels].norm(dim=-1).amax(dim=-1) > 2.0
        self.progress.native(ids, tick, loads, body, stair_down=self.native_is_stair)
        if self.probe_capture is not None:
            self.probe_capture(e, tick, loads, body)

    def modes(self, command):
        mod = v4 if self.is_v4 else u
        return mod.modes(
            command,
            self.axis,
            asymmetric=self.progress.asymmetric(self.axis, self.env.motion_timing.tick),
            is_flat=getattr(self.env, "motion_flat_terrain", None),
        )

    def exempt_height(self):
        tick = self.env.motion_timing.tick
        air, buffer = drop_masks(self.axis, self.progress.touch_ms, tick)
        if self.is_v4:
            s_air, s_buf = stair_down_masks(
                self.axis, self.progress.stair_was_air, self.progress.stair_touch_ms, tick
            )
            return air | buffer | s_air | s_buf
        return air | buffer

    def loads(self):
        e = self.env
        ordinary = e.sensor.data.net_forces_w.torch[:, e.wheel_sensor_ids, 2].clamp_min(0)
        native_mask = (
            (self.axis == u.DROP) | (self.axis == v4.STAIR_DOWN)
            if self.is_v4
            else (self.axis == u.DROP)
        )
        return torch.where(native_mask[:, None], self.progress.load, ordinary)

    def command(self, age, target, goals):
        r = self.progress
        if self.is_v4:
            return v4.schedule(
                age,
                target,
                goals,
                self.axis,
                r.rise_tick * 0.01,
                r.launch_tick * 0.01,
                self.wave,
                self.dynamic_kind,
                r.stair_done_tick * 0.01,
            )
        return u.schedule(
            age, target, goals, self.axis, r.rise_tick * 0.01, r.launch_tick * 0.01, self.wave
        )

    def phase_flags(self, age, goals):
        r = self.progress
        settled = torch.where(self.axis == u.DROP, r.settle_ms >= 0, r.brake_tick >= 0)
        if self.is_v4:
            return v4.phase_flags(
                age, goals, self.axis, r.launch_tick * 0.01, settled, r.stair_done_tick * 0.01
            )
        return u.phase_flags(age, goals, self.axis, r.launch_tick * 0.01, settled)

    def finish(self, result):
        e = self.env
        terminal, truncated = result
        step = e.rise_hold.episode.steps
        if self.is_v4:
            limit = v4.episode_step_limit(self.axis)
            timeout = (truncated | (step >= limit)) & ~terminal
        else:
            short = (self.axis >= u.BRAKE) & (self.axis <= u.DROP)
            timeout = (truncated | (short & (step >= u.SHORT_STEPS))) & ~terminal
        e.rise_hold.normal_timeout.copy_(timeout)
        e.episode_result_snapshot[:, 1] = timeout
        e.episode_result_snapshot[:, 4] = terminal | timeout
        return terminal, timeout

    def observe(self, result, scoring):
        e = self.env
        s = e.recovery_snapshot
        data = e.robot.data
        extra = {}
        if self.is_v4:
            surface = getattr(e, "motion_surface", None)
            pos_y = data.root_pos_w.torch[:, 1]
            if surface is not None and hasattr(surface, "step_index"):
                extra["stair_step"] = surface.step_index(pos_y)
                extra["stair_end_y"] = surface.edges + surface.steps * surface.tread
            age = e.rise_hold.episode.steps.float() * 0.01
            _, _, dyn_trans = v4.dynamic_profile(
                age, e.target_xy, e.maneuver_goal_height, self.dynamic_kind
            )
            extra["dynamic_transient"] = dyn_trans
        self.progress.observe(
            tick=e.motion_timing.tick,
            step=e.rise_hold.episode.steps,
            axis=self.axis,
            command=e.motion_action_command,
            target=e.target_xy,
            goals=e.maneuver_goal_height,
            valid=e.student_actor_valid & s[:, 29].bool(),
            ended_bad=result[0],
            score_window=scoring,
            posture=e.standing_snapshot,
            height=s[:, 6],
            clearance=s[:, 13],
            linear=data.root_lin_vel_w.torch[:, [1, 0]],
            yaw_rate=s[:, 9],
            position=data.root_pos_w.torch[:, 1],
            weight=self.weight,
            load=self.loads(),
            **extra,
        )

    def readback(self):
        e = self.env
        r = self.progress
        seeded = (self.axis >= u.BRAKE) & (self.axis <= u.DROP)
        from ground_height import from_env

        entry = e.motion_timing.tick == 0
        checks = dict(
            has_native_motion_owner=bool(e.actor_valid_pre()[seeded].all()),
            real_height_matches_release=(
                bool(
                    torch.allclose(
                        from_env(e)[seeded], self.expected_height[seeded], atol=2e-5, rtol=0
                    )
                )
                if entry
                else None
            ),
            warm_adopted_wheel_matches_dq=(
                torch.equal(
                    e.motion_timing.base.adopted[seeded][:, [2, 5]],
                    e.robot.data.joint_vel.torch[seeded][:, self.wheels],
                )
                if entry
                else None
            ),
            horizontal_drop_plane=bool((e.DR_static_ground_angle[self.drop_ids] == 0).all()),
        )
        if self.is_v4:
            checks["stair_down_nonflat"] = bool((~e.motion_flat_terrain[self.stair_down_ids]).all())
            checks["rough_h1_nonflat"] = bool((~e.motion_flat_terrain[self.axis == v4.ROUGH]).all())
        if entry and (not bool(seeded.any()) or not all(checks.values())):
            raise RuntimeError("Unified Motion physical reset/readback differs: " + str(checks))
        out = dict(
            checks=checks,
            version=v4.REWARD if self.is_v4 else u.REWARD,
            Actor=31,
            Critic=881,
            simulated_receive_rows=int(seeded.sum()) - len(self.drop_ids),
            drop_rows=len(self.drop_ids),
            native_contact_sample_ms=1,
            observed_drop_touch_rows=int((r.touch_ms >= 0).sum()),
            peak_combined_main_wheel_load_N=float(r.impact_max.max()),
        )
        if self.is_v4:
            out.update(
                dynamic_rows=int((self.axis == v4.DYNAMIC).sum()),
                stair_down_rows=len(self.stair_down_ids),
                rough_h1_rows=int((self.axis == v4.ROUGH).sum()),
                multi_height_rows=int((self.axis == v4.MULTI_HEIGHT).sum()),
                observed_stair_down_max_step=int(r.stair_max_step.max()),
            )
        return out
