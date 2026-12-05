"""Use the existing V4 reset, sensor and delay boundaries for Motion050 v3."""

from __future__ import annotations

import torch

from native_stand.tasks.motion import complete_matrix as matrix
from native_stand.tasks.motion import downhill as d
from native_stand.tasks.motion import drop_receive
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.unified_progress import Progress
from native_stand.tasks.motion.unified_reward import drop_masks


class UnifiedRuntime:
    def __init__(self, env, banks):
        self.env = env
        stage = env.stage_spec
        program = stage["command_program_version"]
        self.progressive = program in u.PROGRESSIVE_PROGRAMS
        self.outcome = program in u.OUTCOME_PROGRAMS
        self.zero_speed = program in matrix.ZERO_SPEED_PROGRAMS
        self.maneuver = program == matrix.MANEUVER_PROGRAM
        self.progress = Progress(
            env.num_envs,
            device=env.device,
            progressive=self.progressive,
            outcome=self.outcome,
            complete_matrix=program in matrix.PROGRAMS,
            zero_speed=self.zero_speed,
            maneuver=self.maneuver,
        )
        make = self.progress.brake_tick.new_tensor
        self.axis_table = make([u.axis_id(a) for a in stage["maneuver_tasks"]])
        self.level_table = make(stage["unified_levels"])
        slots = make(stage["sampling_slots"])
        self.axis = self.axis_table[slots].clone()
        if self.maneuver:
            self.relaxed_retention = make(
                [
                    int(
                        p >= 0 and a == 0.50 and not purpose.startswith("focus_") and vx == yaw == 0
                    )
                    for p, a, purpose, (vx, yaw) in zip(
                        stage["identified_profiles"],
                        stage["identified_amplitudes"],
                        stage["cohort_purposes"],
                        stage["commands"],
                        strict=True,
                    )
                ]
            ).bool()

        self.drop_ids = (self.axis == u.DROP).nonzero(as_tuple=True)[0]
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
        self.receiver_window = self.receiver_contacts = None
        if "receiver_drop_cases" in stage:
            self.receiver_cases = self.weight.new_tensor(
                [case if case is not None else (0, -1) for case in stage["receiver_drop_cases"]]
            )
            self.receiver_rows = self.receiver_cases[slots, 0] > 0
            self.receiver_ids = self.receiver_rows.nonzero().flatten()
            self.receiver_in_drop = self.receiver_rows[self.drop_ids]
            self.receiver_window = drop_receive.Window(env.num_envs, env.device)
            if env.physics_dt != 0.001:
                raise ValueError("M09 receiver requires the 1 ms physical clock")
        # Optional one-shot zero-PPO cases. The ordinary config never supplies a probe.
        self.probe_cases = None
        self.probe_capture = None
        self.last_native_tick = -1
        self.expected_height = self.weight.new_zeros(env.num_envs)
        self.downhill = None
        self.matrix = None
        self.reward_version = u.PROGRAM_REWARDS[program]
        self.dynamic_kind = None
        self.height_turn = None
        if program in u.MIXED_PROGRAMS:
            self.dynamic_kind = make(
                [
                    1 if "_ramp_" in p else 2 if "_burst_" in p else 0
                    for p in stage["cohort_purposes"]
                ]
            )
            if self.progressive:
                self.height_turn = make(
                    ["_turn025_" in p or "_turn040_" in p for p in stage["cohort_purposes"]]
                ).bool()
        if program in u.DOWNHILL_PROGRAMS:
            from .motion_downhill_runtime import DownhillRuntime

            self.downhill = DownhillRuntime(env)
        if program in matrix.PROGRAMS:
            from .motion_matrix_runtime import Runtime

            self.matrix = Runtime(self)

    def _bank(self, bank):
        names = self.env.robot.joint_names
        order = [bank["joint_names"].index(n) for n in names]
        if len(order) != len(bank["joint_names"]):
            raise ValueError("v3 release bank and instantiated articulation differ")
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
        receiver = drops[:0]
        if self.receiver_window is not None:
            special = self.receiver_rows[ids[drops]]
            receiver, drops = drops[special], drops[~special]
            self.receiver_window.reset(ids, e.motion_timing.tick)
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
        if len(receiver):
            rx = ids[receiver]
            depth, pose = self.receiver_cases[e.command_index[rx]].unbind(-1)
            # A fixed case holds exactly one isolated attitude; the mixed cells
            # rotate all seven attitudes and both release modes across resets.
            cycle = counter[receiver] + rx
            pose = torch.where(pose < 0, cycle.remainder(len(drop_receive.ATTITUDES)), pose).long()
            injected = cycle.remainder(2) == 0
            equivalent = depth * 0.01
            gap = 0.02 + (draw[receiver, 8] + 1) * 0.02
            clearance, vz = u.drop_release(equivalent, gap, injected)
            r.release_height[rx], r.injected[rx] = equivalent, injected
            forward = e.target_xy[rx, 0]
            self._seed(
                rx,
                self.banks[2],
                torch.zeros_like(pose),
                pose,
                forward=forward,
                lateral=forward * 0,
                vertical=vz,
                extra_height=clearance,
                yaw=forward * 0,
                slip=forward * 0,
            )
        seeded = [ids[receive], ids[drops], ids[receiver]]
        if self.downhill is not None:
            down = (self.axis[ids] == u.DOWNHILL).nonzero(as_tuple=True)[0]
            stair_ids = ids[down]
            if len(stair_ids):
                local = self.downhill.local[stair_ids]
                low, high = d.SPAWN_DISTANCE_M
                distance = low + (high - low) * (draw[down, 8] + 1) * 0.5
                speed = d.SPEED_MPS + 0.10 * draw[down, 6]
                zero = torch.zeros_like(speed)
                surface_z = zero
                forward_offset = -distance
                if self.progressive:
                    p = self.downhill.progress
                    first = p.start_tread[local]
                    lo, hi = d.TRANSITION_SPAWN_M
                    near = lo + (hi - lo) * (draw[down, 8] + 1) * 0.5
                    forward_offset = first * d.TREAD_M - torch.where(first > 0, near, distance)
                    surface_z = -first * d.RISE_M
                    speed = p.speed[local]
                neutral = torch.full_like(level[down], 5)  # 0.275 m level leg pose
                self._seed(
                    stair_ids,
                    self.banks[1],
                    level[down] * 0,
                    neutral,
                    forward=speed,
                    lateral=0.03 * draw[down, 7],
                    vertical=zero,
                    extra_height=zero,
                    yaw=0.035 * draw[down, 9],
                    slip=0.025 * draw[down, 3],
                    forward_offset=forward_offset,
                    surface_z=surface_z,
                    reverse_heading=speed < 0 if self.outcome else None,
                )
                self.downhill.progress.reset(
                    local,
                    e.motion_timing.tick,
                    e.scene.env_origins[stair_ids, 1] + forward_offset,
                )
            seeded.append(stair_ids)
        if self.matrix is not None:
            seeded.append(self.matrix.seed(ids, draw))
        return torch.cat(seeded)

    def _seed(
        self,
        ids,
        bank,
        level,
        row,
        *,
        forward,
        lateral,
        vertical,
        extra_height,
        yaw,
        slip,
        forward_offset=0.0,
        surface_z=0.0,
        reverse_heading=None,
        heading=None,
        plant_slope=None,
    ):
        from isaaclab.utils.math import quat_mul

        e = self.env
        base_angle = e.DR_static_ground_angle[ids] if plant_slope is None else plant_slope
        z = bank["height_m"][level, row] + extra_height
        nominal = bank["quaternion"][level, row]
        if heading is not None:
            zero = heading * 0
            rotate = torch.stack((zero, zero, (heading / 2).sin(), (heading / 2).cos()), -1)
            nominal = quat_mul(rotate, nominal)
        slope = torch.stack(
            (torch.sin(base_angle / 2), base_angle * 0, base_angle * 0, torch.cos(base_angle / 2)),
            -1,
        )
        orientation = quat_mul(slope, nominal)
        if reverse_heading is not None:
            # XYZW half turn about world Z: qz(π) * q. Rotate the complete
            # attitude and root twist, keeping leg/channel conventions intact.
            x, y, zq, w = orientation.unbind(-1)
            flipped = torch.stack((-y, x, w, -zq), -1)
            orientation = torch.where(reverse_heading[:, None], flipped, orientation)
        root = torch.cat((e.scene.env_origins[ids].clone(), orientation), -1)
        root[:, 1] += forward_offset
        root[:, 2] += z + surface_z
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
        if reverse_heading is not None:
            flipped = velocity * velocity.new_tensor([-1, -1, 1, -1, -1, 1])
            velocity = torch.where(reverse_heading[:, None], flipped, velocity)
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
        if self.matrix is not None:
            self.matrix.reset_wrench(ids)

    def sample_native(self):
        ids = self.drop_ids
        e = self.env
        tick = e.motion_timing.tick
        if self.last_native_tick == tick:
            return
        self.last_native_tick = tick
        if len(ids):
            force = e.sensor.data.net_forces_w.torch
            loads = force[ids[:, None], e.wheel_sensor_ids, 2].clamp_min(0)
            body = force[ids[:, None], self.nonwheels].norm(dim=-1).amax(dim=-1) > 2.0
            if self.receiver_window is not None and len(self.receiver_ids):
                receiver_load, guide, nonwheel, invalid = self._receiver_ground()
                loads[self.receiver_in_drop] = receiver_load
                body[self.receiver_in_drop] = guide | nonwheel | invalid
            self.progress.native(ids, tick, loads, body)
            if self.receiver_window is not None and len(self.receiver_ids):
                selected = self.receiver_ids
                data = e.robot.data
                gravity = data.projected_gravity_b.torch[selected]
                tilt = torch.stack(
                    (
                        torch.atan2(gravity[:, 2], -gravity[:, 1]),
                        torch.atan2(gravity[:, 0], -gravity[:, 1]),
                    ),
                    -1,
                )
                self.receiver_window.record(
                    selected,
                    tick,
                    self.progress.touch_ms[selected],
                    receiver_load,
                    tilt,
                    data.root_ang_vel_w.torch[selected],
                    data.root_lin_vel_w.torch[selected],
                    data.root_pos_w.torch[selected, 2] - e.scene.env_origins[selected, 2],
                    e.target_xy[selected, 0],
                    guide,
                    nonwheel,
                    invalid,
                )
        if self.downhill is not None:
            self.downhill.sample(tick, self.weight)
        if self.matrix is not None:
            self.matrix.sample(tick)
        if self.probe_capture is not None and len(ids):
            self.probe_capture(e, tick, loads, body)

    def _receiver_ground(self):
        if self.receiver_contacts is None:
            from .terrain_scene import RoadBodyContacts, flat_plane_filters

            env = self.env
            names = env.sensor.body_names
            wheels = [int(i) for i in env.wheel_sensor_ids]
            guides = [i for i, name in enumerate(names) if name.startswith("guide_wheel_")]
            if not guides:
                raise RuntimeError("M09 contact readback requires guide wheels")
            body = [i for i in range(len(names)) if i not in (*wheels, *guides)]
            self.guide_end = 2 + len(guides)
            filters = flat_plane_filters(env, self.receiver_ids.tolist())
            columns = self.receiver_ids.new_tensor([*wheels, *guides, *body])
            self.receiver_contacts = RoadBodyContacts(env, columns, filters=filters)
            env.motion_matrix_readback["M09_ground_contacts"] = dict(
                rows=len(filters), guide_links=len(guides), body_links=len(body), tick_s=0.001
            )
        forces, invalid = self.receiver_contacts.forces()
        forces = forces[:, :, 0]
        loads = forces[:, :2, 2].clamp_min(0)
        hits = forces[:, 2:].norm(dim=-1) > drop_receive.BODY_N
        return (
            loads,
            hits[:, : self.guide_end - 2].any(-1),
            hits[:, self.guide_end - 2 :].any(-1),
            invalid,
        )

    def modes(self, command):
        audited = (
            getattr(self.env, "stage_spec", {}).get("outcome_scoring_version")
            in u.AUDITED_OUTCOME_VERSIONS
        )
        return u.modes(
            command,
            self.axis,
            asymmetric=self.progress.asymmetric(
                self.axis,
                self.env.motion_timing.tick,
                goals=self.env.maneuver_goal_height if audited else None,
            ),
            is_flat=getattr(self.env, "motion_flat_terrain", None),
            progressive=self.progressive,
            turning_height=(
                self.height_turn[self.env.command_index] if self.height_turn is not None else None
            ),
        )

    def exempt_height(self):
        air, buffer = drop_masks(self.axis, self.progress.touch_ms, self.env.motion_timing.tick)
        exempt = air | buffer
        if self.downhill is not None:
            down = self.downhill.progress
            height = down.air | down.buffer | down.height_transition
            if self.outcome:
                # Height above the tread directly under the root jumps at
                # each lip. The outcome uses actual runout height and load.
                height |= down.started & (down.final_tick < 0)
            exempt |= self.downhill.expand(height)
        return exempt

    def loads(self):
        e = self.env
        ordinary = e.sensor.data.net_forces_w.torch[:, e.wheel_sensor_ids, 2].clamp_min(0)
        loads = torch.where((self.axis == u.DROP)[:, None], self.progress.load, ordinary)
        if self.downhill is not None:
            loads[self.downhill.ids] = self.downhill.progress.load
        return loads

    def dynamic_clock(self, step, goals):
        return step - u.maneuver_height_delay(goals) if self.maneuver else step

    def dynamic_rows(self):
        return (self.axis == u.DYNAMIC) | (self.maneuver & (self.axis == u.SLOPE))

    def scoring_bounds(self):
        e = self.env
        start = u.scoring_start(e.target_xy, e.maneuver_goal_height, self.axis)
        end = u.scoring_end(self.axis, outcome=self.outcome)
        delay = u.maneuver_height_delay(e.maneuver_goal_height) * 0.01
        dynamic = self.dynamic_rows()
        start = torch.where(dynamic, 1.0 + delay, start)
        end = torch.where(dynamic, 13.0 + delay, end)
        start[self.matrix.push_ids] = (self.matrix.push_end + 500) * 0.01
        return start, end

    def command(self, age, target, goals):
        r = self.progress
        cmd, rate = u.schedule(
            age,
            target,
            goals,
            self.axis,
            r.rise_tick * 0.01,
            r.launch_tick * 0.01,
            self.wave,
            outcome=self.outcome,
        )
        if self.dynamic_kind is not None:
            kind = self.dynamic_kind[self.env.command_index]
            relative = age
            if self.maneuver:
                relative = self.dynamic_clock((age * 100).round().long(), goals) * 0.01
            cmd[:, 0] = torch.where(
                self.dynamic_rows(), u.dynamic_speed(relative, target, kind), cmd[:, 0]
            )
        return cmd, rate

    def phase_flags(self, age, goals):
        r = self.progress
        settled = torch.where(self.axis == u.DROP, r.settle_ms >= 0, r.brake_tick >= 0)
        if self.downhill is not None:
            settled[self.downhill.ids] = self.downhill.progress.final_tick >= 0
        quiet, ramp = u.phase_flags(age, goals, self.axis, r.launch_tick * 0.01, settled)
        dynamic = self.dynamic_rows()
        return quiet & ~dynamic, ramp & ~dynamic

    def finish(self, result):
        e = self.env
        short = (self.axis >= u.BRAKE) & (self.axis <= u.DROP)
        terminal, truncated = result
        step = e.rise_hold.episode.steps
        relative = self.dynamic_clock(step, e.maneuver_goal_height)
        due = (short & (step >= u.SHORT_STEPS)) | (
            (self.axis == u.DYNAMIC) & (relative >= u.DYNAMIC_STEPS)
        )
        if self.outcome:
            due |= u.short_focus(self.axis) & (step >= u.SHORT_FOCUS_STEPS)
        if self.downhill is not None:
            down = self.downhill
            due[down.ids] = down.due(step)
            e.recovery_snapshot[down.ids, 4] = (
                e.recovery_snapshot[down.ids, 4].bool() | down.progress.invalid
            ).to(e.recovery_snapshot)
        if self.matrix is not None:
            due |= (self.axis == u.CURB) & (step >= matrix.CURB_STEPS)
        timeout = (truncated | due) & ~terminal
        e.rise_hold.normal_timeout.copy_(timeout)
        e.episode_result_snapshot[:, 1] = timeout
        e.episode_result_snapshot[:, 4] = terminal | timeout
        return terminal, timeout

    def observe(self, result, scoring):
        e = self.env
        s = e.recovery_snapshot
        data = e.robot.data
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
        )
        if self.downhill is not None:
            self.downhill.observe(
                e.motion_timing.tick,
                valid=e.student_actor_valid & s[:, 29].bool() & ~result[0],
                weight=self.weight,
            )
        if self.matrix is not None:
            self.matrix.observe(e.student_actor_valid & s[:, 29].bool(), result[0])

    def readback(self):
        e = self.env
        r = self.progress
        original_seeded = (self.axis >= u.BRAKE) & (self.axis <= u.DROP)
        seeded = original_seeded | (self.axis == u.DOWNHILL)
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
        if entry and (not bool(seeded.any()) or not all(checks.values())):
            raise RuntimeError("Motion v3 physical reset/readback differs: " + str(checks))
        result = dict(
            checks=checks,
            version=self.reward_version,
            Actor=31,
            Critic=881,
            simulated_receive_rows=int(original_seeded.sum()) - len(self.drop_ids),
            drop_rows=len(self.drop_ids),
            native_contact_sample_ms=1,
            observed_drop_touch_rows=int((r.touch_ms >= 0).sum()),
            peak_combined_main_wheel_load_N=float(r.impact_max.max()),
        )
        if self.downhill is not None:
            self.downhill.open_contacts()
            result["downhill"] = e.motion_downhill_readback
        if self.matrix is not None:
            self.matrix.open()
            self.matrix.open_road_contacts()
            result["full_matrix"] = e.motion_matrix_readback
        return result
