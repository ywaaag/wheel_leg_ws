"""Formal C-owned short-tread Stair in the existing Isaac/V4 step."""

import torch

from native_stand.tasks.motion.encoding import LEGS
from native_stand.tasks.stair.firmware_relay import COURSE, STAGES, RelayEpisode, motion_reward
from native_stand.tasks.stair.spec import CONTACT_PATCH, POLICY_DT, STAND_HEIGHT

from .stair_relay_probe import FirmwareStairProbe
from .stair_row_safety import isolated_flat_spin_candidate


class FirmwareStairSkill(FirmwareStairProbe):
    course_version = COURSE
    paired = True

    def __init__(self, *args, paired_settings=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_every = (paired_settings or {}).get("frozen_first_approach_every")
        self.flat_fault_rule = (paired_settings or {}).get("flat_spin_projection_isolation")
        self.end_flat_at_detection = (paired_settings or {}).get(
            "matched_flat_false_detection"
        ) == "terminal_on_c_detection"

    def attach(self, env):
        self.scene_level = env.stage_spec["stair_relay_geometry"]["level"]
        super().attach(env)
        self.lesson = RelayEpisode(env.num_envs, env.device, self.scene_level)
        self.returns = self.starts.new_zeros(env.num_envs)
        self.stopped = self.raised.clone()
        self.second_pairs = None
        self.speed = self.wheel_top.new_full((env.num_envs,), 2.0)
        self.flat = ~env.motion_stair_rows
        self.rehearsal = env.motion_stair_rehearsal
        self.rehearsal_xy = self.command_out.new_tensor(env.stage_spec["commands"])[
            env.motion_stair_slots
        ]
        self.motion_raw = self.entry_target.clone()
        self.motion_rewards = self.speed.clone().zero_()
        self.motion_command_sample = self.command_out.clone()
        self.motion_error = self.command_out.clone()
        self.bad_native_status = self.stopped.clone()
        self.frozen_approach = (
            (torch.arange(env.num_envs, device=env.device) % self.fixed_every == 0)
            & ~self.rehearsal
            if self.fixed_every
            else torch.zeros_like(self.rehearsal)
        )
        self.frozen_rows = self.frozen_approach.nonzero(as_tuple=True)[0]
        self.frozen_sample = self.stopped.clone()
        self.motion_segment_done = self.stopped.clone()
        self.motion_handoff_credit = self.motion_rewards.clone()
        self.relay_sample_counts = self.starts.new_zeros(4)
        self.invalid_step = torch.zeros_like(self.stopped)
        self.isolated_faults = []
        if self.flat_fault_rule:
            self.spin_rehearsal = (
                self.rehearsal & (self.rehearsal_xy[:, 0] == 0) & (self.rehearsal_xy[:, 1] != 0)
            )
            cols = []
            for i in env.wheel_body_ids:
                body = int(i)
                (column,) = [
                    k
                    for k, (s, b, _) in enumerate(env.geometry)
                    if b == body and s["type"] == "Cylinder"
                ]
                cols.append(column)
            self.wheel_projection_columns = self.starts.new_tensor(cols)
        env.motion_stair_readback["firmware_control"] = {
            "device_library": self.binding,
            "native_adoption": True,
            "physical_dt_ms": 1,
            "C_pd_ms": 5,
            "policy_ms": 10,
            "nominal_packet_to_pd_ms": 5,
            "extra_v4_target_delay_ms": 0,
            "IMU": "root_link_ideal_INS",
            "motor_report": "delayed_V4_motor_proxy",
        }
        if self.fixed_every:
            env.motion_stair_readback["frozen_approach_rows"] = self.frozen_rows.numel()
        if self.flat_fault_rule:
            env.motion_stair_readback["flat_spin_projection_isolation"] = self.flat_fault_rule
        if self.end_flat_at_detection:
            env.motion_stair_readback["matched_flat_false_detection"] = {
                "end": "first_real_c_detection_at_next_policy_boundary",
                "control_uses_simulator_terrain_label": False,
                "motion_reward": -0.5,
            }

    def set_level(self, level):
        # Geometry is authored at scene construction: no grade may be reported
        # for a different tread length before the checkpoint-boundary rebuild.
        self.level = self.scene_level
        stage = STAGES[self.scene_level]
        self.env.stage_spec["stair_support_phase"]["spawn_edge_distance_m"] = list(
            stage.spawn_edge_distance_m
        )

    def reset(self, env, ids):
        super().reset(env, ids)
        self.lesson.reset(ids)
        self.returns[ids] = 0
        self.stopped[ids] = False
        self.bad_native_status[ids] = False
        from runtime_support import noise

        draw = noise(env.identified_dr.episodes[ids], ids, 1, 94817)[:, 0]
        self.speed[ids] = (1.9 + 0.30 * draw).clamp(1.6, 2.2)

    def active_firmware_rows(self):
        return self.ordinary(self.env) & ~self.stopped

    def approach_speed(self):
        return self.speed

    def initial_command(self, age):
        forward, yaw, height = super().initial_command(age)
        ramp = ((age - 250) / 800).clamp(0.0, 1.0)
        return (
            torch.where(self.rehearsal, self.rehearsal_xy[:, 0] * ramp, forward),
            torch.where(self.rehearsal, self.rehearsal_xy[:, 1] * ramp, yaw),
            torch.where(self.rehearsal, STAND_HEIGHT, height),
        )

    def _fixed_approach_active(self):
        return self.frozen_approach & (self.gate.return_ms < 0)

    def motion_frame(self):
        obs, active = super().motion_frame()
        return obs, active & ~self._fixed_approach_active() if self.fixed_every else active

    def actions(self, env, raw):
        self.motion_segment_done.zero_()
        self.motion_handoff_credit.zero_()
        return super().actions(env, raw)

    def motion_packet(self, inputs):
        self.motion_command_sample.copy_(inputs[:, 22:25] * inputs.new_tensor([4.0, 4.0, 0.5]))
        packet = self.motion_raw.clamp(-1.0, 1.0)
        if self.fixed_every:
            self.frozen_sample.copy_(self._fixed_approach_active())
            ids = self.frozen_rows
            fixed = self.motion_actor.mean(inputs.index_select(0, ids))
            packet[ids] = torch.where(self.frozen_sample[ids, None], fixed, packet[ids])
        return packet

    def handle_native_invalid(self, invalid, frame, tick):
        # Pose/timeout/stale feedback is a failed episode. Do not let one stopped
        # robot abort a vector rollout or continue applying a stale C target.
        self.bad_native_status |= self.c.status < 0
        self.stopped |= invalid

    def after_v4_apply(self):
        env = self.env
        # Effort is motor plus wheel loss; independent passive/NET forces stay active.
        env.effort.sub_(env.motion_timing.base.motor_actual * self.stopped[:, None])
        env.robot.set_joint_effort_target_index(target=env.effort, joint_ids=env.ids)

    def after_native_adoption(self, frame, tick, controlled):
        at_entry = self.stair_owned & (frame["stair_tick"] == tick) & (tick > 0)
        detected = controlled & (frame["impact_tick"] == tick) & (tick > 0)
        self._record_c_action(detected, at_entry)
        returned, release = super().after_native_adoption(frame, tick, controlled)
        self.entry_target.copy_(torch.where(at_entry[:, None], frame["target"], self.entry_target))
        self.returns.add_(returned)
        self.progress.reward.add_(
            returned & (self.returns == 1) & self.lesson.adopted[:, 0] & ~self.flat
        )
        second_ready = self.lesson.raised_and_released(release)
        self.progress.reward.add_(3.0 * second_ready)
        # A new riser starts new reward/geometry baselines, keeping body, V4,
        # C state and pending packets continuous.
        next_riser = release & ~self.flat & self.lesson.second
        ids = next_riser.nonzero(as_tuple=True)[0]
        if ids.numel():
            earned = self.progress.reward[ids].clone()
            self.progress.reset(ids, self.level if self.level < 3 else 2)
            self.progress.reward[ids] = earned
            self.geometry_cache = None
        finished = self.returns >= 2
        self.command_out[:, 0].masked_fill_(finished, 0.0)
        self.command_out[:, 2].masked_fill_(finished, 0.25)

    def _record_c_action(self, detected, at_entry):
        self.lesson.c_event(detected, at_entry, is_flat=self.flat)
        if self.fixed_every:
            live = ~self._fixed_approach_active()
            live_entry = at_entry & live
            self.motion_segment_done |= live_entry
            # This is credit to the preceding approach, including when the
            # first adopted Stair packet arrived on its own transition.
            matched = torch.where(
                self.lesson.started_second, self.lesson.adopted[:, 1], self.lesson.adopted[:, 0]
            )
            # Attribute a failed negative control to the approach at the
            # actual C event even when no Motion packet is adopted that tick.
            false_detection = (
                detected & live & ~self.rehearsal if self.end_flat_at_detection else live_entry
            )
            self.motion_handoff_credit.add_(
                0.5 * (live_entry & matched) - 0.5 * (false_detection & self.flat)
            )

    def step_surface(self):
        edge, height = super().step_surface()
        return (
            edge + self.lesson.started_second * self.lesson.depth,
            height + self.lesson.started_second * self.env.motion_stair_rise,
        )

    def read_step_pairs(self):
        first = self.contact_pairs.read()
        second = first
        if self.lesson.second:
            if self.second_pairs is None:
                from .stair_contacts import StairContactPairs

                self.second_pairs = StairContactPairs(self.env, CONTACT_PATCH, second=True)
            second = self.second_pairs.read()
        active = self.ordinary(self.env) & ~self.flat
        wheel = self.env.wheel_sensor_ids
        self.lesson.contacts(
            (first[1][:, wheel] >= 5).any(-1),
            (second[1][:, wheel] >= 5).any(-1) & self.lesson.second,
            active=active,
            second_obstruction=(second[1] >= 5).any(-1) & self.lesson.second,
        )
        select = self.lesson.started_second[:, None]
        return tuple(torch.where(select, b, a) for a, b in zip(first, second, strict=True))

    def sample(self):
        sample = super().sample()
        if sample is not None:
            self.progress.reward.add_(
                self.lesson.sample(
                    sample,
                    active=self.ordinary(self.env),
                    stair_owns=self.stair_owned,
                    returns=self.returns,
                )
            )
            self.progress.contact_fault |= sample["invalid_pairs"] & self.ordinary(self.env)

    def close_second_contact_view(self):
        if self.second_pairs is not None:
            self.second_pairs.close()
            self.second_pairs = None

    def _terminal_and_next_motion(self, safety_end, guards):
        self.invalid_step.zero_()
        names, masks = zip(*guards, ("C device bridge error", self.bad_native_status), strict=True)
        failed = torch.stack(masks).any(-1)
        if bool(failed.any()):
            if not self.flat_fault_rule:
                self._raise_fault(masks, names, failed.tolist())
            self._isolate_or_raise(names, masks)
        lesson = self.lesson
        success = lesson.complete if lesson.second else self.raised & lesson.raised
        # Matched flat runout is a normal control ending, never a fictitious stair.
        unsafe = self.stopped | lesson.premature | (safety_end & ~self.flat)
        ended = success | unsafe | safety_end | (lesson.clock >= 8500)
        if not lesson.second:
            ended |= self.raised
        if self.end_flat_at_detection:
            # A negative control has already failed. Keep the C event in the
            # score, but do not roll out a climbing policy on the bare floor.
            # This is an ordinary terminal, after every hard safety guard.
            ended |= lesson.false_flat & self.flat & ~self.rehearsal
        ended |= self.invalid_step
        success &= ~(unsafe | self.invalid_step)
        self.progress.reward.add_(
            8.0 * (success & lesson.second) - 5.0 * (ended & ~success & ~self.flat)
        )
        self.lesson.record(
            done=ended & ~self.rehearsal,
            unsafe=unsafe,
            flat=self.flat,
            frozen=self.frozen_approach if self.fixed_every else None,
        )
        if self.fixed_every:
            self.relay_sample_counts.add_(
                torch.stack(
                    (
                        (self.actual_motion & ~self.frozen_sample & ~self.invalid_step).sum(),
                        (self.actual_motion & self.frozen_sample).sum(),
                        (self.actual_sample & ~self.frozen_approach).sum(),
                        (self.actual_sample & self.frozen_approach).sum(),
                    )
                )
            )
        self._score_motion(safety_end | unsafe, success)
        if self.flat_fault_rule:
            self.motion_rewards.masked_fill_(self.invalid_step, 0.0)
            self.progress.reward.masked_fill_(self.invalid_step, 0.0)
        return ended, success

    def fault_detail(self, invalid):
        detail = super().fault_detail(invalid)
        rows = detail["rows"]
        detail["paired_firmware"] = {
            "slot": self.env.motion_stair_slots[rows].tolist(),
            "rehearsal": self.rehearsal[rows].tolist(),
            "false_flat": self.lesson.false_flat[rows].tolist(),
            "command": self.command_out[rows].tolist(),
            **{
                key: self.c.frame[key][rows].tolist()
                for key in ("phase", "owner", "impact_tick", "stair_tick", "return_tick")
            },
        }
        return detail

    def _isolate_or_raise(self, names, masks):
        env = self.env
        runtime = names.index("runtime fault")
        other = torch.stack(masks[:runtime] + masks[runtime + 1 :]).any(0)
        candidate = isolated_flat_spin_candidate(
            env._stair_geometry_values["gaps_m"],
            self.wheel_projection_columns,
            env.contact_force,
            in_scope=self.spin_rehearsal
            & self.flat
            & self.motion_owned
            & self.ordinary(env)
            & ~self.stopped
            & ~env.motion_road_exit,
            physical_fault=masks[runtime],
            other_fault=other
            | (env.closure_each.amax(-1) > env.cfg.closure_fault_m)
            | torch.stack([v for k, v in env.terminal_causes.items() if k != "closure"]).any(0),
            penetration_limit_m=env.recovery_config["initialization"]["severe_penetration_m"],
            config=self.flat_fault_rule,
        )
        hard = masks[:runtime] + (masks[runtime] & ~candidate,) + masks[runtime + 1 :]
        if (
            int(candidate.sum()) + len(self.isolated_faults)
            > self.flat_fault_rule["max_per_update"]
        ):
            hard += (candidate,)
            names += ("flat projection isolation limit",)
        retained = torch.stack(hard).any(-1).tolist()
        if any(retained):
            self._raise_fault(hard, names, retained)
        self.invalid_step.copy_(candidate)
        self.isolated_faults.append(
            {
                "kind": "flat_spin_main_wheel_projection",
                **self.fault_detail(candidate),
            }
        )

    def _score_motion(self, unsafe, success):
        from ground_height import from_env
        from isaaclab.utils.math import quat_apply_inverse

        env = self.env
        data = env.robot.data
        sample = self._measure()
        command = self.motion_command_sample
        height = from_env(env)
        vx = -quat_apply_inverse(data.root_quat_w.torch, data.root_lin_vel_w.torch)[:, 2]
        yaw = data.root_ang_vel_w.torch[:, 2]
        density = motion_reward(
            command=command,
            height=height,
            vx=vx,
            yaw=yaw,
            angles=sample["angles_rad"],
            tilt_speed=sample["tilt_speed_rad_s"],
            load=sample["wheel_up_N"],
            weight=sample["body_weight_N"],
            legs=data.joint_pos.torch[:, env.ids][:, LEGS],
            flat=self.flat,
            tracking_cost=self.fixed_every is not None,
        )
        if self.fixed_every:
            active = self.actual_motion & ~self.frozen_sample
            self.motion_rewards.copy_(
                (POLICY_DT * density - 2.0 * unsafe) * active
                + self.motion_handoff_credit
                + 0.5 * (success & ~self.frozen_sample)
            )
        else:
            self.motion_rewards.copy_(
                (POLICY_DT * density - 2.0 * unsafe) * self.actual_motion + 0.5 * success
            )
        self.motion_error.copy_(
            (torch.stack((vx, yaw, height), -1) - command).abs() * self.actual_motion[:, None]
        )
