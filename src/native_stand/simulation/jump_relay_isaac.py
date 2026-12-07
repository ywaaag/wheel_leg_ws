"""One Isaac world and a single V4 drive across both policy switches."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from native_stand.artifacts.io import read_json
from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY, CRITIC_KEY
from native_stand.simulation.jump_isaac import _on_tensor_stream, open_process_app
from native_stand.simulation.jump_isaac_scene import PHYSICAL_CONTRACT, tensor
from native_stand.tasks.jump import relay, relay_height, relay_history, relay_robust
from native_stand.tasks.jump.geometry import ClosedChain
from native_stand.tasks.motion.encoding import LEGS, encode_frame, encode_task
from native_stand.tasks.recovery.cubic_randomization import draw

from .jump_relay_execution import RelayDrive
from .relay_diagnostic import RelayNonfiniteTrace

CATCH_CHECK_MS = 50


@dataclass(frozen=True)
class MotionStartFrame:
    level: int
    approach_ms: int
    plant: tuple
    drive: dict
    failed: torch.Tensor
    plant_fault: torch.Tensor
    observation_history: tuple | None = None
    cohort: tuple | None = None


class MotionFrameBank:
    """Rotate independent cohorts; refresh one after a bounded reuse block."""

    def __init__(self, size, reuses):
        self.size, self.reuses = size, reuses
        self.clear()

    def clear(self):
        self.frames = []
        self.cursor = self.used = 0

    def choose(self, level):
        if self.frames and self.frames[0].level != level:
            self.clear()
        if len(self.frames) < self.size or self.used == self.reuses:
            return None
        frame = self.frames[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.frames)
        self.used += 1
        return frame

    def append(self, frame):
        if len(self.frames) == self.size:
            self.frames.pop(0)
            self.cursor = (self.cursor - 1) % self.size
        self.frames.append(frame)
        self.used = 0


class IsaacRelay:
    infinite_horizon = False
    _nonfinite_trace = None

    def __init__(
        self, job, resources, motion, decoder, output, measurement, *, track_nonfinite=False
    ):
        self.job, self.measurement = job, measurement
        self.num_envs, self.device = job.runtime.envs, job.runtime.device
        self.motion, self.decoder = motion, decoder
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self._nonfinite_trace = RelayNonfiniteTrace() if track_nonfinite else None
        rule = job.assets["jump_relay"]
        self.jump_ms, self.catch_ms = rule["jump_ms"], rule["catch_ms"]
        self.approach_range = (rule["approach_min_ms"], rule["approach_max_ms"])
        self.tuck_enabled = relay.tuck_course(job)
        self.extended_tuck = relay.extended_tuck(job)
        self.history_teacher = relay.history_teacher(job)
        self.whole_enabled = relay.whole_height(job)
        self.robust_enabled = relay.robust(job)
        self.hardening_enabled = relay.hardening(job)
        self.height_enabled = relay.height_course(job) or self.whole_enabled
        if self.robust_enabled:
            self.course = relay_robust.RobustCourse(targeted=self.hardening_enabled)
        elif self.whole_enabled:
            self.course = relay_height.WholeHeightCourseWindow()
        elif self.height_enabled:
            self.course = relay_height.HeightCourseWindow()
        elif self.history_teacher:
            self.course = relay.TeacherCourseWindow()
        else:
            self.course = relay.TuckCourseWindow() if self.tuck_enabled else relay.CourseWindow()
        self.max_approach_reuses = relay.approach_reuses(job)
        self.start_rule = job.assets.get("jump_relay_start", {})
        self.rolling_start = self.start_rule.get("version") == "rolling_motion_v1"
        size = self.start_rule.get("bank_size")
        self._frame_bank = MotionFrameBank(size, self.max_approach_reuses) if size else None
        self._cohort_dr = self._loaded_cohort = None
        self.fast_tick = relay.fast_tick_options(job)
        self._start_frame = None
        self._start_frame_uses = 0
        self.approach_replayed = False
        self._catch_success = None
        self._rolling_reset_rows = 0
        self.critic_fields = relay.critic_fields(job)
        self.rng = np.random.default_rng(job.runtime.seed)
        self.app = self.scene = None
        self._app_exit_code = 1
        self._tensor_stream = None
        try:
            self._build(resources)
        except BaseException:
            self.close()
            raise

    def _build(self, resources):
        self.app = open_process_app(self.device, self._exit_kit)
        import warp as wp

        wp.init()
        self._torch_stream = torch.cuda.current_stream(self.device)
        if self._torch_stream != torch.cuda.default_stream(self.device):
            raise RuntimeError("Jump relay requires the ordered Torch default stream")
        self._tensor_stream = wp.stream_from_torch(self._torch_stream)
        self._build_scene(resources)

    def _exit_kit(self):
        # The existing Jump worker must finish the receipt/notification before
        # Kit's fast shutdown exits the process (same lifecycle as IsaacJump).
        if self.app is not None:
            self.app.close(exit_code=self._app_exit_code)
            self.app = None

    @_on_tensor_stream
    def _build_scene(self, resources):
        from native_stand.artifacts.io import write_json

        from .jump_build import build
        from .jump_isaac_scene import IsaacScene

        refs = self.job.assets["jump_bindings"]
        description, spring, mechanics, fit = (
            read_json(refs[k]["path"])
            for k in ("description", "spring_geometry", "mechanics", "V4")
        )
        springs = spring["springs"]
        self.pose = ClosedChain(description, springs).solve(0.28)
        self.scene = IsaacScene(
            self.job,
            description,
            springs,
            mechanics["mechanics"],
            fit,
            self.pose,
            measure_guides=True,
            relay_readback=self.tuck_enabled,
            relay_fast_tick=self.fast_tick is not None,
            relay_light_motion_readback=self.fast_tick == {"version": "batched_relay_tick_v2"},
            measure_whole_height=self.whole_enabled,
        )
        self.form_joint_cols = torch.tensor(
            [self.scene.all_ids.index(self.scene.ids[k]) for k in LEGS],
            device=self.device,
            dtype=torch.long,
        )
        if self.height_enabled:
            self.launch_channels = torch.tensor(LEGS, device=self.device)
        self.scene.reset_measurement = self.measurement
        self.board = build(self.output / "jump_abi4.so", measurement=self.measurement)
        self.drive = RelayDrive(
            fit,
            self.board,
            self.output / "cuda_firmware",
            self.num_envs,
            self.device,
            self.job.control.effort_limits_nm,
            track_hp10=not self.tuck_enabled,
            varied=self.history_teacher,
        )
        v = self.drive
        self.motion = self.motion.to(self.device).eval().requires_grad_(False)
        self.height = v.last_q.new_full((self.num_envs,), relay.HEIGHT)
        self.actor_history = relay_history.History(self.height) if self.history_teacher else None
        self.leg_center = self.decoder.center.centers(self.height)
        if self.tuck_enabled:
            self.motion_center = relay.jump_reference(
                self.leg_center, torch.zeros_like(self.height)
            )
            self.motion_scale = self.height.new_tensor(
                [self.decoder.leg_scale, self.decoder.leg_scale, self.decoder.wheel_scale] * 2
            )
        self.action_scale, self.action_cap = relay.jump_action_bounds(self.height)
        self.anchor = v.adopted.clone()
        self.command = v.last_q.new_zeros((self.num_envs, 3))
        self.command[:, 2] = self.height
        self.command_v = self.height.new_zeros(self.num_envs)
        self.reference_q = v.last_q.new_zeros(v.last_q.shape)
        self.control_fault = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.gravity = v.last_q.new_tensor([0.0, 0.0, -1.0]).expand(self.num_envs, -1)
        self.heading_default = v.last_q.new_tensor([0.0, 1.0]).expand(self.num_envs, -1)
        self.entry_heading = self.heading_default.clone()
        self.observation_noise = 0.0
        self.turning = False
        # Stage-A physical perturbations are written and read back once per
        # synchronized cohort, never on a handover or the 1ms path.
        self.scene_requests = tuple({"drop_m": 0.0} for _ in range(self.num_envs))
        self.last = {}
        self.substeps = 0
        self._begin(nominal=True)
        self._app_exit_code = 0
        write_json(
            self.output / "construction.json",
            dict(
                resource=resources,
                physical=self.scene.physical_contract,
                readback=self.scene.collision_readback,
                construction_engine_ticks=self.scene.actual_ticks,
                captures_valid_motor_effort=True,
                no_contact_or_inverse_in_policy_routing=True,
                nominal_pose_m=self.pose.root_support_height_m,
                jump_leg_center_rad=self.leg_center[0].cpu().tolist(),
                actor_width=self.job.model.actor_input,
                critic_width=self.job.model.critic_input,
                state_restore="fresh physical cohort",
                training_start=self.job.assets.get("jump_relay_start", "fresh_motion"),
                fast_tick=self.fast_tick,
                **(
                    {"whole_height_geometry": self.scene.whole_height.coverage}
                    if self.whole_enabled
                    else {}
                ),
            ),
        )

    def _binding_packet(self):
        r = self.scene.robot.data
        if self.fast_tick is not None:
            ids = self.scene.device_joint_ids
            return tensor(r.joint_pos).index_select(1, ids), tensor(r.joint_vel).index_select(
                1, ids
            )
        q = tensor(r.joint_pos)[:, self.scene.ids]
        dq = tensor(r.joint_vel)[:, self.scene.ids]
        return q, dq

    def _remember_fault_inputs(self, **fields):
        trace = self._nonfinite_trace
        if trace is not None:
            trace.remember(self.scene.actual_ticks, self.drive.tick, fields)

    def _sample_dr(self, nominal):
        n = self.num_envs
        r = self.rng
        stage = self.course.level
        self.sample_level = stage
        if getattr(self, "robust_enabled", False):
            return self._sample_robust_dr(nominal)
        hard = stage == self.course.hard_level
        whole = getattr(self, "whole_enabled", False)
        s0, s1 = relay.WHOLE_SPRING_RANGES[stage] if whole else (0.7, 1.3) if hard else (0.85, 1.15)
        scale = np.ones(n) if nominal else r.uniform(s0, s1, n)
        if nominal:
            speed = np.zeros(n)
            matrices = np.zeros((n, 13))
            matrices[:, [0, 1, 2, 3, 4, 5, 6, 7, 8]] = [
                1.0,
                0.5,
                0.0,
                0.0,
                0.0,
                5.0,
                7.0,
                11.0,
                20.0,
            ]
        else:
            speed = self.course.commands(r, n)
            rows = [
                draw(1.0 if hard else 0.25, r)
                if hard or (whole and stage == 1)
                else dict(
                    root_mass_scale=r.uniform(0.97, 1.03),
                    root_inertia_scale=1.0,
                    root_COM_m=r.uniform(-0.002, 0.002, 3),
                    friction=r.uniform(0.5, 0.65),
                    encoder_bias_rad=np.zeros(4),
                    target_delay_ms=r.integers(4, 8),
                    Actor_age_ms=r.choice([10, 20], p=[0.2, 0.8]),
                    wheel_delay_ms=np.array([7, 11]) + r.integers(-1, 2, 2),
                )
                for _ in range(n)
            ]
            self.scene.physics.reset(self.drive.ids, rows, host_ids=range(n))
            if getattr(self, "_frame_bank", None) is not None:
                self._cohort_dr = tuple(rows)
            matrices = np.asarray(
                [
                    [
                        d["root_mass_scale"],
                        d["friction"],
                        *d["root_COM_m"],
                        d["target_delay_ms"],
                        *d["wheel_delay_ms"],
                        d["Actor_age_ms"],
                        *d["encoder_bias_rad"],
                    ]
                    for d in rows
                ]
            )
        m = self.drive.last_q.new_tensor(matrices)
        v = self.drive
        if getattr(self, "history_teacher", False):
            dr = (
                relay.WHOLE_DR
                if whole
                else relay.HEIGHT_DR
                if self.height_enabled
                else relay.TEACHER_DR
            )
            perturb, self.observation_noise, yaw = dr[stage]
            if nominal or not perturb:
                v.drive_variation.fill_(1.0)
            else:
                v.drive_variation.copy_(m.new_tensor(r.uniform(1 - perturb, 1 + perturb, (n, 3))))
            self.turning = not nominal and yaw > 0
            if self.turning:
                self.command[:, 1].copy_(m.new_tensor(r.uniform(-yaw, yaw, n)))
            else:
                self.command[:, 1].zero_()
        v.target_delay.copy_(m[:, 5].long())
        v.wheel_delay.copy_(m[:, 6:8].long())
        v.packet_age.copy_(m[:, 8].long())
        v.bias.copy_(m[:, 9:13])
        self.dr = m
        self.command_v.copy_(self.command_v.new_tensor(speed))
        self.speed_band = (self.command_v * 1.5).long().clamp_max(2)
        return self.command_v.new_tensor(scale)[:, None]

    def _sample_robust_dr(self, nominal):
        n = self.num_envs
        v = self.drive
        if nominal:
            m = np.broadcast_to([1, 0.5, 0, 0, 0, 5, 7, 11, 20, 0, 0, 0, 0], (n, 13)).copy()
            speed = yaw = np.zeros(n)
            spring = np.ones(n)
        else:
            speed, _, ages, spring, mass, friction, yaw = relay_robust.sample_cohort(
                self.rng, n, self.sample_level, targeted=getattr(self, "hardening_enabled", False)
            )
            zero_com = np.zeros(3)
            rows = tuple(
                dict(
                    body_mass_inertia_scale=scale,
                    root_mass_scale=1,
                    root_inertia_scale=1,
                    root_COM_m=zero_com,
                    friction=mu,
                )
                for scale, mu in zip(mass, friction, strict=True)
            )
            self.scene.physics.reset(v.ids, rows, host_ids=range(n))
            self._cohort_dr = rows
            m = np.zeros((n, 13))
            m[:, 0], m[:, 1], m[:, 8] = mass, friction, ages
            m[:, 5:8] = (5, 7, 11)
        self.dr = v.last_q.new_tensor(m)
        # Actor packet age is the only randomized timing here; V4 and both
        # transport stages retain their existing clocks across both handoffs.
        v.target_delay.fill_(5)
        v.wheel_delay.copy_(self.dr[:, 6:8].long())
        v.packet_age.copy_(self.dr[:, 8].long())
        v.bias.zero_()
        v.drive_variation.fill_(1)
        self.command[:, 1].copy_(self.command_v.new_tensor(yaw))
        self.command_v.copy_(self.command_v.new_tensor(speed))
        self.speed_band = (self.command_v * 1.5).long().clamp_max(2)
        self.turning = not nominal and self.sample_level > 0
        return self.command_v.new_tensor(spring)[:, None]

    def _begin(self, *, nominal=False):
        v = self.drive
        scale = self._sample_dr(nominal)
        self.scene.reset(v.ids, self.scene_requests, self.pose)
        q, dq = self._binding_packet()
        v.fresh_episode(q, dq, scale)
        self._reset_rollout()
        self.sample = self.scene.measured()

    def _reset_rollout(self):
        v = self.drive
        self.episode_start = v.tick
        self.phase_ms = 0
        self.mode = "approach"
        high = getattr(self, "height_enabled", False)
        if getattr(self, "robust_enabled", False):
            progress = (
                relay_robust.HardeningProgress
                if getattr(self, "hardening_enabled", False)
                else relay_robust.RobustProgress
            )
            self.air = progress(self.command_v, self.sample_level, self.job.ppo.gamma)
            self.measure_return_flight = False
            self._fresh_course_counts = None
            self.guard_extrema = self.command_v.new_tensor([0.0, 0.0, -torch.inf, 0.0])
        elif getattr(self, "whole_enabled", False):
            self.air = relay_height.WholeHeightProgress(self.command_v)
            self.measure_return_flight = False
        else:
            self.air = relay.AirProgress(
                self.command_v,
                tuck_course=getattr(self, "tuck_enabled", False),
                extended_tuck=getattr(self, "extended_tuck", False),
                teacher=getattr(self, "history_teacher", False),
                high=high,
            )
        self.catch = relay.Catch(self.command_v)
        if high:
            self.launch = relay_height.LaunchProgress(self.command_v)
            self.catch_window_ms = self.catch_ms
        self.episode_return = torch.zeros_like(self.command_v)
        self.live = torch.ones_like(self.control_fault)
        self.eligible = self.live.clone()
        self.plant_fault = self.control_fault.clone().zero_()
        self.failed = self.plant_fault.clone()
        self.control_fault.zero_()
        if self._nonfinite_trace is not None:
            self._nonfinite_trace.clear()
        self.command[:, 0].zero_()
        self.anchor.copy_(v.adopted)
        self.sensor = None
        self.obs = None
        history = getattr(self, "actor_history", None)
        if history is not None:
            history.clear()
            self.entry_heading.copy_(self.heading_default)

    def _remember_motion_frame(self, approach_ms):
        history = getattr(self, "actor_history", None)
        bank = getattr(self, "_frame_bank", None)
        self._start_frame = MotionStartFrame(
            level=self.sample_level,
            approach_ms=approach_ms,
            plant=self.scene.capture_relay_frame(),
            drive=self.drive.capture_approach_frame(),
            failed=self.failed.clone(),
            plant_fault=self.plant_fault.clone(),
            observation_history=None if history is None else history.snapshot(),
            cohort=(
                self._cohort_dr,
                self.dr.clone(),
                self.command_v.clone(),
                self.command[:, 1:].clone(),
            )
            if bank is not None
            else None,
        )
        self._start_frame_uses = 0
        if bank is not None:
            bank.append(self._start_frame)
            self._loaded_cohort = self._start_frame

    def _replay_motion_frame(self, frame):
        # Same row order and unchanged mass, friction, command and DR.
        v = self.drive
        with self.measurement.section("jump_relay_restore_motion_frame"):
            if frame.cohort is not None:
                rows, dr, speed, yaw_and_height = frame.cohort
                if self._loaded_cohort is not frame:
                    with self.measurement.section("jump_relay_bank_dr_restore"):
                        self.scene.physics.reset(v.ids, rows, host_ids=range(self.num_envs))
                    self._loaded_cohort = frame
                self.dr = dr
                self.command_v.copy_(speed)
                self.speed_band = (self.command_v * 1.5).long().clamp_max(2)
                self.command[:, 1:].copy_(yaw_and_height)
            self.scene.reset_to_relay_frame(v.ids, frame.plant)
            v.load_state_dict(frame.drive)
            self._reset_rollout()
            if frame.observation_history is not None:
                self.actor_history.restore(frame.observation_history)
            self.failed.copy_(frame.failed)
            self.plant_fault.copy_(frame.plant_fault)
            self.sample = self.scene.measured()
        self.command[:, 0].copy_(self.command_v)
        v.jump_owned = False
        v.command = self.command
        with self.measurement.section("jump_relay_motion_approach"):
            # Forward/reset does not establish real contact. Let PhysX solve
            # the last Motion interval before reading support or routing Jump.
            self._interval(self._motion_target(), frame.approach_ms - relay.POLICY_MS)
        self.approach_ms = relay.POLICY_MS
        self._start_frame_uses += 1

    def _continue_motion(self, frame):
        v = self.drive
        rows = (~self._catch_success).nonzero(as_tuple=True)[0]
        self._rolling_reset_rows = len(rows)
        self._reset_rollout()
        if len(rows):
            with self.measurement.section("jump_relay_rolling_partial_reset"):
                self.scene.reset_to_relay_frame(rows, frame.plant, partial=True)
                v.restore_approach_rows(frame.drive, rows)
                self.failed.index_copy_(0, rows, frame.failed.index_select(0, rows))
                self.plant_fault.index_copy_(0, rows, frame.plant_fault.index_select(0, rows))
                self.sample = self.scene.measured()
        self.command[:, 0].copy_(self.command_v)
        v.jump_owned = False
        v.command = self.command
        with self.measurement.section("jump_relay_motion_approach"):
            self._interval(self._motion_target(), 0)
        self.approach_ms = relay.POLICY_MS
        self._start_frame_uses += 1

    def _approach_motion(self):
        self._begin()
        lo, hi = self.approach_range
        high_window = self.start_rule.get("high_speed_approach_ms")
        if high_window is not None:
            lo, hi = high_window
        elif getattr(self, "tuck_enabled", False) and self.sample_level:
            lo += self.course.approach_extra_ms
            hi += self.course.approach_extra_ms
        slots = self.rng.integers(lo // relay.POLICY_MS, hi // relay.POLICY_MS + 1)
        self.approach_ms = approach_ms = int(slots) * relay.POLICY_MS
        self.drive.jump_owned = False
        self.drive.command = self.command
        with self.measurement.section("jump_relay_motion_approach"):
            for ms in range(0, approach_ms, relay.POLICY_MS):
                self.command[:, 0].copy_(self.command_v * min(1.0, ms / 250.0))
                if self.max_approach_reuses and ms == approach_ms - relay.POLICY_MS:
                    self._remember_motion_frame(approach_ms)
                self._interval(self._motion_target(), ms)

    def _motion_obs(self):
        if self.sensor is not None and self.sensor[0] == self.drive.tick:
            return self.sensor[1:]
        m = self.sample
        v = self.drive
        q, dq = self._binding_packet()
        tuck = getattr(self, "tuck_enabled", False)
        frame = encode_frame(
            m["omega"],
            m["gravity"] if tuck else self.scene.inverse(m["root"][:, 3:7], self.gravity),
            q,
            dq,
            v.adopted[:, [0, 1, 3, 4]],
            v.adopted[:, [2, 5]],
            self.reference_q,
            finite_fault_mask=self.control_fault if tuck else None,
        )
        self._remember_fault_inputs(motion_encoded_frame=frame)
        true = frame[:, :16]
        sensed = v.report(true, q, dq)[:, :22]
        noise = getattr(self, "observation_noise", 0.0)
        if noise:
            sensed[:, :16].add_(torch.randn_like(sensed[:, :16]).clamp(-3.0, 3.0) * noise)
        history = getattr(self, "actor_history", None)
        if history is not None:
            history.push(sensed, v.tick)
        obs = torch.cat((sensed, encode_task(self.command)), -1)
        self.sensor = (v.tick, obs, true)
        return obs, true

    def _heading(self, sample):
        if not self.turning:
            return self.heading_default
        quat = sample["root"][:, 3:7]
        # CAD forward is local -Z, which is +Y in the nominal world stance.
        xy = -2 * torch.stack(
            (
                quat[:, 0] * quat[:, 2] + quat[:, 1] * quat[:, 3],
                quat[:, 1] * quat[:, 2] - quat[:, 0] * quat[:, 3],
            ),
            -1,
        )
        return torch.nn.functional.normalize(xy, dim=-1, eps=1e-6)

    def _speed(self, sample, *, trajectory_ms=None):
        velocity = sample["COMv"]
        if trajectory_ms is not None and getattr(self, "robust_enabled", False):
            return relay_robust.project_velocity(velocity, self.air.target_heading(trajectory_ms))
        if not getattr(self, "turning", False):
            return velocity[:, 1], None
        axis = self._heading(sample)
        forward = (velocity[:, :2] * axis).sum(-1)
        side = velocity[:, 0] * axis[:, 1] - velocity[:, 1] * axis[:, 0]
        return forward, side

    def _motion_target(self, *, return_mean=False):
        obs, _ = self._motion_obs()
        raw = self.motion.mean(obs)
        if self.tuck_enabled:
            self._remember_fault_inputs(motion_observation=obs, motion_raw_mean=raw)
            self.control_fault |= ~torch.isfinite(raw).all(-1)
            target = self.motion_center + self.motion_scale * raw.clamp(-1.0, 1.0)
        else:
            target = self.decoder.decode(raw, self.height)["requested_target"]
        return (target, raw) if return_mean else target

    def _physics(self, elapsed_ms, *, jumping=False, catching=False):
        scene, v = self.scene, self.drive
        high = getattr(self, "height_enabled", False)
        whole = getattr(self, "whole_enabled", False)
        first_flight_readback = whole and (jumping or (catching and self.measure_return_flight))
        q, dq = self._binding_packet()
        self._remember_fault_inputs(physx_joint_position_rad=q, physx_joint_velocity_rad_s=dq)
        a = self.sample
        if v.tick % 5 == 0 and "gravity" not in a:
            a = {**a, "gravity": scene.inverse(a["root"][:, 3:7], self.gravity)}
        with self.measurement.section("jump_relay_v4", synchronize=False):
            motor, net, equivalent = v.step_relay(q, dq, a)
        with self.measurement.section("jump_relay_PhysX", synchronize=False):
            # Mechanical/numeric violations mask future commands for those
            # isolated rows. Scoring contacts never change policy ownership.
            valid_actuation = ~(self.plant_fault | self.control_fault | v.fault | ~v.pd_ok)[:, None]
            with self.measurement.section("jump_relay_PhysX_advance", synchronize=False):
                scene.apply_effort(
                    torch.where(valid_actuation, motor, 0.0),
                    torch.where(valid_actuation, net + equivalent, 0.0),
                )
            with self.measurement.section("jump_relay_device_readback", synchronize=False):
                if self.fast_tick is not None and not jumping:
                    m = scene.measured(
                        motion_phase="catch" if catching else "approach",
                        pd_length=v.tick % 5 == 0,
                        **({"whole_height": True} if first_flight_readback else {}),
                    )
                else:
                    m = scene.measured(**({"whole_height": True} if first_flight_readback else {}))
                self.sample = m
        if whole and (jumping or catching):
            fields = dict(
                physx_root_state=m["root"],
                physx_COM_velocity_m_s=m["COMv"],
                physx_support_force_N=m["support_force_N"][:, None],
            )
            if first_flight_readback:
                fields.update(
                    physx_whole_clearance_m=m["whole_clearance"][:, None],
                    physx_COM_position_m=m["COM"],
                )
            self._remember_fault_inputs(**fields)
        else:
            self._remember_fault_inputs(physx_root_state=m["root"])
        self.substeps += 1
        self.measurement.count("jump_actual_engine_ticks", self.num_envs)
        closure = m["closure"].amax(-1)
        wheel_bottom = m["clearance"].amin(-1)
        numeric = (closure > PHYSICAL_CONTRACT["maximum_closure_residual_m"]) | (
            wheel_bottom < -PHYSICAL_CONTRACT["maximum_wheel_penetration_m"]
        )
        numeric |= ((m["spring"] < 0.15499) | (m["spring"] > 0.21501)).any(-1)
        if getattr(self, "robust_enabled", False):
            self._remember_fault_inputs(
                physx_closure_m=m["closure"],
                physx_main_wheel_clearance_m=m["clearance"],
                physx_spring_length_m=m["spring"],
                physx_main_wheel_normal_N=m["normal"],
            )
            self.control_fault |= (
                ~m["closure"].isfinite().all(-1)
                | ~m["clearance"].isfinite().all(-1)
                | ~m["spring"].isfinite().all(-1)
                | ~m["normal"].isfinite().all(-1)
            )
            extrema = torch.stack(
                (closure.amax(), -wheel_bottom.amin(), -m["spring"].amin(), m["spring"].amax())
            )
            torch.maximum(self.guard_extrema, extrema, out=self.guard_extrema)
        numeric |= ~v.pd_ok | v.fault
        self.control_fault |= ~torch.isfinite(m["root"]).all(-1) | ~torch.isfinite(q).all(-1)
        if first_flight_readback:
            self.control_fault |= ~torch.isfinite(m["whole_clearance"]) | ~torch.isfinite(
                m["COM"]
            ).all(-1)
        if whole and (jumping or catching):
            self.control_fault |= ~torch.isfinite(m["COMv"]).all(-1) | ~torch.isfinite(
                m["support_force_N"]
            )
        self.plant_fault |= numeric
        contact_failure = m["restricted"]  # only scoring/termination, never a switch signal
        if jumping:
            observed = self.live & ~self.failed & ~self.control_fault
        elif catching and whole:
            # Retain the first impact sample if its contact disqualifies the row.
            valid = self.eligible & ~self.failed & ~self.control_fault & ~numeric
        self.failed |= contact_failure | numeric
        reward = None
        targeted = getattr(self, "hardening_enabled", False)
        if jumping:
            forward, lateral = self._speed(m, trajectory_ms=elapsed_ms)
            extras = (
                {"launch": self.launch}
                if whole
                else {"travel": (m["root"][:, :2] * self.entry_heading).sum(-1)}
                if getattr(self, "turning", False)
                else {}
            )
            if targeted:
                extras["lateral"] = lateral
            reward = self.air.tick(
                m,
                elapsed_ms,
                self.jump_ms,
                observed & ~numeric if whole else observed & ~self.failed,
                forward,
                self.command_v,
                leg_q=m["joint"][:, 0].index_select(1, self.form_joint_cols),
                observed=observed,
                **extras,
            )
            if high:
                self.launch.tick(
                    a,
                    m,
                    observed & ~self.failed & ~self.air.taken,
                    motor.index_select(1, self.launch_channels),
                    dq.index_select(1, self.launch_channels),
                )
        elif catching:
            forward, lateral = self._speed(m, trajectory_ms=self.jump_ms + elapsed_ms)
            if first_flight_readback:
                self.air.return_flight(
                    m,
                    self.jump_ms + elapsed_ms,
                    valid,
                    forward,
                    m["joint"][:, 0].index_select(1, self.form_joint_cols),
                    **({"lateral": lateral} if targeted else {}),
                )
            else:
                self.air.track_landing(
                    m, self.jump_ms + elapsed_ms, valid if whole else self.eligible & ~self.failed
                )
            if high:
                self.catch.tick(
                    m,
                    elapsed_ms,
                    forward,
                    self.command_v,
                    lateral,
                    self.eligible & ~self.failed & self.air.landed,
                )
            else:
                self.catch.tick(
                    m, elapsed_ms, self.catch_ms, forward, self.command_v, lateral=lateral
                )
        return reward

    def _interval(self, target, ms, *, jumping=False, catching=False):
        if getattr(self, "tuck_enabled", False):
            self._remember_fault_inputs(submitted_physical_target=target)
            self.drive.submit(target, fault_mask=self.control_fault)
        else:
            self.drive.submit(target)
        out = self.command_v.new_zeros(self.num_envs) if jumping else None
        for i in range(relay.POLICY_MS):
            earned = self._physics(ms + i + 1, jumping=jumping, catching=catching)
            if out is not None:
                out.add_(earned)
        trace = self._nonfinite_trace
        if bool(self.control_fault.any()):
            if trace is not None:
                raise trace.error(
                    self.control_fault,
                    phase=self.mode,
                    interval_start_ms=ms,
                    detection_physics_tick=self.scene.actual_ticks,
                    detection_control_tick=self.drive.tick,
                    course_level=self.sample_level,
                    approach_replayed=self.approach_replayed,
                )
            raise RuntimeError("Jump relay got a nonfinite plant state")
        if trace is not None:
            trace.clear()
        return out

    @_on_tensor_stream
    @torch.inference_mode()
    def prepare_rollout(self):
        """Keep reset and approach on the same inference boundary as the driven slot.

        SDK and derivative readbacks cached by the previous rollout can be
        inference tensors. A reset at the same tick must be able to write them.
        """
        bank = getattr(self, "_frame_bank", None)
        if bank is not None:
            frame = bank.choose(self.course.level)
            self._start_frame = frame
            self.approach_replayed = frame is not None
            self._start_frame_uses = bank.used - 1 if self.approach_replayed else 0
        else:
            frame = self._start_frame
            self.approach_replayed = (
                frame is not None
                and frame.level == self.course.level
                and self._start_frame_uses < self.max_approach_reuses
            )
        if self.approach_replayed:
            if self.rolling_start:
                if self._catch_success is None:
                    raise RuntimeError(
                        "Jump relay rolling start needs the previous terminal result"
                    )
                self._continue_motion(frame)
            else:
                self._replay_motion_frame(frame)
        else:
            self._approach_motion()
        whole = getattr(self, "whole_enabled", False)
        if self.fast_tick is not None or whole:
            self.sample = self.scene.measured(**({"whole_height": True} if whole else {}))
        self.command[:, 0].copy_(self.command_v)
        self.sensor = None
        self.eligible &= ~self.failed
        self.live &= self.eligible
        if not bool(self.live.any()):
            raise RuntimeError("No physical Jump cohort after frozen Motion approach")
        observe = self.air.observe_entry if whole else self.air.observe_form
        observe(
            self.sample,
            self.sample["joint"][:, 0].index_select(1, self.form_joint_cols),
            self.eligible,
        )
        self.air.supported.copy_((self.sample["normal"] > 2.0).all(-1) & self.eligible)
        if getattr(self, "height_enabled", False):
            self.launch.start(self.sample)
            self.catch = relay_height.DualCatch(
                self.command_v,
                self.job.assets["jump_relay"],
                reused=self.approach_replayed,
                force_full=whole and self.course.force_full_catch,
            )
            self.catch_window_ms = self.catch.selected.end_ms
        self.mode = "jump"
        self.drive.jump_owned = True
        self.anchor.copy_(self.drive.adopted)  # no read/write/reset of any queue
        self.jump_reference = relay.jump_reference(self.leg_center, self.command_v)
        if getattr(self, "robust_enabled", False):
            self.air.start(self.sample, self.command[:, 1], self.scene.physics.mass.sum(-1))
            self.trigger_speed = self._speed(self.sample, trajectory_ms=0)[0]
        else:
            self.trigger_speed = self._speed(self.sample)[0].clone()
        if getattr(self, "history_teacher", False):
            self.entry_heading.copy_(self._heading(self.sample))
        self.obs = None

    def _motion_return(self):
        self.mode = "motion_return"
        self.drive.jump_owned = False
        self.anchor.copy_(self.drive.adopted)
        at_switch = self.sample
        self.catch_executed_ms = 0
        horizon = getattr(self, "catch_window_ms", self.catch_ms)
        whole = getattr(self, "whole_enabled", False)
        with self.measurement.section("jump_relay_motion_catch"):
            for ms in range(0, horizon, 10):
                if ms % CATCH_CHECK_MS == 0:
                    valid = self.eligible & ~self.failed
                    if whole:
                        flying = valid & self.air.pending_flight()
                        promising = (valid & self.air.taken) | flying
                        live, self.measure_return_flight = torch.stack(
                            (promising.any(), flying.any())
                        ).tolist()
                    else:
                        live = bool((valid & self.air.taken).any())
                    if not live:
                        # Never skip a live candidate's window or its first flight.
                        break
                target = relay.blend_target(self.anchor, self._motion_target(), ms)
                self._interval(target, ms, catching=True)
                self.catch_executed_ms = ms + 10
        valid = self.eligible & ~self.failed & (self.catch_executed_ms == horizon)
        if self.fast_tick is not None:
            # Terminal Critic observations still use the full schema.
            self.sample = self.scene.measured()
        return at_switch, self.catch.success(self.air, valid)

    def _record_outcomes(self, handoff, success):
        air = self.air
        whole = getattr(self, "whole_enabled", False)
        robust = getattr(self, "robust_enabled", False)
        entered = self.eligible
        took_off, landed = air.taken & entered, air.landed & entered
        failed_outcome = entered & ~success
        failed_return = self.episode_return
        entry_error = (self.trigger_speed - self.command_v).abs()
        high_speed = entered & (self.command_v >= 1.8)
        form_measured = entered & (air.form_ticks > 0)
        full_jump = (
            air.form_ticks >= self.jump_ms - relay.BLEND_MS
            if whole
            else air.form_ticks == self.jump_ms + 1
        )
        symmetric, level, form_quality = air.form_quality()
        quality_caught = success & symmetric & level & full_jump
        virtual = took_off & (air.span >= 0.10)
        marks = dict(
            attempted=torch.ones_like(entered),
            eligible=entered,
            took_off=took_off,
            fast=took_off & (air.takeoff_ms <= relay.QUICK_MS),
            caught=success,
            virtual_clear=virtual,
            plant_fault=self.plant_fault,
            landed=landed,
            fell_or_faulted=self.failed,
            entry_near_command=entered & (entry_error <= 0.30),
            failed_positive_return=failed_outcome & (failed_return > 0.0),
            symmetric_takeoff=took_off & symmetric & full_jump,
            level_takeoff=took_off & level & full_jump,
            quality_caught=quality_caught,
            quality_virtual_clear=quality_caught & virtual,
        )
        roll_rms, pitch_rms = air.level_rms().unbind(-1)
        stats = dict(
            actual_entry_forward_m_s=(self.trigger_speed, entered),
            entry_speed_abs_error_m_s=(entry_error, entered),
            high_speed_command_m_s=(self.command_v, high_speed),
            high_speed_actual_entry_m_s=(self.trigger_speed, high_speed),
            actual_takeoff_forward_m_s=(air.takeoff_speed, took_off),
            takeoff_ms=(air.takeoff_ms.float(), took_off),
            COM_rise_m=(air.rise, took_off),
            wheel_clearance_m=(air.wheel, took_off),
            caught_COM_rise_m=(air.rise, success),
            caught_wheel_clearance_m=(air.wheel, success),
            virtual_5cm_span_m=(air.span, took_off),
            impact_N=(air.land_peak, landed),
            handoff_wheel_clearance_m=(handoff["clearance"].amax(-1), took_off),
            handoff_tilt_rad=(handoff["tilt"].abs().amax(-1), took_off),
            handoff_shorter_leg_m=(handoff["length"].amin(-1), took_off),
            handoff_longer_leg_m=(handoff["length"].amax(-1), took_off),
            handoff_vertical_speed_m_s=(handoff["COMv"][:, 2], took_off),
            handoff_pose_error=(relay.landing_pose_error(handoff), took_off),
            failed_return=(failed_return, failed_outcome),
            caught_return=(self.episode_return, success),
            process_cost=(air.process_cost, entered),
            jump_roll_rms_rad=(roll_rms, form_measured),
            jump_pitch_rms_rad=(pitch_rms, form_measured),
            catch_form_quality=(form_quality, success),
            **{
                key: (peak, form_measured)
                for key, peak in zip(relay.FORM_PEAK_FIELDS, air.form_peak.unbind(-1), strict=True)
            },
        )
        tuck = getattr(self, "tuck_enabled", False)
        if tuck:
            high_cmd = self.command_v >= 1.8
            tuck_reached = took_off & air.tuck_ready
            marks.update(
                tuck_milestone=tuck_reached,
                caught_tuck=success & tuck_reached,
                high_command_attempted=high_cmd,
                high_actual_entry=entered
                & high_cmd
                & (entry_error <= 0.30)
                & (self.trigger_speed >= 1.65),
                quality_virtual_clear=quality_caught & virtual & tuck_reached,
            )
            stats.update(
                tuck_score=(air.tuck, took_off),
                caught_clearance_span_m=(air.span, success),
            )
            window = "tuck_window" if air.extended_tuck else "ascent"
            stats[f"{window}_min_main_to_guide_gap_m"] = (air.guide_gap_min, air.tuck_measured)
            stats[f"{window}_min_longer_leg_m"] = (air.longer_leg_min, air.tuck_measured)
            stats[f"caught_{window}_main_to_guide_gap_m"] = (
                air.guide_gap_min,
                success & air.tuck_measured,
            )
            if air.extended_tuck:
                in_band = entered & (self.trigger_speed >= 1.8) & (self.trigger_speed <= 2.0)
                stats.update(
                    aligned_clearance_m=(air.aligned_clearance, took_off),
                    caught_aligned_clearance_m=(air.aligned_clearance, success),
                    high_speed_entry_in_1p8_to_2p0=(in_band.to(self.trigger_speed.dtype), high_cmd),
                    high_speed_entry_shortfall_m_s=(
                        (1.8 - self.trigger_speed).clamp_min(0),
                        high_speed,
                    ),
                )
        high = getattr(self, "height_enabled", False)
        if high:
            anchor = self.command_v == self.speed_band.to(self.command_v)
            caught_tall = quality_caught & tuck_reached & (air.rise >= self.course.target_m)
            full_window = self.catch.full is not None
            paired = (
                not robust and full_window and self.catch_executed_ms >= self.catch.short.end_ms
            )
            high_caught = full_window & success & (air.rise >= relay_height.HIGH_JUMP_M)
            shadow = paired & self.catch.short.passed
            marks.update(
                height_anchor_attempted=anchor,
                height_anchor_caught=anchor & success,
                height_anchor_quality_caught=anchor & quality_caught,
                height_anchor_caught_tuck_at_target=anchor & caught_tall,
                height_anchor_plant_fault=anchor & self.plant_fault,
                height_anchor_expected_entry=anchor & entered & (entry_error <= 0.30),
                high_jump_full_caught=high_caught,
                high_jump_short_missed=high_caught & ~shadow & paired,
                short_shadow_caught=shadow,
                short_shadow_false_positive=shadow & ~success,
            )
            exact_high_speed = self.command_v == 2.0
            compression = self.launch.spring_compression()
            stats.update(
                motion_stable_onset_ms=(
                    self.catch.ready_since.float(),
                    success & (self.catch.ready_since > 0),
                ),
                takeoff_up_m_s=(air.departure_vz, took_off),
                speed_2mps_spring_compression_m=(compression.mean(-1), took_off & exact_high_speed),
                speed_2mps_supported_positive_work_J=(
                    self.launch.supported_work.sum(-1),
                    took_off & exact_high_speed,
                ),
                speed_2mps_fresh_extension_work_J=(
                    self.launch.work.sum(-1),
                    took_off & exact_high_speed,
                ),
                speed_2mps_first_touchdown_ms=(
                    air.first_land_ms.float(),
                    landed & exact_high_speed,
                ),
            )
        if whole:
            del stats["virtual_5cm_span_m"], stats["caught_clearance_span_m"]
            del stats["aligned_clearance_m"], stats["caught_aligned_clearance_m"]
            marks.update(
                height_anchor_caught_dual_height=(
                    anchor
                    & quality_caught
                    & (air.rise >= self.course.target_m)
                    & (air.whole >= self.course.clearance_target_m)
                ),
                short_shadow_paired=torch.full_like(entered, paired),
                moving_command_attempted=self.command_v >= 1.0,
            )
            impact_BW = air.land_peak / (9.81 * self.scene.physics.mass.sum(-1))
            stats.update(
                whole_clearance_m=(air.whole, took_off),
                caught_whole_clearance_m=(air.whole, success),
                impact_peak_BW=(impact_BW, landed),
                supported_launch_lead_reward=(air.lead_paid, took_off),
                **{
                    "entry_blend_" + key: (peak, entered)
                    for key, peak in zip(
                        relay.FORM_PEAK_FIELDS, air.entry_peak.unbind(-1), strict=True
                    )
                },
            )
        scope, summary = relay.summarise_outcomes(
            self.speed_band, marks, stats, tuck_course=tuck, height_course=high, whole=whole
        )
        if high:
            counts = summary["counts"]
            denom = counts["high_jump_full_caught"]
            summary["rates"]["high_jump_short_missed_rate"] = (
                counts["high_jump_short_missed"] / denom if denom and not robust else None
            )
            summary.update(
                height_target_m=self.course.target_m,
                catch_window=(
                    "reused_full_1200"
                    if full_window and self.approach_replayed
                    else "full_1200"
                    if full_window
                    else "reused_750"
                ),
                short_shadow_measured=paired,
            )
        if whole:
            summary.update(
                whole_clearance_target_m=self.course.clearance_target_m,
                short_window_guard_active=self.course.force_full_catch,
                form_blend_ms=relay.BLEND_MS,
            )
        self.last = dict(
            **summary,
            approach_ms=self.approach_ms,
            jump_ms=self.jump_ms,
            catch_ms=getattr(self, "catch_window_ms", self.catch_ms),
            catch_executed_ms=self.catch_executed_ms,
            catch_early_stop=self.catch_executed_ms
            < getattr(self, "catch_window_ms", self.catch_ms),
            normal_outcomes=True,
            stage_used=self.sample_level,
        )
        if tuck:
            self.last["stage_name"] = self.course.levels[self.sample_level]
        self.last["approach_source"] = "fresh"
        self.last["course_consumed"] = not self.approach_replayed and not robust
        if self.approach_replayed:
            self.last["approach_source"] = self.start_rule["version"]
            self.last["source_approach_ms"] = self._start_frame.approach_ms
            self.last["approach_reuse_index"] = self._start_frame_uses
            if self.rolling_start:
                self.last["rolling_reset_rows"] = self._rolling_reset_rows
                self.last["rolling_retained_rows"] = len(success) - self._rolling_reset_rows
        elif not robust:
            self.course.record(scope)
        if robust:
            self._fresh_course_counts, measurements = relay_robust.summarise(
                air,
                self.course,
                self.command_v,
                self.drive.effective_packet_age,
                entered,
                success,
                quality_caught,
                failed_outcome,
                self.plant_fault,
                self.trigger_speed,
            )
            self.last["field_robustness"] = measurements
            self.last["field_robustness"]["reset_readback"] = self.scene.physics.last_readback
            closure, penetration, negative_spring_min, spring_max = self.guard_extrema.tolist()
            self.last["field_robustness"]["physical_extrema"] = dict(
                max_closure_m=closure,
                max_wheel_penetration_m=penetration,
                min_spring_length_m=-negative_spring_min,
                max_spring_length_m=spring_max,
            )
            if getattr(self, "hardening_enabled", False):
                self.last["field_robustness"]["exact_2mps_by_entry_conditions"] = (
                    relay_robust.targeted_entry_counts(
                        self.command_v,
                        self.drive.packet_age,
                        self.dr[:, 0],
                        self.dr[:, 1],
                        self.drive.scale[:, 0],
                        self.trigger_speed,
                        entered,
                        success,
                        air,
                    )
                )
        if whole:
            self.last["short_window_guard_next"] = self.course.force_full_catch

    def record_optimized_rollout(self):
        if self.robust_enabled:
            if self._fresh_course_counts is None:
                raise RuntimeError("Missing normal v9 relay outcomes")
            self.course.record(self._fresh_course_counts, reused=self.approach_replayed)
            self.last["course_consumed"] = not self.approach_replayed
            self._fresh_course_counts = None

    @_on_tensor_stream
    def step(self, raw):
        if self.mode != "jump" or not 0 <= self.phase_ms < self.jump_ms:
            raise RuntimeError("Jump action outside the timed slot")
        if getattr(self, "tuck_enabled", False):
            if self._nonfinite_trace is not None and self.obs is not None:
                self._remember_fault_inputs(jump_actor_observation=self.obs[ACTOR_KEY])
            self._remember_fault_inputs(jump_raw_action=raw)
            self.control_fault |= ~torch.isfinite(raw).all(-1)
        active = self.live.clone()
        decoded = relay.jump_target(raw, self.jump_reference, self.action_scale, self.action_cap)
        reward = self._interval(
            relay.blend_target(self.anchor, decoded, self.phase_ms), self.phase_ms, jumping=True
        )
        self.phase_ms += 10
        ended = active & self.failed
        self.live &= ~ended
        robust = getattr(self, "robust_enabled", False)
        if not robust:
            reward += relay.FAILURE * ended - self.air.settle_interrupted_process_cost(
                ended, self.jump_ms
            )
        if self.phase_ms == self.jump_ms:
            handoff, success = self._motion_return()
            if getattr(self, "rolling_start", False):
                self._catch_success = success
            mass = self.scene.physics.mass.sum(-1)
            closure = (
                {"handoff": handoff, "jump_ms": self.jump_ms}
                if getattr(self, "hardening_enabled", False)
                else {}
            )
            credit = (
                self.air.terminal_reward(success, mass, launch=self.launch, **closure)
                if getattr(self, "height_enabled", False)
                else self.air.terminal_reward(success, mass)
            )
            # Frozen rollout is part of this terminal outcome, not additional
            # Jump decision steps. Apply gamma only on the actual PPO sequence.
            reward += torch.where(self.live, credit, 0.0)
            if robust:
                reward = self.air.settle(reward, active, active & ~success)
            self.episode_return.add_(reward)
            self._record_outcomes(handoff, success)
            self.live.zero_()
            # No bootstrap from a frozen-policy action or new physical reset.
            # Also close masked-off rows for the public GAE recursion.
            ended.fill_(True)
        else:
            if robust:
                reward = self.air.settle(reward, active, ended)
            self.episode_return.add_(reward)
        self.obs = None
        return dict(
            rewards=reward, dones=ended, terminated=ended, extras={"transition_valid": active}
        )

    def _value(self, obs, true):
        d, m = self.drive, self.sample
        t = d.tick
        dt = self.dr
        n = self.num_envs
        scales = d.last_q.new_tensor([1.5, 1.5, 100.0, 1.5, 1.5, 100.0])
        age = d.effective_packet_age[:, None] / 30.0
        control = torch.stack(
            (
                self.eligible,
                self.live,
                self.failed,
                self.plant_fault,
                d.pd_ok,
                self.command_v,
                obs[:, -2],
                obs[:, -1],
                m["guide_contact"],
                m["restricted"],
                self.air.in_clearance,
                self.height,
            ),
            -1,
        )
        geom = torch.cat(
            (
                m["clearance"],
                m["guide_clearance"][:, None],
                m["length"],
                m["swing"],
                m["tilt"],
                m["COMv"],
            ),
            -1,
        )
        timing = torch.cat(
            (
                dt,
                age,
                d.leg.delay.reshape(n, 2) / 40.0,
                d.leg.qage.reshape(n, 2) / 10.0,
                d.leg.vage.reshape(n, 2) / 10.0,
                d.scale,
            ),
            -1,
        )

        def past(buf, ticks, num):
            ids = (ticks - torch.arange(1, num + 1, device=self.device)) % len(buf)
            x = buf.index_select(0, ids)
            return x.reshape(num, n, -1).transpose(0, 1).reshape(n, -1)

        vals = (
            obs,
            true,
            m["root"][:, 7:10],
            m["root"][:, 2:3],
            m["normal"] / 100.0,
            d.adopted / scales,
            d.requested / scales,
            past(d.targets, t, 20) / scales.repeat(20),
            torch.cat((d.leg.heldq / 1.5, d.leg.heldv * 0.05), -1).reshape(n, -1),
            d.native / d.caps,
            d.extra / 40.0,
            d.NET / 40.0,
            past(d.leg.queue, t, 24) / 40.0,
            torch.cat((past(d.leg.qhist, t, 10) / 1.5, past(d.leg.vhist, t, 10) * 0.05), -1),
            past(d.wheel_queue, t, 15) / 4.8,
            past(d.packet, t // 10 + 1, 3),
            d.leg.x.reshape(n, -1),
            d.leg.ref.reshape(n, -1),
            timing,
            self.air.memory(),
            geom,
            torch.cat((d.motor_actual.reshape(n, 4), d.leg.actual.reshape(n, 4)), -1) / 40.0,
            self.anchor / scales,
            m["spring"],
            control,
            self.air.form_memory(),
        )
        if self.tuck_enabled:
            vals = (*vals, self.air.tuck_memory())
        whole = getattr(self, "whole_enabled", False)
        if self.extended_tuck and not whole:
            vals = (*vals, self.air.aligned_clearance[:, None])
        if self.history_teacher:
            vals = (*vals, d.drive_variation, torch.cat((self._heading(m), self.entry_heading), -1))
        if getattr(self, "height_enabled", False):
            vals = (
                *vals,
                self.launch.memory(self.air.departure_vz),
                self.command_v.new_full((n, 1), self.catch_window_ms * 0.001),
            )
        if whole:
            vals = (
                *vals,
                self.air.whole_memory(m.get("whole_clearance", torch.zeros_like(self.command_v))),
            )
        if getattr(self, "robust_enabled", False):
            vals = (*vals, self.air.robust_memory())
        if not getattr(self, "_critic_verified", False):
            for (name, width), v in zip(self.critic_fields, vals, strict=True):
                if v.shape != (n, width):
                    raise ValueError(
                        f"Jump relay Critic {name} is {tuple(v.shape)}, expected {n}×{width}"
                    )
            self._critic_verified = True
        return torch.cat(vals, -1)

    @_on_tensor_stream
    def observations(self):
        if self.obs is None:
            mo, true = self._motion_obs()
            history = getattr(self, "actor_history", None)
            ao = (
                relay.actor_input(mo, self.phase_ms, self.jump_ms)
                if history is None
                else history.observation(mo[:, 22:25], self.phase_ms, self.jump_ms)
            )
            valid = (self.live if self.mode == "jump" else self.live & False).clone()
            self.obs = TensorDict(
                {ACTOR_KEY: ao, CRITIC_KEY: self._value(ao, true), CONTROL_KEY: valid[:, None]},
                batch_size=[self.num_envs],
            )
        return self.obs

    def runtime_state(self):
        return dict(
            version=relay.EXECUTION,
            course=self.course.state_dict(),
            nominal_rng=self.rng.bit_generator.state,
            physical_restore=False,
        )

    def load_runtime_state(self, state):
        if state.get("version") != relay.EXECUTION or state.get("physical_restore") is not False:
            raise ValueError("Jump relay runtime checkpoint differs")
        self.course.restore(state["course"])
        self.rng.bit_generator.state = state["nominal_rng"]
        # PhysX and the frame bank are process-local, not part of a learner restore.
        self._start_frame = None
        self._start_frame_uses = 0
        self._catch_success = None
        if getattr(self, "_frame_bank", None) is not None:
            self._frame_bank.clear()
            self._loaded_cohort = None

    def initialize_from_training_state(self, state):
        if getattr(self, "hardening_enabled", False):
            # A different sampling/reward recipe, not a claim that B qualified.
            # Validate the old learner's course, then start C with no paid rows.
            previous = relay_robust.RobustCourse()
            previous.restore(state["course"])
            if previous.level != 1:
                raise ValueError("Targeted Jump requires the completed v9 B learner")
            state = {**state, "course": relay_robust.RobustCourse(targeted=True).state_dict()}
        # Retain the RNG; PhysX contacts and the approach bank are always fresh.
        self.load_runtime_state(state)

    def close(self):
        if sys.exc_info()[0] is not None:
            self._app_exit_code = 1
        if self.scene is not None:
            scene, self.scene = self.scene, None
            scene.close()
