"""One-world Motion-to-Stair handoff on the shared V4 control path."""

import torch

from native_stand.tasks.motion.encoding import LEGS, WHEELS
from native_stand.tasks.stair import observations
from native_stand.tasks.stair.action import tuck_offset
from native_stand.tasks.stair.course import COURSES
from native_stand.tasks.stair.motion_receive import reward_fields, stages
from native_stand.tasks.stair.progress import Progress
from native_stand.tasks.stair.spec import (
    ACTION,
    APPROACH_HEIGHT,
    APPROACH_SPEED_RANGE_MPS,
    APPROACH_YAW_RANGE_RAD_S,
    ATTITUDE_GUARD_PITCH_RAD,
    ATTITUDE_GUARD_ROLL_RAD,
    CONTACT_PATCH,
    HANDOFF_DELAY_MS_BOUNDS,
    HEIGHT_RAMP,
    PHYSICAL_ACTIONS,
    PHYSICS_DT,
    POLICY_DT,
    REWARD,
    SHORT_TREAD_FRONT_TARGET_M,
    SHORT_TREAD_LENGTH_M,
    SHORT_TREAD_REAR_MARGIN_M,
    SPEED_RAMP,
    STAND_HEIGHT,
    STOP_FORWARD_BOUNDS_MPS,
    STOP_LATERAL_MAX_MPS,
    TARGET_BLEND_SECONDS,
    TUCK_ACTION,
)

from .handover import Handover
from .observability import section
from .stair_runtime import StairGeometry


def heading_from_quat(orient):
    """Horizontal forward heading relative to the single lane's +Y normal (rad, xyzw quat)."""
    x, y, z, w = orient.unbind(-1)
    # Rotate native local forward [0, 0, -1] into world XY using SDK xyzw convention.
    fx = -2.0 * (x * z + w * y)
    fy = 2.0 * (w * x - y * z)
    return torch.atan2(-fx, fy)


def stair_packet_tick(impact_tick, target_delay_ms, draw):
    """Uniformly select a 10 ms packet whose adoption is 15–40 ms after impact."""
    # The frozen V4 target ring is sampled at a 5 ms PD boundary. Count
    # packet transport once, before choosing the eligible policy boundary.
    transport = ((target_delay_ms + 4) // 5) * 5
    lo, hi = HANDOFF_DELAY_MS_BOUNDS
    first = ((impact_tick + lo - transport + 9) // 10).clamp_min((impact_tick + 9) // 10)
    last = (impact_tick + hi - transport) // 10
    slots = last - first + 1
    return 10 * (first + (draw * slots).long().minimum(slots - 1))


class StairStepFault(RuntimeError):
    """An invalid transition, with bounded evidence from before any reset."""

    def __init__(self, message, detail):
        super().__init__(message)
        self.detail = detail


class StairSkill(StairGeometry):
    compile_progress = True

    def __init__(
        self,
        motion_actor,
        motion_decoder,
        stair_decoder,
        *,
        reward_version=REWARD,
        action_version=ACTION,
        solver=None,
        compact_execution=False,
        fused_geometry=False,
    ):
        self.reward_version = reward_version
        self.action_version = action_version
        self.solver = solver
        self.compact_execution = compact_execution
        self.fused_geometry = fused_geometry
        self.defer_observation_checks = False
        self.observation_checks = None
        self.motion_selection = None
        self.motion_forward_rows = self.motion_dense_rows = self.joined_observation_checks = 0
        self.motion_actor = motion_actor
        self.motion_decoder = motion_decoder
        self.student_decoder = stair_decoder
        self.contact_pairs = None
        self.bounds_cache = None
        self.geometry_cache = None
        self.last_tick = -1

    def configure_plant(self, cfg):
        if self.solver is not None:
            from .stair_scene import configure_solver

            configure_solver(cfg, self.solver)

    def make_progress(self, env):
        return Progress(env.num_envs, env.device, reward_version=self.reward_version)

    def initialize(self, env, _info):
        self.env = env
        self.progress = self.make_progress(env)
        self.compiled_progress = None
        cuda = torch.device(env.device).type == "cuda"
        if self.progress.receive_hold:
            from .stair_receive_pose import receive_pose

            self.receive_pose = (
                torch.compile(
                    receive_pose,
                    fullgraph=True,
                    dynamic=False,
                    options={"triton.cudagraphs": False, "emulate_precision_casts": True},
                )
                if self.compact_execution and cuda
                else receive_pose
            )
        if self.compile_progress and self.compact_execution and cuda:
            self.compiled_progress = torch.compile(
                self.progress.observe,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
        if self.fused_geometry:
            from ..terrain_geometry import primitive_bounds, primitive_box_gaps

            self.bounds_kernel = primitive_bounds
            self.box_gaps_kernel = primitive_box_gaps
            if cuda:
                options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
                self.bounds_kernel = torch.compile(
                    primitive_bounds, fullgraph=True, dynamic=False, options=options
                )
                self.box_gaps_kernel = torch.compile(
                    primitive_box_gaps, fullgraph=True, dynamic=False, options=options
                )
        if self.progress.atomic:
            self.body_weight_N = torch.ones_like(self.progress.reward)
            self.gravity_mps2 = -env.cfg.sim.gravity[2]
        self.motion_actor.to(env.device).eval().requires_grad_(False)
        self.motion_owned = self.progress.impact.clone()
        self.stair_owned = self.motion_owned.clone()
        self.wheel_top = self.progress.anchor_load.clone()
        self.wheel_wall = self.wheel_top.clone()
        self.entry_target = self.wheel_top.new_zeros(env.num_envs, 6)
        self.bridge_scale = self.entry_target.new_tensor([1.5, 1.5, 100, 1.5, 1.5, 100])
        self.level = 0
        self.angles_gravity = self.entry_target.new_tensor([0, 0, -1]).expand(env.num_envs, 3)
        self.local_forward = self.entry_target.new_tensor([0, 0, -1])
        self.step_rewards = self.progress.reward.clone()
        self.previous_adopted = (
            self.entry_target.clone() if self.progress.continuous is not None else None
        )
        self.approach_target = (
            self.entry_target.new_zeros(env.num_envs, 2) if self.progress.delayed_handoff else None
        )
        if self.progress.motion_receive:
            self.handoff_draw = self.entry_target.new_zeros(env.num_envs)
            self.impact_origin = torch.full_like(self.progress.stair_ticks, -1)
            self.first_stair_origin = self.impact_origin.clone()
            self.after_v4_apply = self._track_v4_adoption

    def attach(self, env):
        env.stair_runtime = self
        env.height_adapter.command = self.command
        self.anchors = self.entry_target.new_tensor(
            env.recovery_config["standing_task"]["hip_anchors_root_m"]
        )
        self.wheel_caps_columns = torch.as_tensor(WHEELS, device=env.device)
        if self.solver is not None:
            from .stair_scene import solver_readback

            env.motion_stair_readback["solver"] = solver_readback(env, self.solver)
        if self.fused_geometry:
            env.motion_stair_readback["geometry_execution"] = {
                "compiled_cuda": torch.device(env.device).type == "cuda",
                "reuses_bounds_same_physics_tick_and_reset_epoch": True,
                "full_capsule_and_box_separation": True,
                "cylinder_edge_projections": True,
            }
        if self.progress.recenter is not None or self.progress.continuous is not None:
            self.non_main_contact = torch.tensor(
                [i for i in range(len(env.sensor.body_names)) if i not in env.wheel_sensor_ids],
                dtype=torch.long,
                device=env.device,
            )
        if self.progress.edge_catch:
            names = list(env.sensor.body_names)
            guides = [name for name in env.robot.body_names if name.startswith("guide_wheel_")]
            if not guides or not {"robot", *guides}.issubset(names):
                raise RuntimeError(
                    "Stair edge catch requires the chassis and guide contact sensors"
                )
            guide_ids = [names.index(name) for name in guides]
            self.chassis_sensor_id = names.index("robot")
            other_ids = sorted(
                set(range(len(names))) - {*env.wheel_sensor_ids, *guide_ids, self.chassis_sensor_id}
            )
            self.guide_sensor_ids = torch.tensor(guide_ids, device=env.device, dtype=torch.long)
            self.other_tread_sensor_ids = torch.tensor(
                other_ids, device=env.device, dtype=torch.long
            )
            env.motion_stair_readback["tread_contact_body_groups"] = {
                "main_wheels_model_order": [names[i] for i in env.wheel_sensor_ids],
                "guides": guides,
                "chassis": "robot",
                "other": [names[i] for i in other_ids],
            }
        if self.progress.short_tread_stop:
            env.motion_stair_readback["short_tread_stop"] = {
                "approach_speed_cmd_mps": list(APPROACH_SPEED_RANGE_MPS),
                "approach_yaw_cmd_rad_s": list(APPROACH_YAW_RANGE_RAD_S),
                "handoff_delay_ms_bounds": list(HANDOFF_DELAY_MS_BOUNDS),
                "firmware_c_in_training_loop": False,
                "stop_forward_bounds_mps": list(STOP_FORWARD_BOUNDS_MPS),
                "stop_lateral_max_mps": STOP_LATERAL_MAX_MPS,
                "short_tread_length_m": SHORT_TREAD_LENGTH_M,
                "short_tread_front_target_m": SHORT_TREAD_FRONT_TARGET_M,
                "short_tread_rear_margin_m": SHORT_TREAD_REAR_MARGIN_M,
                "attitude_guard_rad": {
                    "pitch": ATTITUDE_GUARD_PITCH_RAD,
                    "roll": ATTITUDE_GUARD_ROLL_RAD,
                },
            }
        if self.progress.motion_receive:
            self.receiver_readback(env)
        self.set_level(self.level)

    def receiver_readback(self, env):
        mode = {
            "dense": self.progress.receive_dense,
            "symmetric": self.progress.receive_symmetric,
            "early": self.progress.receive_early,
            "quick_tuck": self.progress.receive_quick_tuck,
            "settle": self.progress.receive_settle,
        }
        env.motion_stair_readback["motion_receive"] = {
            **reward_fields(**mode, hold=self.progress.receive_hold),
            "stages": stages(**mode),
            "approach_speed_cmd_mps": list(APPROACH_SPEED_RANGE_MPS),
            "approach_yaw_cmd_rad_s": list(APPROACH_YAW_RANGE_RAD_S),
            "impact_to_native_first_adoption_ms": list(HANDOFF_DELAY_MS_BOUNDS),
            "firmware_c_in_training_loop": False,
        }

    def set_level(self, level):
        self.level = level
        levels, _ = COURSES[self.progress.course_version]
        _, bounds, amp, _ = levels[level]
        self.env.stage_spec["stair_support_phase"] = {
            "name": "contact_handoff_stand",
            "spawn_edge_distance_m": list(bounds),
        }
        self.env.stage_spec["identified_amplitudes"] = [amp]

    def reset(self, env, ids):
        # The shared V4 reset has already settled target buffers for these rows.
        self.progress.reset(ids, self.level)
        if self.progress.atomic:
            # The shared DR applies and verifies masses before invoking this reset.
            # Reuse the updated GPU cache, once per reset instead of per physics tick.
            self.body_weight_N[ids] = (
                env.robot.data.body_mass.torch[ids].sum(-1) * self.gravity_mps2
            )
        self.motion_owned[ids] = False
        self.stair_owned[ids] = False
        self.wheel_top[ids] = 0
        self.wheel_wall[ids] = 0
        self.entry_target[ids] = 0
        if self.previous_adopted is not None:
            self.previous_adopted[ids] = 0
        if self.progress.delayed_handoff:
            try:
                from runtime_support import noise

                draws = noise(env.identified_dr.episodes[ids], ids, 3, 94823)
            except (ImportError, AttributeError):
                draws = torch.rand((len(ids), 3), device=env.device) * 2.0 - 1.0
            u_speed = (draws[:, 0] + 1.0) * 0.5
            u_yaw = draws[:, 1]
            u_delay = (draws[:, 2] + 1.0) * 0.5
            v_lo, v_hi = APPROACH_SPEED_RANGE_MPS
            y_lo, y_hi = APPROACH_YAW_RANGE_RAD_S
            d_lo, d_hi = HANDOFF_DELAY_MS_BOUNDS
            self.approach_target[ids, 0] = (v_lo + (v_hi - v_lo) * u_speed).clamp(v_lo, v_hi)
            self.approach_target[ids, 1] = torch.where(
                u_yaw.abs() < 0.35, 0.0, (u_yaw * y_hi).clamp(y_lo, y_hi)
            )
            if self.progress.motion_receive:
                self.impact_origin[ids] = -1
                self.first_stair_origin[ids] = -1
                self.handoff_draw[ids] = u_delay
            else:
                self.progress.handoff_delay_ticks[ids] = (
                    d_lo + (u_delay * (d_hi - d_lo + 1)).long()
                ).clamp(d_lo, d_hi)
        if self.progress.receive_hold:
            # A separate seeded stream leaves all approach and delay draws intact.
            try:
                from runtime_support import noise

                draw = 0.5 * (noise(env.identified_dr.episodes[ids], ids, 1, 16843)[:, 0] + 1)
            except (ImportError, AttributeError):
                draw = torch.rand(len(ids), device=env.device)
            self.progress.continuous.motion_receive.handoff_hold.select_duration(ids, draw)
        self.geometry_cache = None

    def ordinary(self, env):
        return Handover.ordinary(self, env)

    def actor_valid(self, env):
        return self.ordinary(env) & self.progress.stair_ready

    @property
    def stair_age(self):
        return self.progress.stair_ticks.float() * PHYSICS_DT

    def command(self, target, _age, _training):
        # These are Motion's current joystick commands. Same ramp on consecutive
        # rows regardless of riser distance. No planned braking/terrain input.
        age = self.progress.approach_ticks.float() * PHYSICS_DT
        height = STAND_HEIGHT + (APPROACH_HEIGHT - STAND_HEIGHT) * (age / HEIGHT_RAMP).clamp(0, 1)
        speed_ramp = ((age - HEIGHT_RAMP) / SPEED_RAMP).clamp(0, 1)
        self.env.height_adapter.target.copy_(height)
        self.env.height_adapter.rate.copy_(
            torch.where(age < HEIGHT_RAMP, (APPROACH_HEIGHT - STAND_HEIGHT) / HEIGHT_RAMP, 0)
        )
        active_target = self.approach_target if self.progress.delayed_handoff else target
        return torch.cat((active_target * speed_ramp[:, None], height[:, None]), dim=-1)

    def queue_observation_checks(self, checks):
        if self.observation_checks is not None:
            checks.flags[:0] = self.observation_checks.flags
            checks.names[:0] = self.observation_checks.names
        self.observation_checks = checks

    def verify_observation(self):
        if self.observation_checks is not None:
            self.observation_checks.verify()
            self.observation_checks = None

    def reset_dispatch_measurement(self):
        self.motion_forward_rows = self.motion_dense_rows = self.joined_observation_checks = 0

    def physical_targets(self, raw, checks):
        if self.action_version not in PHYSICAL_ACTIONS:
            return None
        checks.require(torch.isfinite(raw), "new Stair physical sample")
        return raw.clamp(-self.bridge_scale, self.bridge_scale)

    def actions(self, env, raw):
        from native_stand.students.step_checks import StepChecks

        self.progress.begin_policy_step()
        ordinary = self.ordinary(env)
        stair = ordinary & self.progress.stair_ready
        motion = ordinary & ~stair
        if self.progress.receive_hold:
            self.progress.continuous.motion_receive.handoff_hold.policy_step(stair)
        age = self.stair_age
        adopted = env.motion_timing.base.adopted
        first = stair & (self.progress.stair_ticks == 0)
        if self.previous_adopted is not None:
            delta = (adopted - self.previous_adopted) / (0.08 * self.bridge_scale)
            self.progress.reward.sub_(
                POLICY_DT * 0.65 * delta.square().clamp_max(4).mean(-1) * stair * ~first
            )
            self.previous_adopted.copy_(adopted)
        checks = self.observation_checks
        if checks is None:
            checks = StepChecks()
        else:
            self.joined_observation_checks += 1
        # PPO stores the original physical sample/log-prob. Only the
        # transport path applies the declared target envelope.
        stair_targets = self.physical_targets(raw, checks)
        if stair_targets is None:
            stair_targets = self.student_decoder.decode(
                raw, observations.center_height(age), checks=checks
            )["requested_target"]
        if self.action_version == TUCK_ACTION:
            stair_targets[:, LEGS] += tuck_offset(raw[:, LEGS].clamp(-1, 1), age)
        fraction = ((age + POLICY_DT) / TARGET_BLEND_SECONDS).clamp(0, 1)
        entry_target = torch.where(first[:, None], adopted, self.entry_target)
        stairs = entry_target.lerp(stair_targets, fraction[:, None])
        if self.compact_execution:
            target = torch.where(stair[:, None], stairs, adopted)
            if self.motion_selection is None:
                # Full reset invalidates the previous episode's candidate rows.
                rows = motion.nonzero(as_tuple=True)[0]
            else:
                selected, rows = self.motion_selection
                checks.require(~motion | selected, "Stair routing missed a Motion owner")
            self.motion_forward_rows += rows.numel()
            self.motion_dense_rows += motion.numel()
            if rows.numel():
                obs, height = env.student_obs["student_actor"], env.height_adapter.target
                with (
                    section(getattr(env, "measurement", None), "stair.motion_controller"),
                    torch.no_grad(),
                ):
                    if rows.numel() == motion.numel():
                        requested = self.motion_decoder.decode(
                            self.motion_actor.mean(obs), height, checks=checks
                        )["requested_target"]
                        target = torch.where(motion[:, None], requested, target)
                    else:
                        requested = self.motion_decoder.decode(
                            self.motion_actor.mean(obs.index_select(0, rows)),
                            height.index_select(0, rows),
                            checks=checks,
                        )["requested_target"]
                        target.index_copy_(
                            0,
                            rows,
                            torch.where(
                                motion.index_select(0, rows)[:, None],
                                requested,
                                target.index_select(0, rows),
                            ),
                        )
        else:
            with torch.no_grad():
                motion_raw = self.motion_actor.mean(env.student_obs["student_actor"])
            motion_targets = self.motion_decoder.decode(
                motion_raw, env.height_adapter.target, checks=checks
            )["requested_target"]
            target = torch.where(stair[:, None], stairs, motion_targets)
            target = torch.where(ordinary[:, None], target, adopted)
        checks.verify(ValueError)
        self.observation_checks = None
        self.entry_target.copy_(entry_target)
        self.motion_owned.copy_(motion)
        self.stair_owned.copy_(stair)
        if self.progress.motion_receive:
            self.first_stair_origin.masked_fill_(
                stair & (self.first_stair_origin < 0), env.motion_timing.base.tick
            )
        # Convert only to the plant bridge units; the sampled raw and its old
        # log-prob remain with PPO. The sole PD/FIFO owners are downstream.
        return target / self.bridge_scale, stair

    def _measure(self):
        env = self.env
        tick = env.motion_timing.base.tick
        epoch = getattr(env, "_motion_reset_epoch", 0)
        if self.geometry_cache is not None and self.geometry_cache[:2] == (tick, epoch):
            return self.geometry_cache[2]
        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        data = env.robot.data
        low, high = self.bounds()
        if not hasattr(self, "wheel_shapes"):
            ids = env.wheel_body_ids
            helper = env.DR_geometry_support
            self.wheel_shapes = torch.as_tensor(
                [int((helper.ids == body).nonzero(as_tuple=True)[0][0]) for body in ids],
                device=env.device,
            )
        root = data.root_pos_w.torch
        orient = data.root_quat_w.torch
        wheel_vector = data.body_link_pos_w.torch[:, env.wheel_body_ids] - root[:, None, :]
        leg = quat_apply_inverse(orient[:, None, :].expand(-1, 2, -1), wheel_vector) - self.anchors
        gravity = quat_apply_inverse(orient, self.angles_gravity)
        angles = torch.stack(
            (
                torch.atan2(gravity[:, 2], -gravity[:, 1]),
                torch.atan2(gravity[:, 0], -gravity[:, 1]),
            ),
            -1,
        )
        speed = data.root_lin_vel_w.torch
        wheels = self.wheel_shapes
        edge, tread_height = self.step_surface()
        forces = env.sensor.data.net_forces_w.torch
        wheel_up = forces[:, env.wheel_sensor_ids, 2].clamp_min(0)
        timing = env.motion_timing
        result = {
            "wheel_bottom_rel_tread_m": low[:, wheels, 2] - tread_height[:, None],
            "wheel_rear_rel_edge_m": low[:, wheels, 1] - edge[:, None],
            "wheel_front_rel_edge_m": high[:, wheels, 1] - edge[:, None],
            "whole_rear_rel_edge_m": low[..., 1].amin(-1) - edge,
            "whole_front_rel_edge_m": high[..., 1].amax(-1) - edge,
            "leg_length_m": leg.norm(dim=-1),
            "leg_rear_m": leg[..., 2],  # Native +Z points rearward.
            "leg_up_m": leg[..., 1],  # Native +Y points up.
            "angles_rad": angles,
            "speed_forward_mps": speed[:, 1],  # Reset heading along the single lane's +Y.
            "planar_speed_mps": speed[:, :2].norm(dim=-1),
            "angular_speed_rad_s": data.root_ang_vel_w.torch.norm(dim=-1),
            "body_height_rel_tread_m": root[:, 2] - tread_height,
            "wheel_up_N": wheel_up,
            "wheel_motor_fraction": (
                timing.base.motor_actual[:, self.wheel_caps_columns].abs()
                / timing.dr.caps[:, self.wheel_caps_columns]
            ),
        }
        if self.progress.recenter is not None or self.progress.continuous is not None:
            forward = torch.nn.functional.normalize(
                self.local_forward + gravity[:, 2:3] * gravity, dim=-1
            )
            result["wheel_fore_offset_m"] = ((leg + self.anchors) * forward[:, None, :]).sum(-1)
            result["other_up_N"] = (
                forces[:, :, 2].index_select(1, self.non_main_contact).clamp_min(0).sum(-1)
            )
        if self.progress.continuous is not None:
            result["tilt_speed_rad_s"] = data.root_ang_vel_w.torch[:, :2].norm(dim=-1)
        if self.progress.atomic:
            result["body_weight_N"] = self.body_weight_N
        if self.progress.receive_quick_tuck:
            fwd = quat_apply(orient, self.local_forward.expand(len(orient), 3))
            result["heading_rad"] = torch.atan2(-fwd[:, 0], fwd[:, 1])
        if self.progress.receive_settle:
            result["chassis_up_N"] = forces[:, self.chassis_sensor_id, 2].clamp_min(0)
            result["vertical_speed_mps"] = speed[:, 2]
        if self.progress.receive_hold:
            leg_q, _ = timing.measurement()
            heights, swings = self.receive_pose(leg_q[:, LEGS], orient)
            result["receive_wheel_to_root_m"] = heights
            result["receive_swing_rad"] = swings
        self.geometry_cache = (tick, epoch, result)
        return result

    def step_surface(self):
        env = self.env
        return env.motion_stair_edges, env.scene.env_origins[:, 2] + env.motion_stair_rise

    def read_step_pairs(self):
        return self.contact_pairs.read()

    def sample(self):
        env = self.env
        tick = env.motion_timing.base.tick
        # _get_dones samples the last PhysX tick before auto-reset; the next
        # _apply_action at that same tick must not read stale contact pairs.
        if tick == self.last_tick:
            return
        self.last_tick = tick
        if self.contact_pairs is None:
            from .stair_contacts import StairContactPairs

            self.contact_pairs = StairContactPairs(
                env, CONTACT_PATCH, wheels_only=not self.progress.edge_catch
            )
        measurement = getattr(env, "measurement", None)
        with section(measurement, "stair.contact_pairs"):
            top, wall, pair = self.read_step_pairs()
        self.wheel_top.copy_(top[:, env.wheel_sensor_ids])
        self.wheel_wall.copy_(wall[:, env.wheel_sensor_ids])
        invalid = (pair < 0).any(-1)
        sample = {
            **self._measure(),
            "wheel_top_N": self.wheel_top,
            "wheel_riser_N": self.wheel_wall,
        }
        if self.progress.edge_catch:
            invalid |= (~torch.isfinite(pair) | ~torch.isfinite(top)).any(-1)
            sample.update(
                guide_top_N=top.index_select(1, self.guide_sensor_ids).sum(-1),
                chassis_top_N=top[:, self.chassis_sensor_id],
                other_tread_top_N=top.index_select(1, self.other_tread_sensor_ids).sum(-1),
            )
        sample["invalid_pairs"] = invalid
        observe = self.compiled_progress or self.progress.observe
        with section(measurement, "stair.measure_and_score"):
            observe(
                sample, approach=self.motion_owned & ~self.progress.impact, stair=self.stair_owned
            )
            if self.progress.motion_receive:
                touch = self.progress.impact & (self.impact_origin < 0)
                request = stair_packet_tick(
                    tick, env.motion_timing.dr.target_delay, self.handoff_draw
                )
                delay = self.progress.handoff_delay_ticks
                delay.copy_(torch.where(touch, request - tick, delay))
                self.impact_origin.masked_fill_(touch, tick)
        return sample

    def _track_v4_adoption(self):
        base = self.env.motion_timing.base
        tick = base.tick - 1
        if tick % 5:
            return
        delay = self.progress.first_adoption_ms
        first = (
            (delay < 0)
            & (self.first_stair_origin >= 0)
            & (base.adopted_origin == self.first_stair_origin[:, None]).all(-1)
        )
        delay.copy_(torch.where(first, tick - self.impact_origin, delay))

    def actor_input(self, motion_obs):
        age = self.stair_age
        return observations.actor_input(
            motion_obs,
            age,
            observations.center_height(age),
            stand_goal_m=self.progress.stand_height,
        )

    def value_input(self, env, motion_obs):
        from isaaclab.utils.math import quat_apply_inverse

        from .fullchain import base511_critic

        data = env.robot.data
        velocity = quat_apply_inverse(data.root_quat_w.torch, data.root_lin_vel_w.torch)
        causal = base511_critic(env, motion_obs, body_velocity=velocity)
        if getattr(self, "paired", False):
            self.motion_value = causal
        return observations.critic_input(
            causal,
            self.actor_input(motion_obs),
            {
                **self._measure(),
                "wheel_top_N": self.wheel_top,
                "wheel_riser_N": self.wheel_wall,
                "contact_latched": self.progress.impact,
                "stand_dwell_s": (self.progress.hold.float() * PHYSICS_DT).clamp_max(0.5),
                "impact_lengths_m": self.progress.anchor_length,
                "impact_rear_m": self.progress.anchor_rear,
                "impact_wheel_bottom_m": self.progress.anchor_bottom,
                "impact_wheel_load_N": self.progress.anchor_load,
                "completed_progress_by_wheel": self.progress.best,
                "handoff_adopted_legs_rad": self.entry_target[:, LEGS],
                "handoff_adopted_wheels_rad_s": self.entry_target[:, WHEELS],
                "stand_roll_pitch_rms_rad": (
                    self.progress.hold_angles2 / self.progress.hold[:, None].clamp_min(1)
                ).sqrt(),
                "tuck_lift_by_wheel": self.progress.tuck_lift,
                "crossed": self.progress.crossed,
            },
        )

    def fault_detail(self, invalid):
        from math import isfinite

        env = self.env
        rows = invalid.nonzero(as_tuple=True)[0][:16]

        def finite(value):
            if isinstance(value, list):
                return [finite(v) for v in value]
            return str(value) if isinstance(value, float) and not isfinite(value) else value

        def selected(tensor):
            return finite(tensor[rows].detach().cpu().tolist())

        summary = {
            "physical_tick": env.motion_timing.base.tick,
            "rows": rows.cpu().tolist(),
            "recovery_state": selected(env.recovery_snapshot),
            "impact": selected(self.progress.impact),
            "stair_age_s": selected(self.stair_age),
            "contact_buffer_fault": selected(self.progress.contact_fault),
            "reward": selected(self.progress.reward),
        }
        if not hasattr(env, "robot"):
            return summary
        data = env.robot.data
        gaps = env._stair_geometry_values
        q = data.joint_pos.torch
        margins = torch.minimum(q - env.joint_limits[:, 0], env.joint_limits[:, 1] - q)
        penetration_limit = env.recovery_config["initialization"]["severe_penetration_m"]
        summary.update(
            severe_penetration_m=penetration_limit,
            closure_limit_m=env.cfg.closure_fault_m,
            closure_each_m=selected(env.closure_each),
            joint_limit_margin_rad=selected(margins),
            joint_names=list(env.robot.joint_names),
            q_rad=selected(q),
            dq_rad_s=selected(data.joint_vel.torch),
            effort_nm=selected(env.effort),
            root_state=selected(data.root_state_w.torch),
            causes={name: selected(value) for name, value in env.terminal_causes.items()},
            runtime_fault_components={
                "closed_chain_error": selected(env.closure_each.amax(-1) > env.cfg.closure_fault_m),
                "geometry_clearance": selected(gaps["gaps_m"].amin(-1) < -penetration_limit),
                "joint_outside": selected((margins < -1e-3).any(-1)),
            },
            geometry={name: selected(value) for name, value in gaps.items()},
            colliders=[{**shape, "body_index": body} for shape, body, _ in env.geometry],
            body_names=list(env.robot.body_names),
            body_position_w=selected(data.body_pos_w.torch),
            body_orientation_w=selected(data.body_quat_w.torch),
            net_contact_forces_w=selected(env.sensor.data.net_forces_w.torch),
            geometry_scope="pre-reset projection gaps, not PhysX contact separations",
        )
        return summary

    def _raise_fault(self, faults, names, failed):
        detail = {}
        try:
            detail = self.fault_detail(torch.stack(faults).any(0))
        except Exception as diagnostic_error:
            detail["capture_error"] = repr(diagnostic_error)
        raise StairStepFault(
            "step safety: "
            + ", ".join(name for name, bad in zip(names, failed, strict=True) if bad),
            detail,
        )

    @staticmethod
    def terminal_flags(decision):
        return decision

    def _terminal_and_next_motion(self, safety_end, guards):
        names, masks = zip(*guards, strict=True)
        if not self.compact_execution:
            failed = torch.stack(masks).any(-1)
            if bool(failed.any()):
                self._raise_fault(masks, names, failed.tolist())
            return self.progress.finish(safety_end, controlled=self.stair_owned)

        decision = self.progress.terminal_decision(safety_end, controlled=self.stair_owned)
        # Direct reset may give a finished Stair row back to Motion before the
        # next action. Include those rows now; the fresh owner still gates execution.
        done, _ = self.terminal_flags(decision)
        selected = (self.ordinary(self.env) & ~self.progress.stair_ready) | done
        rows = torch.nonzero_static(selected, size=selected.numel(), fill_value=0).flatten()
        # Reuse the pre-reset guard readback for the dynamic batch count. Row
        # indices and their observations stay on device, without CUDA nonzero.
        summary = torch.cat((torch.stack(masks).any(-1).long(), selected.sum().reshape(1)))
        *failed, active_rows = summary.tolist()
        if any(failed):
            self._raise_fault(masks, names, failed)
        self.motion_selection = (selected, rows[:active_rows])
        return self.progress.finish(safety_end, controlled=self.stair_owned, decision=decision)

    def environment_class(self, base):
        skill = self

        class StairEnvironment(base):
            def _get_dones(self):
                ready = getattr(self, "stair_runtime", None) is skill
                if ready:
                    skill.sample()
                terminated, truncated = super()._get_dones()
                if not ready:
                    return terminated, truncated
                # Legacy standing/scoring is bypassed, physical/reset safety is kept.
                # A fault in sensor bounds/closure/initialization is not an episode.
                guards = (
                    ("runtime fault", self.recovery_snapshot[:, 4].bool()),
                    ("initialization rejected", self.recovery_snapshot[:, 30].bool()),
                    ("invalid stair contact buffer", skill.progress.contact_fault),
                    ("Stair owner mismatch", self.student_actor_valid != skill.stair_owned),
                    ("nonfinite Stair reward", ~torch.isfinite(skill.progress.reward)),
                )
                done, _ = skill._terminal_and_next_motion(
                    terminated | truncated | self.motion_road_exit, guards
                )
                skill.step_rewards.copy_(skill.progress.reward)
                return done, torch.zeros_like(done)

            def _get_rewards(self):
                if getattr(self, "stair_runtime", None) is skill:
                    return skill.step_rewards.clone()
                return super()._get_rewards()

        return StairEnvironment
