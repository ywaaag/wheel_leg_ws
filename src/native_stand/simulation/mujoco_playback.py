"""Motion播放器的唯一物理循环；默认完整V4，软件C与物理NET分路。"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from native_stand.artifacts.io import file_sha256, read_json
from native_stand.learning.inference import build_actor, spec_for_job
from native_stand.tasks.motion.encoding import CHANNELS

from .control_core import ControlCore
from .mujoco_model import model_from_description
from .playback_execution import WHEELS, PlaybackExecution


class MotionPlayer:
    diagnostic_controller = None
    playback_controller = None

    def __init__(
        self,
        plan,
        payload,
        core,
        *,
        actor=None,
        diagnostic_target_transform=None,
        diagnostic_controller=None,
        playback_controller=None,
    ):
        import mujoco

        self.mj = mujoco
        self.plan = plan
        self.diagnostic_target_transform = diagnostic_target_transform
        self.diagnostic_controller = diagnostic_controller
        self.playback_controller = playback_controller
        self.physics_dt = plan.job.control.physics_dt_s
        refs = plan.assets["bindings"]
        from native_stand.simulation.scenes import initial_catalog, scene_for

        self.scene_config, self.ground_height = scene_for(plan.job)
        self.initials = initial_catalog(
            self.scene_config, read_json(refs["initial_states"]["path"])
        )
        self.terrain = None
        if plan.assets.get("terrain_map"):
            from .playback_terrain import load_atlas

            self.terrain = load_atlas(plan.job.assets["terrain_scene"])
            self.ground_height = self.terrain.height
        if plan.assets.get("stair_scene"):
            if self.terrain is not None:
                raise ValueError("Choose one explicitly bound collision scene")
            from .stair_scene import load_scene

            stair = plan.assets["stair_scene"]
            self.terrain = load_scene(
                stair,
                two_step="stair_manual" in plan.assets,
                overlay=plan.assets.get("stair_overlay"),
            )
            self.ground_height = self.terrain.height
        if plan.assets.get("arena_scene"):
            from .rmuc_scene import Arena

            self.terrain = Arena(plan.assets["arena_scene"])
            self.ground_height = self.terrain.height
        downhill = plan.assets.get("downhill_scene")
        if downhill:
            if self.terrain is not None:
                raise ValueError("Choose one explicitly bound collision scene")
            from .motion_downhill_playback import DownhillLane

            self.terrain = DownhillLane(downhill)
            self.ground_height = self.terrain.height
            self.follow_camera = True
        self.spawn = self.terrain.default_spawn if downhill else "flat"
        self.recording = True
        self.reset_count = -1
        construction = dict(
            V4_contract=read_json(refs["V4"]["path"]),
            mechanics=self.initials["mechanics"],
            motor_caps=list(plan.job.control.effort_limits_nm),
        )
        description = read_json(refs["description"]["path"])
        vm1 = plan.assets.get("motion_vm1_contract")
        if vm1:
            from .motion_vm1_plant import make_model

            self.model, self.refs, self.model_metadata = make_model(
                vm1,
                description=description,
                terrain=self.terrain,
                scene=self.scene_config,
                **construction,
            )
            self.loop_sites = self.model_metadata["loop_sites"]
        else:
            self.model, self.refs = model_from_description(
                description,
                physical_probe=True,
                scene=self.scene_config,
                terrain=self.terrain,
                **construction,
            )
            self.loop_sites = [
                [
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"loop{i}{suffix}")
                    for suffix in ("a", "b")
                ]
                for i in range(self.model.neq)
            ]
            self.model_metadata = dict(version="USD_description_v1")
        from native_stand.students.mujoco_solver import apply as apply_solver

        solver_refs = dict(
            ground=self.terrain.ground_ids
            if plan.assets.get("terrain_map") or plan.assets.get("arena_scene")
            else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground"),
            wheels=[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in ("left_wheel", "right_wheel")
            ],
        )
        self.solver_readback = apply_solver(
            self.model, solver_refs, plan.assets.get("solver_profile", "legacy_xml_v1")
        )
        if downhill:
            self.solver_readback["downhill_flex_contact"] = self.terrain.apply_contact_profile()
        self.data = mujoco.MjData(self.model)
        self.qids = np.array([self.model.jnt_qposadr[self.refs[n]] for n in CHANNELS])
        self.vids = np.array([self.model.jnt_dofadr[self.refs[n]] for n in CHANNELS])
        self.actuator_ids = np.array(
            [
                np.flatnonzero(self.model.actuator_trnid[:, 0] == self.refs[n]).item()
                for n in CHANNELS
            ]
        )
        self.actuator_gears = self.model.actuator_gear[self.actuator_ids, 0].copy()
        lower = np.array([self.model.jnt_range[self.refs[n], 0] for n in CHANNELS], np.float32)
        upper = np.array([self.model.jnt_range[self.refs[n], 1] for n in CHANNELS], np.float32)
        wheel_scale = plan.job.action.wheel_scale_rad_s
        if playback_controller is not None:
            wheel_scale = max(wheel_scale, playback_controller.wheel_scale_rad_s)
        lower[WHEELS] = -wheel_scale
        upper[WHEELS] = wheel_scale
        self.execution = PlaybackExecution(
            core, read_json(refs["V4"]["path"]), plan.timing, plan.job.control, lower, upper
        )
        self.actor_spec = spec_for_job(plan.job, plan.output_contract)
        self.actor = actor
        if self.actor is None:
            self.actor = build_actor(self.actor_spec).cpu().eval().requires_grad_(False)
            self.actor.load_state_dict(payload["actor"], strict=True)
        self.teacher = None
        self.teacher_core = None
        if not downhill and plan.job.task == "motion" and plan.job.assets.get("prefix_onnx"):
            import onnx

            from native_stand.learning.ppo.onnx_prefix import from_onnx

            if file_sha256(plan.job.assets["prefix_onnx"]) != plan.job.assets["prefix_sha256"]:
                raise ValueError("播放器Teacher模型SHA不同")
            contract_path = plan.job.assets["prefix_output_contract"]
            if file_sha256(contract_path) != plan.job.assets["prefix_output_contract_sha256"]:
                raise ValueError("播放器Teacher合同SHA不同")
            self.teacher = (
                from_onnx(onnx.load(plan.job.assets["prefix_onnx"])).eval().requires_grad_(False)
            )
            self.teacher_core = ControlCore(core.binding, read_json(contract_path))
        self.robot_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
        self.policy_ticks = 0
        self.actual_physics_steps = 0
        self.last_record = None
        self.records = deque(maxlen=10000)
        self.reset()

    def reset(self):
        self.mj.mj_resetData(self.model, self.data)
        height = self.plan.job.control.height_command_m
        key = "Swing" if self.plan.job.task == "recovery" else f"standing_h{height:.2f}"
        pose = self.initials["poses"].get(key)
        if pose is None:
            raise ValueError("播放高度缺少闭链合法初态")
        root = np.array(pose["root_pose_xyzw"])
        if self.terrain is not None:
            root[:2] = self.terrain.spawns[self.spawn]
        self.data.qpos[:3] = root[:3]
        self.data.qpos[2] += float(self.ground_height(root[None, :2])[0])
        self.data.qpos[3:7] = root[[6, 3, 4, 5]]
        for name, j in self.refs.items():
            self.data.qpos[self.model.jnt_qposadr[j]] = pose["joint_position"][name]
            self.data.qvel[self.model.jnt_dofadr[j]] = pose["joint_velocity"][name]
        self.mj.mj_forward(self.model, self.data)
        self.execution.reset(self.data.qpos[self.qids], self.data.qvel[self.vids])
        self.policy_ticks = 0
        self.actual_physics_steps = 0
        self.last_record = None
        self.reset_count += 1
        self.records.clear()
        if self.teacher_core is not None:
            self.teacher_core.adopted = self.execution.core.adopted
        if self.playback_controller is not None:
            self.playback_controller.reset(self)

    def step(self, controls, *, external_torque_nm=None):
        e = self.execution
        d = self.data
        m = self.model
        controller = self.playback_controller
        if self.terrain is not None:
            self.terrain.check_bounds(d.qpos[None, :2])
        if self.plan.job.task == "recovery" and (controls.vx or controls.yaw):
            raise ValueError("Recovery播放只接受冻结静止命令")
        if controller is not None:
            controller.update_pilot(self, controls)
        if e.tick % 10 == 0:
            rotation = d.xmat[self.robot_body].reshape(3, 3)
            gyro = rotation.T @ d.cvel[self.robot_body, :3]
            gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
            height = (
                self.plan.job.control.height_command_m
                if controls.height is None
                else controls.height
            )
            command = np.array(
                (controls.vx, controls.yaw, height)
                if controller is None
                else controller.command(e.tick, height),
                np.float32,
            )
            observation = e.observation(
                gyro, gravity, command, skill=0 if self.plan.job.task == "motion" else 1
            )
            decision = (
                self.diagnostic_controller.select(self, observation)
                if self.diagnostic_controller is not None and not controls.teacher
                else None
            )
            owner = "Teacher" if controls.teacher else "Student"
            tag = None
            if controller is not None:
                owner, observation, raw, requested, tag = controller.select(
                    self, observation, command
                )
            elif decision is None:
                if controls.teacher:
                    if self.teacher is None:
                        raise ValueError("该模型没有绑定Teacher")
                    network = self.teacher
                    decoder = self.teacher_core
                else:
                    network = self.actor
                    decoder = e.core
                with torch.inference_mode():
                    inputs = torch.from_numpy(observation[None])
                    value = (
                        network.mean(inputs)
                        if controls.teacher
                        else network({"student_actor": inputs}, stochastic_output=False)
                    )
                    raw = value[0].numpy()
                requested = (
                    raw.copy()
                    if not controls.teacher and self.actor_spec.kind == "recovery_physical"
                    else decoder.decode(raw, float(command[2]))
                )
            else:
                owner, observation, raw, requested = decision
            source_requested = requested.copy()
            if self.diagnostic_target_transform is not None and not controls.teacher:
                requested = self.diagnostic_target_transform(raw, float(command[2]), requested)
                if requested.shape != (6,) or not np.isfinite(requested).all():
                    raise ValueError("诊断目标变换必须返回有限六通道物理目标")
            if controller is None:
                e.submit(requested)
            else:
                e.submit(requested, tag=tag)
            self.policy_ticks += 1
            self.last_record = dict(
                command=command.copy(),
                raw=raw.copy(),
                requested=requested.copy(),
                source_requested=source_requested,
                previous=e.core.adopted.copy(),
                observation=observation.copy(),
                owner=owner,
            )
        q, dq = d.qpos[self.qids], d.qvel[self.vids]
        if controller is None:
            motor, NET = e.step(q, dq)
        else:
            motor, NET = e.step(q, dq, admit=controller.admit)
            controller.adoption(self, controls)
        d.ctrl[self.actuator_ids] = motor / self.actuator_gears
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self.vids] = NET
        if external_torque_nm is not None:
            external = np.asarray(external_torque_nm, dtype=float)
            if external.shape != (6,) or not np.isfinite(external).all():
                raise ValueError("外扰必须为显式有限六通道关节力矩")
            d.qfrc_applied[self.vids] += external
        if self.recording and self.last_record is not None and (e.tick - 1) % 10 == 0:
            self.records.append(
                dict(
                    self.last_record,
                    policy_tick=self.policy_ticks,
                    adopted=e.core.adopted.copy(),
                    raw_PD=e.raw_PD.copy(),
                    driver=e.driver.copy(),
                    motor=motor.copy(),
                    NET=NET.copy(),
                )
            )
        self.mj.mj_step(m, d)
        self.actual_physics_steps += 1
        if controller is not None:
            controller.readback.solved(d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("播放器物理状态非有限")
        self.mj.mj_forward(m, d)
        if controller is not None:
            controller.observe(self)
        if self.diagnostic_controller is not None:
            self.diagnostic_controller.observe(self)
        for a, b in self.loop_sites:
            if np.linalg.norm(d.site_xpos[a] - d.site_xpos[b]) > 0.005:
                raise ValueError("播放器闭链残差超过5mm；未投影状态")

    def telemetry(self):
        d, m, mj = self.data, self.model, self.mj
        rotation = d.xmat[self.robot_body].reshape(3, 3)
        flu = rotation[:, [2, 0, 1]] * np.array([-1.0, -1.0, 1.0])
        velocity = np.empty(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.robot_body, velocity, 0)
        roll = np.arctan2(flu[2, 1], flu[2, 2])
        pitch = np.arctan2(-flu[2, 0], np.hypot(flu[0, 0], flu[1, 0]))
        if not hasattr(self, "contact_wheel_names"):
            self.contact_wheel_names = {
                g: name
                for g, body in enumerate(m.geom_bodyid)
                if (name := mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, body))
                in ("left_wheel", "right_wheel")
            }
        contacts = {"left_wheel": False, "right_wheel": False}
        normal = {"left_wheel": 0.0, "right_wheel": 0.0}
        positive_gap_normal = {"left_wheel": 0.0, "right_wheel": 0.0}
        for index, contact in enumerate(d.contact):
            a, b = contact.geom
            pairs = [(a, b), (b, a)]
            if self.terrain is not None and hasattr(self.terrain, "robot_geom"):
                robot_geom = self.terrain.robot_geom(contact)
                pairs = [] if robot_geom is None else [(robot_geom, self.terrain.ground_ids[0])]
            for robot, ground in pairs:
                if ground < 0 or m.geom_bodyid[ground] != 0:
                    continue
                body = self.contact_wheel_names.get(robot)
                if body in contacts:
                    contacts[body] |= contact.dist <= 0
                    force = np.zeros(6)
                    mj.mj_contactForce(m, d, index, force)
                    # Margin contacts can carry load at positive distance. The
                    # solver's force, rather than penetration, measures support.
                    load = max(0.0, float(force[0]))
                    normal[body] += load
                    if contact.dist > 0:
                        positive_gap_normal[body] += load
        try:
            ground = float(self.ground_height(d.qpos[None, :2])[0])
        except ValueError:
            ground = None
        cmd = None if self.last_record is None else self.last_record["command"].tolist()
        result = dict(
            simulation_time_s=float(d.time),
            steps=self.execution.tick,
            resets=self.reset_count,
            adopted_command=cmd,
            vx_world=float(velocity[3]),
            vy_world=float(velocity[4]),
            vx=float(velocity[3:] @ flu[:, 0]),
            vy=float(velocity[3:] @ flu[:, 1]),
            yaw=float(velocity[:3] @ flu[:, 2]),
            height=None if ground is None else float(d.qpos[2] - ground),
            root_z=float(d.qpos[2]),
            ground_z=ground,
            roll=float(roll),
            pitch=float(pitch),
            contact_geometric_right=contacts["left_wheel"],
            contact_geometric_left=contacts["right_wheel"],
            normal_force_geometric_right_N=normal["left_wheel"],
            normal_force_geometric_left_N=normal["right_wheel"],
            positive_gap_normal_force_geometric_right_N=positive_gap_normal["left_wheel"],
            positive_gap_normal_force_geometric_left_N=positive_gap_normal["right_wheel"],
            q=d.qpos[self.qids].tolist(),
            dq=d.qvel[self.vids].tolist(),
            raw=None if self.last_record is None else self.last_record["raw"].tolist(),
            requested=self.execution.requested.tolist(),
            adopted=self.execution.core.adopted.tolist(),
            motor=self.execution.motor.tolist(),
            NET=self.execution.NET.tolist(),
            position_xy=d.qpos[:2].tolist(),
            spawn=self.spawn,
            terrain="flat" if self.terrain is None else self.terrain.region(d.qpos[:2]),
            solver_profile=self.solver_readback["version"],
            owner="web" if getattr(self, "web_owner", False) else "keyboard",
        )
        if self.playback_controller is not None:
            result.update(self.playback_controller.telemetry())
        return result

    def trace(self):
        if not self.records:
            return {}
        return {key: np.array([row[key] for row in self.records]) for key in self.records[0]}

    def close(self):
        if self.playback_controller is not None:
            self.playback_controller.close()
        self.data = None
        self.model = None
