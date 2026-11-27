"""Task control adapter for the shared player loop, same ABI4 C/V4 as training."""

from collections import deque

import numpy as np
import torch

from native_stand.learning.inference import build_actor, spec_for_job

from .jump_backend import make_plant


class JumpPlayer:
    physics_dt = 0.001

    def __init__(self, plan, payload, output):
        if payload.get("output_contract", payload.get("contract")) != plan.output_contract:
            raise ValueError("Jump播放模型合同不同")
        self.plan = plan
        self.actor = (
            build_actor(spec_for_job(plan.job, plan.output_contract)).eval().requires_grad_(False)
        )
        self.actor.load_state_dict(payload["actor"], strict=True)
        self.terrain = None
        if plan.assets.get("arena_scene"):
            from .rmuc_scene import Arena

            self.terrain = Arena(plan.assets["arena_scene"])
        self.plant = make_plant(
            plan.job, output=output, charge_step=lambda n: None, terrain=self.terrain
        )
        self.execution = self.plant.execution
        self.model = self.plant.model
        self.data = self.plant.data
        self.records = deque(maxlen=10000)
        from native_stand.tasks.jump import skill_course

        self.motion_limits = (
            skill_course.reward_config(plan.job) if skill_course.stationary(plan.job) else None
        )
        self.reset()

    def reset(self):
        self.plant.initialize_case(
            dict(command=[0, 0, 0.34], leg_length_m=0.28, drop_m=0.0, jump_request_after_ms=None)
        )

    def step(self, controls):
        if self.terrain is not None:
            self.terrain.check_bounds(self.data.qpos[None, :2])
        p, e = self.plant, self.execution
        envelope = self.plan.output_contract["control"]["balance_command_envelope"]
        if abs(controls.vx) > envelope["vx_m_s"] or abs(controls.yaw) > envelope["yaw_rad_s"]:
            raise ValueError("Jump BALANCE命令超合同")
        p.command[:2] = [controls.vx, controls.yaw]
        if controls.jump_requested:
            from native_stand.tasks.jump.outcome import attempt_entry, request_phase

            if (
                controls.vx
                or controls.yaw
                or not request_phase(
                    e.c.states[0].phase, supported_attempt=attempt_entry(self.plan.job)
                )
            ):
                raise ValueError("主动Jump请求不符合该控制版本的命令或阶段条件")
            p.jump_request_after_ms = e.tick - p.episode_start_tick
            controls.jump_requested = False
        e.update([p.feedback()])
        if e.tick % 10 == 0:
            obs, valid = e.observe()
            with torch.inference_mode():
                raw = self.actor.mean(torch.tensor(obs))
            if (e.publish_raw(raw, valid) < 0).any():
                raise RuntimeError("Jump播放C拒绝raw请求")
        p.integrate_control()
        self.records.append(p.readback())
        if self.motion_limits is not None:
            from native_stand.tasks.jump.dense_reward import motion_limit_violation
            from native_stand.tasks.jump.unified_reward import UnifiedPacket

            failure = motion_limit_violation(
                p.scoring_packet(self.physics_dt, packet_type=UnifiedPacket), self.motion_limits
            )
            if failure:
                raise RuntimeError("Stationary Jump task violation: " + failure)

    def trace(self):
        return {
            name: np.asarray([r[name] for r in self.records])
            for name in ("time_s", "phase", "owner", "requested", "adopted", "motor_Nm", "NET_Nm")
        }

    def close(self):
        pass
