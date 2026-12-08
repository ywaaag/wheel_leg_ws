"""Use archived Stair C over the live vM1 V4 feedback, without a second FIFO."""

import math

import numpy as np
import torch

from . import stair_firmware as fw

C_FIELDS = (
    "tick",
    "phase",
    "owner",
    "fault",
    "control_fault",
    "can_enter",
    "anchored",
    "request",
    "loaded_ms",
    "load_geometric_L_N",
    "load_geometric_R_N",
    "tread_estimate_0_m",
    "tread_estimate_1_m",
    "support_suspended",
    "blend_remaining",
    "cmd_vx",
    "cmd_yaw",
    "cmd_h",
    "adopted_height_m",
    "adopted_sequence",
    "adopted_now",
)


class FirmwareProbe:
    def __init__(self, library, player):
        self.c = fw.Controller(library, 1)
        self.mount = np.array([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
        self.previous_linear = None
        self.frame = None
        self.packet = None
        self.packets = {}
        self.samples = []
        self.feedback = fw.Feedback()
        self.c.reset(0, tick=0, sequence=1, height=0.34, adopted=player.execution.core.adopted)
        # C's 5 ms publication delay and 3-packet blend already apply.
        player.execution.timing["target_nominal_ms"] = 0

    def before(self, player, command):
        t = player.execution.tick
        if t % 5:
            return
        d = player.data
        r = d.xmat[player.robot_body].reshape(3, 3)
        imu = np.empty(4)
        player.mj.mju_mulQuat(imu, d.xquat[player.robot_body], self.mount)
        qw, qx, qy, qz = imu
        imu_rot = np.empty(9)
        player.mj.mju_quat2Mat(imu_rot, imu)
        linear = d.qvel[:3].copy()
        acc = (
            (linear - self.previous_linear) * 200
            if self.previous_linear is not None
            else linear * 0
        )
        self.previous_linear = linear
        gx, gy, gz = r.T @ d.cvel[player.robot_body, :3]
        q, dq = (value[0].numpy().copy() for value in player.execution.measurement())
        dq[[2, 5]] = d.qvel[player.vids[[2, 5]]]
        f = self.feedback
        f.tick = f.imu_tick = t
        f.sequence = f.imu_sequence = t // 5 + 2
        f.feedback_ticks[:] = [t] * 6
        f.feedback_mask = 63
        f.link_fresh = f.feedback_ready = f.driving = f.motion_ready = 1
        f.torque_source = fw.V4_MOTOR_PROXY
        f.pitch = math.atan2(2 * (qw * qx + qy * qz), 2 * (qw * qw + qz * qz) - 1)
        f.roll = -math.asin(float(np.clip(2 * (qw * qy - qx * qz), -1, 1)))
        f.yaw = math.atan2(r[0, 2], -r[1, 2])
        f.gyro[:] = [-gz, -gx, gy]
        f.quaternion[:] = imu
        f.specific_force[:] = imu_rot.reshape(3, 3).T @ (acc - player.model.opt.gravity)
        f.q[:], f.dq[:] = q[[0, 1, 3, 4]], dq
        f.torque_nm[:] = player.execution.motor
        f.command[:] = command
        self.frame = a = self.c.pd(0, f)
        self.samples.append(
            (
                t,
                a.phase,
                a.owner,
                a.fault,
                a.control_fault,
                a.can_enter,
                a.anchored,
                a.request,
                a.loaded_ms,
                *a.load_estimate,
                *a.tread_estimate,
                a.support_suspended,
                a.blend_remaining,
                *command,
                a.adopted_height_m,
                a.adopted_sequence,
                a.adopted_now,
            )
        )
        if a.owner not in (fw.MOTION_OWNER, fw.STAIR_OWNER) or a.fault or a.control_fault:
            return
        if a.adopted_now:
            self.packet = self.packets[a.adopted_sequence]
            if a.owner not in (fw.MOTION_OWNER, fw.STAIR_OWNER) or self.packet["role"] != (
                "Stair" if a.owner == fw.STAIR_OWNER else "Motion"
            ):
                raise ValueError("Archived C adoption did not match its published owner")
        player.execution.submit(np.asarray(a.target, np.float32), tag=self.packet)

    @torch.inference_mode()
    def select(self, player, observation, motion, stair, command):
        aged = fw.Feedback.from_buffer_copy(self.feedback)
        aged.q[:] = observation[6:10] * 1.5
        aged.dq[:] = observation[10:16] * 20
        aged.roll = math.asin(float(np.clip(observation[3], -1, 1)))
        aged.pitch = math.atan2(-observation[5], -observation[4])
        aged.gyro[:] = observation[[2, 0, 1]] * [-4, -4, 4]
        inp = self.c.observation(0, aged=aged)
        obs = np.asarray(inp.observation).copy()
        previous = np.asarray(self.frame.target)
        np.testing.assert_allclose(
            obs[16:22],
            previous[[0, 1, 3, 4, 2, 5]] / [1.5, 1.5, 1.5, 1.5, 100, 100],
            atol=3e-6,
            rtol=0,
        )
        role = "Stair" if inp.actor == fw.STAIR_ACTOR else "Motion"
        x = torch.from_numpy(obs[None])
        physical = None
        if role == "Stair":
            actual, logits = stair.mean_and_logits(x)
            raw, physical = logits[0].tanh().numpy(), actual[0].numpy()
        else:
            raw = motion.mean(x)[0].numpy()
        t = player.execution.tick
        self.c.publish(0, inp, output_tick=t + 5, mean=raw, stair_physical=physical)
        self.packets[inp.sequence] = dict(
            seq=inp.sequence,
            tick=t,
            role=role,
            command=[float(command[0]), float(command[1]), float(obs[24] * 0.5)]
            if role == "Motion"
            else [0, 0, 0.25],
        )
        return role, obs, raw, previous.copy(), self.packet
