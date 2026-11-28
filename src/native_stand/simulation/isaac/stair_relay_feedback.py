"""Sample the Stair firmware sensor boundary from the shared V4 plant."""

import math

import torch

from native_stand.simulation.stair_cuda_control import StructBatch
from native_stand.simulation.stair_firmware import V4_MOTOR_PROXY, Feedback


class RelayFeedback:
    """Ideal INS mounted at the root link and V4 driver report proxy, not contact truth."""

    def __init__(self, env, control):
        from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul

        self.apply, self.inverse, self.mul = quat_apply, quat_apply_inverse, quat_mul
        self.env, self.control = env, control
        self.aged = StructBatch(Feedback, env.num_envs, env.device)
        like = control.feedback["q"]
        # Columns in native body axes: INS X=-X, INS Y=+Z, INS Z=+Y.
        self.mount = like.new_tensor([0, math.sqrt(0.5), math.sqrt(0.5), 0]).expand(env.num_envs, 4)
        self.forward = like.new_tensor([0, 0, -1]).expand(env.num_envs, 3)
        self.gravity = like.new_tensor(env.cfg.sim.gravity)
        self.previous_linear = like.new_zeros((env.num_envs, 3))
        self.previous_tick = control.feedback["tick"].clone()
        self.previous_tick.fill_(-1)

    def reset(self, ids):
        self.previous_tick[ids] = -1

    def sample(self, tick, command):
        env, io = self.env, self.control.feedback
        timing = env.motion_timing
        data = env.robot.data
        q = data.root_quat_w.torch
        twist = data.root_link_lin_vel_w.torch
        adjacent = self.previous_tick == tick - 5
        acceleration = torch.where(adjacent[:, None], (twist - self.previous_linear) * 200.0, 0.0)
        self.previous_linear.copy_(twist)
        self.previous_tick.fill_(tick)
        imu = self.mul(q, self.mount)
        i, j, k, w = imu.unbind(-1)
        io["quaternion"].copy_(torch.stack((w, i, j, k), -1))
        io["pitch"].copy_(torch.atan2(2 * (w * i + j * k), 2 * (w.square() + k.square()) - 1))
        io["roll"].copy_(-torch.asin((2 * (w * j - i * k)).clamp(-1, 1)))
        fwd = self.apply(q, self.forward)
        io["yaw"].copy_(torch.atan2(-fwd[:, 0], fwd[:, 1]))
        io["specific_force"].copy_(self.inverse(imu, acceleration - self.gravity))
        gx, gy, gz = self.inverse(q, data.root_ang_vel_w.torch).unbind(-1)
        io["gyro"].copy_(torch.stack((-gz, -gx, gy), -1))
        leg_q, leg_dq = timing.measurement()
        io["q"].copy_(leg_q[:, [0, 1, 3, 4]])
        io["dq"].copy_(leg_dq)
        io["dq"][:, [2, 5]] = data.joint_vel.torch[:, [env.ids[2], env.ids[5]]]
        io["torque_nm"].copy_(timing.base.motor_actual)
        io["command"].copy_(command)
        for field, value in (
            ("tick", tick),
            ("imu_tick", tick),
            ("sequence", tick // 5 + 2),
            ("imu_sequence", tick // 5 + 2),
            ("feedback_ticks", tick),
            ("feedback_mask", 0x3F),
            ("link_fresh", 1),
            ("feedback_ready", 1),
            ("driving", 1),
            ("motion_ready", 1),
            ("torque_source", V4_MOTOR_PROXY),
        ):
            io[field].fill_(value)

    def delayed_actor_frame(self, encoded):
        """Only age physical sensor columns; C still publishes the live command and previous."""
        out = self.aged
        out["q"].copy_(encoded[:, 6:10] * 1.5)
        out["dq"].copy_(encoded[:, 10:16] * 20)
        out["roll"].copy_(torch.asin(encoded[:, 3].clamp(-1, 1)))
        out["pitch"].copy_(torch.atan2(-encoded[:, 5], -encoded[:, 4]))
        out["gyro"].copy_(encoded[:, [2, 0, 1]] * encoded.new_tensor([-4, -4, 4]))
        return out
