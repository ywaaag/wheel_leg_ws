"""Adapter for the archived Stair C host in the shared MuJoCo player."""

import ctypes as C
import math
from pathlib import Path

import numpy as np
import torch

from native_stand.artifacts.io import file_sha256, read_json
from native_stand.tasks.motion.encoding import LEGS, WHEELS

from . import stair_firmware as fw

IDLE, ACTIVE, RETURN, STOPPED = 0, 1, 2, 4
LQR_OWNER, POSE_FAULT = 0, 2
HOLD_COMMAND = (0.0, 0.0, 0.25)
PREVIOUS_COLUMNS = (*LEGS, *WHEELS)


class StairProtectionExit(ValueError):
    """C deliberately released ownership on a valid pose/eligibility readback."""

    def __init__(self, frame, reason):
        self.readback = dict(
            reason=reason,
            owner=int(frame.owner),
            phase=int(frame.phase),
            fault=int(frame.fault),
            control_fault=int(frame.control_fault),
        )
        super().__init__(f"Stair C 姿态保护退出：{reason}")


def verified_path(ref):
    path = Path(ref["path"]).resolve(strict=True)
    if file_sha256(path) != ref["sha256"]:
        raise ValueError(f"Stair C SHA 不同: {path}")
    return path


def bind_host(selected):
    manifest = read_json(verified_path(selected))
    variant = selected["variant"]
    if manifest.get("version") != "stair_c_b2_offline_diagnostics_v1":
        raise ValueError("需要已归档的 Stair C B2 候选清单")
    if variant == "bstar":
        host, receipt, commit = (
            manifest["bstar_host"],
            manifest["bstar_receipt"],
            manifest["bstar_firmware_commit"],
        )
    elif variant in ("b2-low", "b2-combined"):
        rows = [row for row in manifest["compiled"] if row["id"] == variant]
        if len(rows) != 1:
            raise ValueError(f"Stair C 清单没有唯一的 {variant}")
        host, receipt, commit = (
            rows[0]["analysis_binding"]["host"],
            rows[0]["analysis_binding"]["host_receipt"],
            rows[0]["firmware_commit"],
        )
    else:
        raise ValueError(f"Stair C 不支持版本 {variant}")
    library = verified_path(host)
    record = read_json(verified_path(receipt))
    profile = record["experiment_profile"]
    if (
        record["firmware_commit"] != commit
        or record["library_sha256"] != host["sha256"]
        or record["bridge_sha256"] != file_sha256(fw.BRIDGE)
        or (
            profile["support_window_ms"],
            profile["support_min_ms"],
            profile["approach_command_min_vx_mps"],
            record["approach_operator"],
        )
        != (160, 150, 1.20, "vx_cmd > min_vx")
        or record["flash_ready"] is not False
    ):
        raise ValueError("Stair C host ABI 来源、交回窗或准入合同不同")
    return dict(
        variant=variant,
        commit=commit,
        host={"path": str(library), "sha256": host["sha256"]},
        receipt=receipt,
        window_ms=160,
        minimum_ms=150,
        command_gt_m_s=1.20,
    )


class Firmware:
    """The C result supplies adopted targets. Contact truth never enters this adapter."""

    def __init__(self, binding, decoder):
        self.binding = binding
        self.c = fw.Controller(verified_path(binding["host"]), 1)
        if [self.c.lib.stair_bridge_size(i) for i in range(4)] != [1004, 192, 148, 160]:
            raise ValueError("Stair C B2 host ABI 大小不同")
        self._check_decoder(decoder)
        self.mount = np.array([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
        self.feedback = fw.Feedback()
        self.frame = None

    def _check_decoder(self, decoder):
        decode = self.c.lib.RLMotion31DecodeOutput
        arr = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
        decode.argtypes, decode.restype = [arr, C.c_float, arr], C.c_int
        probe = np.vstack((np.zeros(6), np.eye(6), -np.eye(6))).astype(np.float32)
        result = np.empty_like(probe)
        for height in np.linspace(0.20, 0.40, 21):
            for action, output in zip(probe, result, strict=True):
                if decode(action, height, output):
                    raise ValueError("Stair C 拒绝 Motion050 解码核验")
            expected = decoder.decode(torch.from_numpy(probe), torch.full((len(probe),), height))[
                "requested_target"
            ]
            if not np.allclose(result, expected.numpy(), atol=2e-6, rtol=0):
                raise ValueError("Stair C 的 Motion050 中心、通道或输出尺度不同")

    def reset(self, tick, adopted, height):
        self.c.reset(0, tick=tick, sequence=tick // 5 + 1, height=height, adopted=adopted)
        self.frame = self.previous_linear = self.pending = self.packet = None

    @property
    def engaged(self):
        return self.frame is not None and self.frame.phase in (ACTIVE, RETURN)

    @property
    def faulted(self):
        a = self.frame
        return a is not None and (
            a.phase == STOPPED
            or a.fault
            or a.control_fault
            or a.owner not in (fw.MOTION_OWNER, fw.STAIR_OWNER)
        )

    def pd(self, world, command):
        t, drive = world.drive.tick, world.drive
        d, root, mj = world.data, world.root, world.mj
        body = d.xmat[root].reshape(3, 3)
        imu = np.empty(4)
        axes = np.empty(9)
        mj.mju_mulQuat(imu, d.xquat[root], self.mount)
        mj.mju_quat2Mat(axes, imu)
        qw, qx, qy, qz = imu
        linear = d.qvel[:3].copy()
        acceleration = (
            (linear - self.previous_linear) * 200
            if self.previous_linear is not None
            else linear * 0
        )
        self.previous_linear = linear
        gx, gy, gz = body.T @ d.cvel[root, :3]
        f = self.feedback
        f.tick = f.imu_tick = t
        f.sequence = f.imu_sequence = t // 5 + 2
        f.feedback_ticks[:] = (t,) * 6
        f.feedback_mask = 63
        f.link_fresh = f.feedback_ready = f.driving = f.motion_ready = 1
        f.torque_source = fw.V4_MOTOR_PROXY
        f.pitch = math.atan2(2 * (qw * qx + qy * qz), 2 * (qw * qw + qz * qz) - 1)
        f.roll = -math.asin(float(np.clip(2 * (qw * qy - qx * qz), -1, 1)))
        f.yaw = math.atan2(body[0, 2], -body[1, 2])
        f.gyro[:] = (-gz, -gx, gy)
        f.quaternion[:] = imu
        f.specific_force[:] = axes.reshape(3, 3).T @ (acceleration - world.model.opt.gravity)
        q = drive.unpair(drive.leg.heldq)[0]
        dq = drive.unpair(drive.leg.heldv)[0].numpy()
        wheels = list(WHEELS)
        dq[wheels] = d.qvel[world.vids[wheels]]
        f.q[:], f.dq[:] = q[list(LEGS)].numpy(), dq
        f.torque_nm[:] = drive.native[0].numpy()
        f.command[:] = command
        self.frame = a = self.c.pd(0, f)
        if self.faulted:
            if not a.control_fault:
                if (a.owner, a.phase, a.fault) == (LQR_OWNER, IDLE, 0):
                    raise StairProtectionExit(a, "motion_ineligible")
                if (a.owner, a.phase, a.fault) == (fw.INHIBITED, STOPPED, POSE_FAULT):
                    raise StairProtectionExit(a, "stair_pose")
            raise ValueError(
                f"Stair C 暂停：owner={a.owner}, phase={a.phase}, fault={a.fault}, "
                f"control_fault={a.control_fault}；请重置"
            )
        if a.adopted_now:
            owner = "stair" if a.owner == fw.STAIR_OWNER else "motion"
            if self.pending is None or (a.adopted_sequence, owner) != self.pending[:2]:
                raise ValueError("Stair C 采用序号或角色与已发布的包不同")
            self.packet = self.pending
        return a, torch.from_numpy(np.asarray(a.target).copy())[None]

    def publish(self, observation, motion, stair):
        aged = fw.Feedback.from_buffer_copy(self.feedback)
        encoded = observation[0].numpy()
        aged.q[:] = encoded[6:10] * 1.5
        aged.dq[:] = encoded[10:16] * 20
        aged.roll = math.asin(float(np.clip(encoded[3], -1, 1)))
        aged.pitch = math.atan2(-encoded[5], -encoded[4])
        aged.gyro[:] = encoded[[2, 0, 1]] * [-4, -4, 4]
        inp = self.c.observation(0, aged=aged)
        obs = np.asarray(inp.observation)
        previous = np.asarray(self.frame.target)
        scales = [1.5, 1.5, 1.5, 1.5, 100.0, 100.0]
        if not np.allclose(
            obs[16:22], previous[list(PREVIOUS_COLUMNS)] / scales, atol=3e-6, rtol=0
        ):
            raise ValueError("Stair C 的 previous 与该拍实际采用目标不同")
        x = torch.from_numpy(obs[None])
        if inp.actor == fw.STAIR_ACTOR:
            physical, logits = stair.mean_and_logits(x)
            mean, physical = logits.tanh()[0].numpy(), physical[0].numpy()
            owner, command = "stair", HOLD_COMMAND
        else:
            mean, physical = motion.mean(x)[0].numpy(), None
            owner = "motion"
            command = (float(obs[22] * 4), float(obs[23] * 4), float(obs[24] * 0.5))
        self.c.publish(0, inp, output_tick=inp.tick + 5, mean=mean, stair_physical=physical)
        self.pending = (inp.sequence, owner, command)
