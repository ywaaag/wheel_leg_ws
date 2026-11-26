"""GPU firmware torque boundary with a separate equivalent-spring wrench."""

import math

import torch

from native_stand.tasks.jump.relay import POLICY_MS

from .isaac.response_acceleration import response_tick
from .jump_cuda_control import CudaControl
from .jump_device_c import abi_field
from .jump_response import Response, modal, physical
from .jump_shared_c import Frame
from .jump_unified import UnifiedJump
from .recovery_isaac.execution import LEGS, WHEELS, Execution


def compensation_model(motor):
    # rl_jump_core.c final_model_nm mapping, geometric driver lf/lb/rf/rb
    # back to model right-before-left order. The wheel contribution is zero.
    lf, lb, rf, rb = motor.unbind(-1)
    zero = torch.zeros_like(lf)
    return torch.stack((-rb, rf, zero, -lb, -lf, zero), -1)


def spread_geometric(q):
    origin = math.radians(47.1033888 + 47.1080837)
    return torch.stack((origin - q[:, 3] + q[:, 4], origin + q[:, 0] + q[:, 1]), -1)


def equivalent_request(motor, compensation, scale, *, jump_owned):
    # Motion's nominal PD-only input already represents the s=1 fitted plant.
    # Both owners see the same perturbation relative to their nominal input.
    if jump_owned:
        return motor - scale * compensation
    return motor + (1.0 - scale) * compensation


class CompiledHeldResponse(Response):
    """Share the Motion tensor kernel between PD samples, leaving ABI4 PD intact."""

    def __init__(self, parameters, profiles):
        super().__init__(parameters, profiles)
        self.slots = torch.arange(128, device=parameters.device)
        self.white = parameters.new_zeros((self.n, 4))
        self.held_tick = torch.compile(
            response_tick, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

    def step(self, q, v, target, quantized=True):
        if self.tick % 5 == 0 or self.sample_color is not None:
            return super().step(q, v, target, quantized)
        slot = self.tick % 128
        result = self.held_tick(
            q,
            v,
            target,
            self.slots[slot : slot + 1],
            self.ids,
            self.qhist,
            self.vhist,
            self.queue,
            self.filtered,
            self.heldq,
            self.heldv,
            self.des,
            self.des_unclipped,
            self.actual,
            self.av,
            self.alpha,
            self.qage,
            self.vage,
            self.delay,
            self.qbias,
            self.vbias,
            self.vgain,
            self.color,
            self.qnoise,
            self.vnoise,
            self.white,
            self.strength,
            self.kp,
            self.kd,
            self.cap,
            self.ref,
            self.x,
            self.load_scale,
            pd=False,
            quantized=quantized,
        )
        self.tick += 1
        return result


class RelayDrive(Execution):
    def __init__(
        self,
        response,
        binding,
        out,
        count,
        device,
        caps,
        *,
        track_hp10=True,
        compile_response=False,
    ):
        super().__init__(
            response,
            CompiledHeldResponse if compile_response else Response,
            count,
            device=device,
            effort_caps=caps,
            track_hp10=track_hp10,
        )
        host = UnifiedJump(binding["path"], count, library_sha=binding["sha256"])
        self.c = CudaControl(host, out, self.device)
        self.leg.external_pd = self._pd
        self.scale = self.last_q.new_ones((count, 1))
        self.c_motor = self.last_q.clone()
        self.native = self.last_q.clone()
        self.extra = self.last_q.clone()
        self.motor_queue = self.leg.queue.clone()
        self.motor_actual = self.leg.actual.clone()
        self.pd_ok = torch.ones(count, dtype=torch.bool, device=device)
        self.fault = torch.zeros_like(self.pd_ok)
        self.jump_owned = False

    def fresh_episode(self, q, dq, scale):
        # Nominal V4 initializes the device history from current measured q/dq.
        # Only episode reset may seed these queues, never a policy handover.
        self.leg.cap.fill_(40.0)
        self.reset(self.ids, q, dq)
        self.scale.copy_(scale)
        self.leg.cap.fill_(torch.inf)
        self.motor_queue.copy_(self.leg.queue)
        self.motor_actual.copy_(self.leg.actual)
        for value in (self.c_motor, self.native, self.extra):
            value.zero_()
        self.pd_ok.fill_(True)
        self.fault.zero_()

    def capture_approach_frame(self):
        # Keep causal V4 and sensor/target rings with their logical clock.
        # The op-5 C motor function is stateless; the next PD sample fills
        # its input again from the restored execution and real physics.
        frame = self.state_dict()
        for name in ("q", "dq", "command"):
            frame["tensors"].pop(name, None)
        return frame

    def restore_approach_rows(self, frame, rows):
        """Restore just failed rows, rebasing their history to the live world clock."""
        delta = self.tick - frame["tick"]
        if delta < 0 or delta % POLICY_MS or frame["n"] != self.n:
            raise ValueError("Jump relay frame must align to the live policy clock")
        original = frame["tensors"]
        for name in (
            "raw",
            "range_request",
            "requested",
            "adopted",
            "motor",
            "NET",
            "wheel_PD",
            "wheel_raw",
            "last_q",
            "last_dq",
            "effective_packet_age",
            "hp_low",
            "hp_power",
            "hp_count",
            "scale",
            "c_motor",
            "native",
            "extra",
            "pd_ok",
            "fault",
        ):
            getattr(self, name).index_copy_(0, rows, original[name].index_select(0, rows))
        for name in ("request_tick", "adopted_origin", "birth", "observed_tick"):
            values = original[name].index_select(0, rows)
            rebase = torch.where(values >= 0, values + delta, values)
            getattr(self, name).index_copy_(0, rows, rebase)
        for name in (
            "targets",
            "origins",
            "wheel_queue",
            "motors",
            "NETs",
            "motor_queue",
            "packet",
            "qhistory",
            "dqhistory",
            "target_policy_history",
            "motor_policy_history",
        ):
            buffer = getattr(self, name)
            offsets = delta if len(buffer) == 128 else delta // POLICY_MS
            values = original[name].index_select(1, rows)
            if name == "origins":
                values.add_(delta)
            buffer.index_copy_(1, rows, values.roll(offsets, dims=0))
        pairs = (rows[:, None] * 2 + self.columns.new_tensor([0, 1])).flatten()
        for name in ("theta", "omega", "motor_actual"):
            getattr(self, name).index_copy_(0, pairs, original[name].index_select(0, pairs))
        for name in ("filtered", "heldq", "heldv", "des", "des_unclipped", "actual", "color"):
            getattr(self.leg, name).index_copy_(0, pairs, frame["leg"][name].index_select(0, pairs))
        for name in ("qhist", "vhist", "queue"):
            values = frame["leg"][name].index_select(1, pairs)
            getattr(self.leg, name).index_copy_(1, pairs, values.roll(delta, dims=0))

    def prewarm_held_response(self):
        if not isinstance(self.leg, CompiledHeldResponse):
            return
        # Prime compilation before sampling without changing V4 or RNG state.
        with torch.inference_mode(), torch.random.fork_rng(devices=[self.device]):
            frame = self.capture_approach_frame()
            self.leg.tick = 1
            self.leg.step(self.pair(self.last_q), self.pair(self.last_dq), self.pair(self.adopted))
            self.load_state_dict(frame)

    def _pd(self, held_q, held_dq, _):
        s = self.sample
        ops = self.c
        ops.set_input("q", self.unpair(held_q)[:, LEGS] + self.bias)
        dq = self.dq.clone()
        dq[:, LEGS] = self.unpair(held_dq)[:, LEGS]
        ops.set_input("dq", dq)
        ops.set_input("leg_length", s["length"].flip(-1))
        ops.set_input("leg_spread", spread_geometric(self.q))
        ops.set_input("gyro", s["omega"])
        ops.set_input("gravity", s["gravity"])
        ops.set_input("upstream_target", self.adopted)
        ops.set_input("command", self.command)
        ops.launch(5, self.tick)
        self.pd_ok &= ops.rc == 0
        motor_field = "final_model_nm" if self.jump_owned else "limited_nm"
        self.c_motor.copy_(abi_field(ops.frames, Frame, motor_field))
        comp = compensation_model(abi_field(ops.frames, Frame, "compensation_motor_nm").float())
        equivalent = equivalent_request(self.c_motor, comp, self.scale, jump_owned=self.jump_owned)
        return self.pair(equivalent)

    def step_relay(self, q, dq, sample):
        t = self.tick
        self.q, self.dq, self.sample = q, dq, sample
        equivalent, net = super().step(q, dq, fault_mask=self.fault)
        # Same modal response, sensor clock and transport for the two summands.
        # The actuator only receives the capped C motor contribution. The
        # differential reproduces the Gate 1 equivalent input at the plant.
        self.motor_queue[t % 128] = modal(self.pair(self.c_motor))
        self.motor_actual.add_(
            self.leg.alpha
            * (self.motor_queue[(t - self.leg.delay) % 128, self.leg.ids] - self.motor_actual)
        )
        filtered_motor = self.unpair(physical(self.motor_actual))
        self.native.copy_(filtered_motor.clamp(-self.caps, self.caps))
        self.native[:, WHEELS] = equivalent[:, WHEELS]
        # Subtract the linear motor component before its final output clamp,
        # so a modal overshoot of the electrical channel cannot enter NET.
        self.extra.copy_(equivalent - filtered_motor)
        self.extra[:, WHEELS] = 0.0
        # Motion nominal remains PD-only; spring DR stays active across both
        # owner changes and previously transported contributions decay normally.
        return self.native, net, self.extra
