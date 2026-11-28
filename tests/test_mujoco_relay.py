"""CPU C/V4 and input consumers for the shared MuJoCo relay; no mj_step."""

import ctypes as C

import pytest
import torch

from native_stand.simulation.jump_build import build
from native_stand.simulation.jump_relay_execution import RelayDrive
from native_stand.simulation.jump_shared_c import Frame
from native_stand.simulation.mujoco_relay import HostControl, NativeControls

FROZEN_TEST_SCOPE = "PORTABLE"


def fit():
    names = [f"p{i}" for i in range(13)]
    values = [1.0, 0.1, 0.2, 4.0, 6.0, 1.0, -1.0, 2.0, 3.0, 0.4, 0.0, 0.0, 0.0]
    row = dict(
        parameters=dict(zip(names, values, strict=True)),
        effective_observer={
            "transport_ms": 8,
            "q_age_ms": 2,
            "v_age_ms": 4,
            "q_reference": [0.0, 0.0],
            "velocity_tau_ms": 3.0,
        },
    )
    return dict(parameter_names=names, sides={"L": row, "R": row})


def test_host_motor_abi_and_continuous_v4_across_both_owners(tmp_path):
    binding = build(tmp_path / "control.so")
    drive = RelayDrive(
        fit(),
        binding,
        tmp_path / "unused",
        1,
        "cpu",
        [40.0, 40.0, 4.8, 40.0, 40.0, 4.8],
        control_factory=HostControl,
    )
    q = torch.tensor([[0.21, 0.23, 0.0, -0.57, 0.54, 0.0]])
    dq = torch.zeros_like(q)
    drive.fresh_episode(q, dq, torch.ones(1, 1))
    drive.command = torch.tensor([[2.0, 0.0, 0.34]])
    sample = dict(
        length=torch.tensor([[0.28, 0.28]]),
        omega=torch.zeros(1, 3),
        gravity=torch.tensor([[0.0, -1.0, 0.0]]),
    )
    queue = drive.leg.queue
    sensor = drive.packet
    outputs = []
    for tick in range(780):
        if tick % 10 == 0:
            drive.jump_owned = 40 <= tick < 740
            target = q.clone()
            target[:, [2, 5]] = -33.333
            target[:, 0] += 0.1 if drive.jump_owned else 0.0
            drive.submit(target)
            drive.report(torch.zeros(1, 16), q, dq)
        motor, net, extra = drive.step_relay(q, dq, sample)
        assert torch.isfinite(motor).all() and torch.isfinite(net + extra).all()
        assert (motor.abs() <= drive.caps + 1e-5).all()
        assert drive.leg.queue is queue and drive.packet is sensor
        assert drive.birth.tolist() == [0]
        if tick in (39, 40, 739, 740):
            outputs.append(drive.adopted.clone())
    assert drive.tick == 780 and drive.leg.tick == 780
    # A handover cannot empty a queue or adopt an untransported target.
    torch.testing.assert_close(outputs[0], outputs[1])
    torch.testing.assert_close(outputs[2], outputs[3])
    ops = drive.c
    packet = ops.host.inputs[0]
    direct = Frame()
    code = ops.host.lib.RLJumpMotorCommand(C.byref(packet), packet.upstream_target, C.byref(direct))
    ops.launch(5)
    assert ops.rc[0] == code == 0
    assert bytes(ops.host.frames[0]) == bytes(direct)
    with pytest.raises(ValueError, match="op5"):
        ops.launch(1)


def test_native_j_release_and_focus_loss_do_not_repeat():
    controls = NativeControls.__new__(NativeControls)
    controls.display = 1
    controls.code = 8
    controls.pending = False
    controls.window = 0
    controls.require_release = False
    controls.keys = C.create_string_buffer(32)

    class X:
        focus = 23
        held = True

        def XGetInputFocus(self, display, out, revert):
            out._obj.value = self.focus

        def XQueryKeymap(self, display, buf):
            buf.raw = bytes([0, int(self.held)] + [0] * 30)

    controls.x = X()
    controls.key(ord("j"))
    controls.sync(None)
    assert controls.jump_key
    controls.key(ord("j"))  # OS repeat while held
    controls.sync(None)
    assert controls.jump_key
    controls.x.held = False
    controls.sync(None)
    assert not controls.jump_key
    controls.x.focus = 42
    controls.x.held = True
    controls.sync(None)
    assert not controls.jump_key
