"""CPU C/V4 and input consumers for the shared MuJoCo relay; no mj_step."""

import ctypes as C
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_stand.simulation.jump_build import build
from native_stand.simulation.jump_relay_execution import RelayDrive
from native_stand.simulation.jump_shared_c import Frame
from native_stand.simulation.mujoco_relay import (
    HostControl,
    HostRelayDrive,
    MujocoWorld,
    NativeControls,
    _pack_measurement,
)
from native_stand.simulation.playback_panel import WebControls
from native_stand.simulation.relay_playback import RelayPlayer
from native_stand.simulation.rmuc_scene import Arena
from native_stand.tasks.motion.encoding import encode_task

FROZEN_TEST_SCOPE = "PORTABLE"


def test_measurement_snapshot_keeps_cpu_values_and_owns_readback():
    qpos = np.arange(7.0)
    velocity = np.arange(11.0, 17.0)
    force = np.array([27.0, 35.0])
    sample = _pack_measurement(
        qpos,
        velocity,
        np.array([0.1, 0.2, 0.3]),
        np.array([0.0, -1.0, 0.0]),
        np.array([-0.1, 0.6, 0.1]),
        [0.29, 0.30],
        force,
        [0.001, 0.002],
        0.11,
    )
    qpos.fill(np.nan)
    velocity.fill(np.nan)
    force.fill(np.nan)
    assert sample["root"].tolist() == [[0, 1, 2, 4, 5, 6, 3, 14, 15, 16, 11, 12, 13]]
    assert sample["normal"].tolist() == [[27, 35]]
    assert sample["ground_z"].tolist() == pytest.approx([0.11])
    assert all(value.dtype == torch.float32 and value.is_contiguous() for value in sample.values())


def test_cached_rm_loads_only_solved_main_wheel_contacts_in_order():
    world = MujocoWorld.__new__(MujocoWorld)
    contacts = SimpleNamespace(
        geom=np.array([[-1, 2], [1, -1], [0, -1], [-1, 1], [1, 2], [-1, 2], [2, -1], [1, 3]]),
        flex=np.array([[7, -1], [-1, 7], [-1, 7], [7, -1], [-1, -1], [8, -1], [-1, 7], [-1, -1]]),
        efc_address=np.array([4, 8, 12, -1, 16, 20, 24, 28]),
    )
    world.data = SimpleNamespace(ncon=8, contact=contacts)
    world.model = object()
    world.terrain = Arena.__new__(Arena)
    world.terrain.flex_id = 7
    world.terrain.border_ids = frozenset({3})
    world._wheel_slot_by_geom = np.array([-1, 0, 1])
    world._contact_force, world.normal = np.empty(6), np.zeros(2)
    solved = []

    def read_force(model, data, index, force):
        assert model is world.model and data is world.data
        solved.append(index)
        force[:] = [3.0, 4.0, 0, 0, 0, 0] if index == 0 else [5.0, 1.0, 0, 0, 0, 0]

    world.mj = SimpleNamespace(mj_contactForce=read_force)
    world._read_rm_wheel_contacts()
    assert solved == [0, 1, 6, 7]
    np.testing.assert_array_equal(world.normal, [10.0, 8.0])


@pytest.mark.parametrize("exit_path", ["normal", "manual", "pose", "invalid"])
def test_stair_c_handoff_uses_real_v4_adoption_and_resumes_jump_history(tmp_path, exit_path):
    from native_stand.simulation.playback import Controls, run_loop
    from native_stand.simulation.stair_live_firmware import StairProtectionExit

    drive = RelayDrive(
        fit(),
        build(tmp_path / "control.so"),
        tmp_path / "unused",
        1,
        "cpu",
        [40.0, 40.0, 4.8, 40.0, 40.0, 4.8],
        track_hp10=False,
        control_factory=HostControl,
    )
    q = torch.tensor([[0.21, 0.23, 0.0, -0.57, 0.54, 0.0]])
    dq = torch.zeros_like(q)
    target = q + torch.tensor([[0.05, 0.02, 2.0, -0.02, -0.03, 2.0]])
    sample = dict(
        length=torch.full((1, 2), 0.28),
        omega=torch.zeros(1, 3),
        gravity=torch.tensor([[0.0, -1.0, 0.0]]),
        root=torch.zeros(1, 13),
        ground_z=torch.tensor([0.11]),
        COMv=torch.zeros(1, 3),
        tilt=torch.zeros(1, 2),
        normal=torch.zeros(1, 2),
        clearance=torch.zeros(1, 2),
    )
    sample["root"][0, 2] = 0.43
    world = SimpleNamespace(
        device="cpu",
        drive=drive,
        jump_ms=850,
        command=torch.tensor([[0.0, 0.0, 0.34]]),
        motion_height_bounds=(0.20, 0.40),
        control_fault=torch.zeros(1, dtype=torch.bool),
        _begin=lambda *, nominal: drive.fresh_episode(q, dq, torch.ones(1, 1)),
        _binding_packet=lambda: (q, dq),
        _motion_target=lambda: q,
        motion=None,
        sample=sample,
    )
    world._motion_obs = lambda: (
        torch.cat((drive.report(torch.zeros(1, 16), q, dq)[:, :22], encode_task(world.command)), 1),
        None,
    )
    published = []
    physical = []
    world.scene = SimpleNamespace(
        measured=lambda: sample,
        apply_effort=lambda motor, net: physical.append((drive.tick - 1, drive.adopted.clone())),
    )

    class ScriptedHost:
        binding = {"variant": "fixture"}
        faulted = False
        frame = None
        packet = None

        def reset(self, tick, adopted, height):
            assert tick == 0 and height == pytest.approx(0.34)
            np.testing.assert_array_equal(adopted, q[0])
            self.engaged = False

        def pd(self, env, command):
            tick = env.drive.tick
            assert drive.target_delay.item() == 0
            self.engaged = 10 <= tick < 35
            if tick == 0:
                assert command == (0, 0, 0.34)
            if tick == 10:
                assert command == (2, 0, 0.40)
            if tick >= 15:
                assert command == (0, 0, 0.25)
            if tick == 25 and exit_path == "pose":
                pose_exit = SimpleNamespace(owner=3, phase=4, fault=2, control_fault=0)
                raise StairProtectionExit(pose_exit, "stair_pose")
            if tick == 25 and exit_path == "invalid":
                raise ValueError("Invalid Stair firmware PD feedback")
            owner = "stair" if 15 <= tick < 35 else "motion"
            self.packet = (tick, owner, (0, 0, 0.25))
            self.frame = SimpleNamespace(
                adopted_now=tick in (5, 15, 35),
                blend_remaining=0,
                return_tick=35,
                phase=1 if self.engaged else 0,
            )
            return self.frame, target if tick >= 15 else q

        def publish(self, observation, motion, stair):
            published.append((drive.tick, drive.adopted.clone()))

    p = RelayPlayer.__new__(RelayPlayer)
    p._initialize(
        SimpleNamespace(assets={"solver_profile": "closure_contact_tight_v1"}),
        SimpleNamespace(actor=torch.nn.Identity()),
        world,
        manual_models={"stair": object()},
        stair_c=ScriptedHost(),
    )
    controls = Controls(model_selection="Auto")
    rings = drive.targets, drive.packet, drive.leg.queue
    run_loop(p, controls, steps=6)
    assert p.jump_block() == "stair_auto"
    controls.vx, controls.height = 2.0, 0.40
    run_loop(p, controls, steps=9)
    assert p.active_owner == "motion" and p.model_switch_block() == "stair_c_busy"
    run_loop(p, controls, steps=1)
    assert p.active_owner == "stair"
    torch.testing.assert_close(dict(physical)[15], target)
    assert p.selectable_models() == ("Motion",)
    if exit_path == "invalid":
        with pytest.raises(ValueError, match="Invalid Stair"):
            run_loop(p, controls, steps=10)
        assert drive.tick == 25
        return
    if exit_path == "normal":
        run_loop(p, controls, steps=20)
        assert p.active_owner == "motion" and controls.vx == 0 and controls.height == 0.25
        assert [x["tick"] for x in p.model_events] == [5, 15, 35]
        torch.testing.assert_close(dict(published)[30], target)
        controls.model_selection = "Motion"
        switch_tick, policy_tick, expected_height = 40, 40, 0.32
    elif exit_path == "manual":
        controls.model_selection = "Motion"
        controls.vx, controls.yaw = 2, -1
        switch_tick, policy_tick, expected_height = 20, 20, 0.32
    else:
        sample["root"][0, 2] = 0.26
        switch_tick, policy_tick, expected_height = 25, 30, 0.20
    first_adoption = policy_tick + 5
    run_loop(p, controls, steps=first_adoption - drive.tick)
    assert drive.target_delay.item() == 5 and p.handover.count == 1
    torch.testing.assert_close(dict(physical)[switch_tick], target)
    assert (controls.vx, controls.yaw, controls.height) == pytest.approx((0, 0, expected_height))
    assert p.motion_handoff["tick"] == switch_tick
    assert p.motion_handoff["measured_height_m"] == pytest.approx(
        0.15 if exit_path == "pose" else 0.32
    )
    if exit_path == "pose":
        assert p.stair_exit["reason"] == "stair_pose"
    run_loop(p, controls, steps=1)
    assert p.active_owner == "motion" and p._adopted_command == pytest.approx(
        (0, 0, expected_height)
    )
    assert not controls.paused and p.resets == 1
    run_loop(p, controls, steps=43)
    assert p.jump_block() is None
    assert all(
        a is b for a, b in zip(rings, (drive.targets, drive.packet, drive.leg.queue), strict=True)
    )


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


@pytest.mark.parametrize("drive_class", [RelayDrive, HostRelayDrive])
def test_host_motor_abi_and_continuous_v4_across_both_owners(tmp_path, drive_class):
    binding = build(tmp_path / "control.so")
    drive = drive_class(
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


def test_rm_models_switch_on_v4_adoption_without_resetting_world_or_history(tmp_path):
    from native_stand.tasks.motion.action_contract import ActionDecoder
    from native_stand.tasks.motion.spec import CenterSpec

    drive = RelayDrive(
        fit(),
        build(tmp_path / "control.so"),
        tmp_path / "unused",
        1,
        "cpu",
        [40.0, 40.0, 4.8, 40.0, 40.0, 4.8],
        track_hp10=False,
        control_factory=HostControl,
    )
    q = torch.tensor([[0.21, 0.23, 0.0, -0.57, 0.54, 0.0]])
    dq = torch.zeros_like(q)
    sample = dict(
        length=torch.tensor([[0.28, 0.28]]),
        omega=torch.zeros(1, 3),
        gravity=torch.tensor([[0.0, -1.0, 0.0]]),
        root=torch.zeros(1, 13),
        COMv=torch.zeros(1, 3),
        tilt=torch.zeros(1, 2),
        normal=torch.zeros(1, 2),
        clearance=torch.zeros(1, 2),
    )
    world = MujocoWorld.__new__(MujocoWorld)
    sample["root"][0, 2] = 0.34
    world.__dict__.update(
        device="cpu",
        drive=drive,
        jump_ms=850,
        command=torch.tensor([[0.0, 0.0, 0.34]]),
        terrain=SimpleNamespace(
            config={"version": "RM"},
            spawns={"flat": [0, 0]},
            default_spawn="flat",
            region=lambda _xy: "RM",
        ),
        motion_height_bounds=(0.20, 0.40),
        control_fault=torch.zeros(1, dtype=torch.bool),
        _begin=lambda *, nominal, spawn: drive.fresh_episode(q, dq, torch.ones(1, 1)),
        _binding_packet=lambda: (q, dq),
        sample=sample,
        action_scale=torch.tensor([[1.5, 1.5, 80.0] * 2]),
        action_cap=torch.tensor([[1.5, 1.5, 80.0] * 2]),
    )
    center = CenterSpec(
        hip_above_root_m=0.035,
        wheel_radius_m=0.06,
        equivalent_upper_m=0.20,
        equivalent_lower_m=0.20,
        hip_zero_deg=47.1,
        active_zero_deg=47.1,
        support_offset_rad=(0.02, 0.03, -0.02, 0.03),
        height_range_m=(0.20, 0.40),
        height_command_m=0.34,
    )
    world.decoder = ActionDecoder("fixture", center, 0.50, 80.0)
    world.height = torch.tensor([0.34])
    world.leg_center = center.centers(world.height)
    mean = torch.tensor([[0.1, 0.2, 0.03, -0.1, 0.2, 0.03]])
    world.motion_center = world.decoder.decode(torch.zeros_like(mean), world.height)[
        "requested_target"
    ]
    world.motion_scale = mean.new_tensor([0.5, 0.5, 80.0] * 2)
    motion_seen, jump_seen = [], []

    def motion_mean(obs):
        motion_seen.append(obs.clone())
        return mean

    def jump_mean(obs):
        jump_seen.append(obs.clone())
        return torch.zeros_like(mean)

    world.motion = SimpleNamespace(mean=motion_mean)
    physics = []
    world.scene = SimpleNamespace(
        measured=lambda: sample, apply_effort=lambda motor, net: physics.append(drive.tick)
    )
    world._motion_obs = lambda: (
        torch.cat((drive.report(torch.zeros(1, 16), q, dq)[:, :22], encode_task(world.command)), 1),
        None,
    )
    inputs = {}
    targets = {role: q + delta for role, delta in (("stair", 0.1), ("recovery", 0.2))}

    def actor(role):
        def infer(packet):
            inputs[role] = packet["student_actor"].clone()
            return targets[role]

        return infer

    p = RelayPlayer.__new__(RelayPlayer)
    p._initialize(
        SimpleNamespace(
            assets=dict(
                relay_inputs="fixture",
                relay_manual_models=targets,
                solver_profile="closure_contact_tight_v1",
            ),
            job=SimpleNamespace(control=SimpleNamespace(height_command_m=0.34)),
            output_contract={},
        ),
        SimpleNamespace(actor=torch.nn.Identity(), mean=jump_mean),
        world,
        manual_models={role: actor(role) for role in targets},
    )
    key = WebControls(p)
    rings = (drive.targets, drive.packet, drive.leg.queue, p.handover.history.frames)

    def sync():
        key.next_read = key.next_publish = 0
        key.sync(p)

    def advance(to):
        while drive.tick < to:
            sync()
            p.step(key)

    key.plan.apply({"model_selection": "Stair", "vx": 1.0})
    sync()
    assert key.paused and not p.active_owner and drive.tick == 0
    key.plan.apply({"paused": False})
    advance(5)
    assert not p.active_owner and p.handover.owner == "stair"
    advance(6)
    assert p.telemetry()["owner"] == "stair"
    assert p.telemetry()["adopted_command"] == [0.0, 0.0, 0.25]
    torch.testing.assert_close(drive.adopted, targets["stair"])
    assert inputs["stair"][0, 22:].tolist() == [0, 0, 0.5, 0, 1, 0, 1, 0, 0]
    assert not key.plan.apply({"jump": True})["jump_accepted"]
    key.plan.apply({"model_selection": "Recovery"})
    advance(15)
    assert p.active_owner == "stair" and p.handover.owner == "recovery"
    previous = inputs["recovery"][0, 16:22]
    torch.testing.assert_close(previous[:4], targets["stair"][0, [0, 1, 3, 4]] / 1.5)
    torch.testing.assert_close(previous[4:], targets["stair"][0, [2, 5]] / 100)
    torch.testing.assert_close(
        inputs["recovery"][0, 22:], q.new_tensor([0, 0, 0.68, 0, 1, 0, 1, 0, 0])
    )
    advance(16)
    assert p.telemetry()["owner"] == "recovery"
    key.plan.apply({"model_selection": "Motion"})
    advance(61)
    assert p.active_owner == "motion" and p.jump_block() is None
    key.plan.apply({"height": 0.25})
    advance(75)
    assert p.telemetry()["adopted_command"][2] == pytest.approx(0.34)
    assert motion_seen[-1][0, 24].item() == pytest.approx(0.50)
    advance(76)
    assert p.telemetry()["adopted_command"][2] == 0.25
    torch.testing.assert_close(
        drive.adopted, world.decoder.decode(mean, torch.tensor([0.25]))["requested_target"]
    )
    assert drive.command[0, 2].item() == pytest.approx(0.34)
    sync()
    assert key.plan.apply({"jump": True})["jump_accepted"]
    advance(87)
    assert p.active_owner == "jump"
    torch.testing.assert_close(jump_seen[0][0, 112], torch.tensor(0.68))
    assert p.telemetry()["adopted_command"][2] == 0.34
    with pytest.raises(ValueError, match="Jump 接管"):
        key.plan.apply({"model_selection": "Recovery"})
    with pytest.raises(ValueError, match="回切期间"):
        key.plan.apply({"height_step_cm": 1})
    advance(937)
    assert p.active_owner == "motion"
    assert p.telemetry()["adopted_command"][2] == 0.25
    with pytest.raises(ValueError, match="回切"):
        key.plan.apply({"model_selection": "Stair"})
    advance(961)
    assert p.jump_block() is None and p.resets == 1
    assert [(e["tick"], e["owner"]) for e in p.model_events] == [
        (5, "stair"),
        (15, "recovery"),
        (25, "motion"),
        (85, "jump"),
        (935, "motion"),
    ]
    assert all(
        a is b
        for a, b in zip(
            rings,
            (drive.targets, drive.packet, drive.leg.queue, p.handover.history.frames),
            strict=True,
        )
    )
    assert physics == list(range(1, 962))
