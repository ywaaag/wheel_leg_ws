"""Interactive Stair routing, real command admission and playback plan contracts."""

import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from native_stand.cli import main
from native_stand.simulation import stair_manual_playback
from native_stand.simulation.playback import Controls
from native_stand.simulation.playback_panel import WebControls
from native_stand.simulation.stair_scene import STEP_NAMES, TwoStepStair
from native_stand.tasks.stair.manual_playback import ManualHandoff, ReturnGate, first_policy_tick
from native_stand.tasks.stair.motion_receive import reward_fields

FROZEN_TEST_SCOPE = "PORTABLE"


def route():
    fields = dict(reward_fields(dense=True, symmetric=True, early=True))
    fields.update(max_forward_mps=0.25, max_angular_rad_s=1.8)
    return ManualHandoff(ReturnGate(**{k: fields[k] for k in ReturnGate.__dataclass_fields__}), 5)


def sample(tick, *, wall=None, loaded=True, clear=True, rear=0.063):
    riser = np.zeros((2, 2))
    if wall is not None:
        riser[wall, 1] = 20
    return NS(
        tick=tick,
        edges=np.array([0.0, 0.5]),
        tops=np.array([0.2, 0.4]),
        wall_N=riser.sum(axis=1),
        wall_loaded_closed=np.zeros(2, bool),
        riser_N=riser,
        clear_of_second=clear,
        weight_N=180.0,
        up_N=180.0,
        top_N=np.array([[90.0, 90.0 if loaded else 0.0], [0.0, 0.0]]),
        wheel_rear=np.array([rear, rear + 0.004]),
        wheel_bottom=np.array([0.2, 0.2]),
        fore=np.array([0.025, 0.030]),
        length=np.array([0.16, 0.16]),
        z=0.45,
        pitch=0.0,
        roll=0.0,
        vx=0.0,
        vy=0.0,
        omega=0.0,
    )


def approach(s):
    s.update_pilot(100, 1.6, 0, False)
    s.observe(sample(103, wall=0))
    policy = s.stair_at
    assert s.role(policy - 10) == "Motion"
    assert s.role(policy) == "Stair" and s.owner == "Motion"
    s.adopted("Stair", policy + 5)
    return policy + 5


def test_first_adoption_window_and_actual_return_recheck():
    for tick in range(100):
        policy = first_policy_tick(tick, 5)
        assert policy % 10 == 0 and 15 <= policy + 5 - tick <= 40
    s = route()
    start = approach(s)
    for t in range(start + 1, start + 50):
        s.observe(sample(t, wall=1, clear=False))
    assert s.completed == 0 and s.owner == s.role(t) == "Stair"
    assert any(row.get("wall") == 2 and row["before_second_push"] for row in s.events)
    s.observe(sample(t + 1, wall=1, clear=False))
    assert s.role(t + 1) == "Motion" and s.command("Motion", t + 1, 0.4) == (0, 0, 0.25)

    host = stair_manual_playback.Controller.__new__(stair_manual_playback.Controller)
    host.state, host.gate = s, s.gate
    pending = stair_manual_playback.Packet(3, "Motion", t + 1, (0, 0, 0.25), None, 1 / 3)
    s.observe(sample(t + 2, wall=1, clear=False, loaded=False))
    assert not host.admit(pending, t + 6) and s.owner == "Stair"
    for tick in range(t + 3, t + 53):
        s.observe(sample(tick))
    assert not host.admit(pending, tick + 5)
    aligned = stair_manual_playback.Packet(4, "Motion", tick, (0, 0, 0.25), None, 1 / 3)
    assert host.admit(aligned, tick + 5)
    assert s.adopted("Motion", tick + 5)
    assert s.completed == 1 and s.pilot == (0, 0)


def test_manual_second_step_needs_physical_separation_fresh_stick_and_new_contact():
    s = route()
    start = approach(s)
    for t in range(start + 1, start + 51):
        s.observe(sample(t, wall=1, clear=False))
    s.adopted("Motion", t + 5)
    s.update_pilot(t + 6, 0, 0, True)
    assert s.rise_at is None  # still touching second face
    s.observe(sample(241, rear=0.1))
    s.update_pilot(241, 0, 0, True)
    assert s.rise_at is None  # margin out of the pilot's window
    s.observe(sample(243))
    s.update_pilot(243, -0.10, 0.03, False)
    assert s.command("Motion", 243, 0.4) == (-0.10, 0.03, 0.25)
    s.update_pilot(245, 0, 0, True)
    assert s.command("Motion", 250, 0.4)[2] == 0.25
    assert s.command("Motion", 500, 0.4)[2] == pytest.approx(0.325)
    assert s.command("Motion", 750, 0.4)[2] == pytest.approx(0.4)

    s.update_pilot(749, 1.5, 0, False)  # held before the rise completes
    s.update_pilot(750, 1.5, 0, False)
    s.observe(sample(751, wall=1, clear=False))
    assert not s.armed_second and s.stair_at is None
    s.update_pilot(752, 0, 0, False)
    s.update_pilot(753, 1.5, 0, False)
    s.observe(sample(754, wall=1, clear=False))
    assert not s.armed_second and s.stair_at is None
    s.update_pilot(755, -0.15, 0, False)
    s.observe(sample(756))
    s.update_pilot(756, 0, 0, False)
    s.update_pilot(757, 1.5, 0, False)
    assert s.armed_second and s.stair_at is None
    s.observe(sample(759, wall=1, clear=False))
    assert s.stair_at is not None and s.owner == "Motion"
    s.adopted("Stair", s.stair_at + 5)
    assert s.owner == "Stair" and s.completed == 1


def test_direct_selection_uses_unblended_adopted_packets_and_discards_old_route():
    s = route()
    s.observe(sample(0, loaded=False))
    host = stair_manual_playback.Controller.__new__(stair_manual_playback.Controller)
    host.state, host.gate = s, s.gate
    host.stair_task = np.zeros(9, np.float32)
    host.stair = NS(mean_and_logits=lambda _: (torch.full((1, 6), 0.2), torch.zeros((1, 6))))
    host.packet, host.blend, host.seq = None, None, 0
    core = NS(adopted=np.full(6, -0.2, np.float32), decode=lambda raw, _: raw)
    e = NS(tick=0, core=core, adopted_tag=None)
    p = NS(execution=e, actor=NS(mean=lambda _: torch.zeros((1, 6))))
    controls = Controls(vx=1.2, yaw=0.3, model_selection="Stair")
    obs = np.zeros(31, np.float32)
    host.update_pilot(p, controls)
    _, _, _, want, stair = host.select(p, obs, np.array(host.command(0, 0.34)))
    np.testing.assert_allclose(want, 0.2)
    assert host.active_model is None and s.owner == "Motion" and stair.blend_fraction == 1
    assert host.admit(stair, 5)  # no impact at all
    e.adopted_tag, e.tick = stair, 6
    host.adoption(p, controls)
    assert host.active_model == "Stair v10 u4200"
    for tick in range(7, 80):
        s.observe(sample(tick, wall=1))
    assert s.role(80) == "Stair" and s.dwell == 0

    e.tick = 80
    controls.model_selection = "Motion"
    host.update_pilot(p, controls)
    assert not host.admit(stair, 80)
    _, _, _, want, motion = host.select(p, obs, np.array(host.command(80, 0.34)))
    assert motion.command == (0, 0, 0.25) and motion.blend_fraction == 1
    np.testing.assert_array_equal(want, np.zeros(6))
    assert host.admit(motion, 85)  # no 50 ms window in direct mode
    assert host.active_model == "Stair v10 u4200"
    e.adopted_tag, e.tick = motion, 86
    host.adoption(p, controls)
    assert host.active_model == "Motion v3 u2900"
    assert (controls.vx, controls.yaw, controls.height) == (0, 0, 0.25)
    assert s.completed == 0 and s.stair_at is None
    s.update_pilot(87, 1.0, 0.0, False)
    s.observe(sample(88, wall=0))
    assert s.stair_at is None
    controls.model_selection = "Auto"
    controls.vx = 1.0
    host.update_pilot(p, controls)
    assert not host.admit(motion, 90)
    s.observe(sample(90))
    s.observe(sample(91, wall=0))
    assert s.stair_at is not None  # auto requires a fresh contact again


def test_stair_web_starts_paused_and_rejects_queued_stick_after_handoff():
    p = NS(
        terrain=None,
        recording=False,
        telemetry=lambda: {},
        plan=NS(
            assets={"stair_manual": {}},
            job=NS(control=NS(height_command_m=0.34)),
            output_contract={"height_command_range_m": [0.20, 0.40]},
        ),
    )
    p.plan.assets["stair_manual"] = {"pin": "fixture"}
    p.playback_controller = NS(journal=None)
    controls = WebControls(p)
    initial = controls.plan.snapshot()
    assert initial["paused"] and initial["target"] == {"vx": 0.0, "yaw": 0.0}
    controls.plan.apply({"model_selection": "Stair"})
    controls.sync(p)
    assert controls.paused and controls.model_selection == "Stair"
    assert controls.plan.snapshot()["requested_model_selection"] == "Stair"
    with pytest.raises(ValueError, match="选模"):
        controls.plan.apply({"model_selection": "unknown"})
    controls.plan.apply({"reset": True})
    controls.next_read = 0
    controls.sync(p)
    assert (
        controls.model_selection is None
        and controls.plan.snapshot()["requested_model_selection"] == "Auto"
    )
    initial = controls.plan.snapshot()
    epoch = initial["drive_epoch"]
    controls.plan.apply({"paused": False, "vx": 1.2, "yaw": 0.2, "drive_epoch": epoch})
    controls.next_read = 0
    controls.sync(p)
    assert not controls.paused and controls.vx == 1.2
    controls.clear_motion(height=0.25)
    newer = controls.plan.snapshot()
    assert (newer["drive_epoch"], newer["height"]) == (epoch + 1, 0.25)
    with pytest.raises(ValueError, match="重新输入"):
        controls.plan.apply({"vx": 1.2, "yaw": 0.2, "drive_epoch": epoch})
    with pytest.raises(ValueError, match="重新输入"):
        controls.plan.apply({"keyboard_drive": {"vx": 1.2, "yaw": 0.2}, "drive_epoch": epoch})
    assert newer["target"] == {"vx": 0.0, "yaw": 0.0}
    controls.plan.apply({"vx": -0.13, "yaw": 0.1, "drive_epoch": epoch + 1})
    controls.next_read = 0
    controls.sync(p)
    assert (controls.vx, controls.yaw, controls.height) == (-0.13, 0.1, 0.25)


def test_pin_rejects_changed_bytes_before_dispatch(tmp_path):
    checkpoint = tmp_path / "stair.pt"
    checkpoint.write_bytes(b"changed")
    pin = tmp_path / "pin.json"
    rows = [
        dict(
            role=role,
            run_id=run,
            update=update,
            checkpoint=str(checkpoint),
            bytes=7,
            sha256="0" * 64,
        )
        for role, (run, update) in stair_manual_playback.PINNED_RUNS.items()
    ]
    pin.write_text(json.dumps({"models": rows}))
    assert main(["play", "--stair-pin", str(pin), "--dry-run"]) != 0
    with pytest.raises(ValueError, match="checkpoint SHA"):
        stair_manual_playback.prepare(pin)


def test_two_step_overlay_preserves_first_box_and_authors_actual_second_riser():
    xml = ET.fromstring(
        '<mujoco><worldbody><geom name="ground" type="plane"/></worldbody></mujoco>'
    )
    world = xml.find("worldbody")
    TwoStepStair({}).author(xml, world, None)
    for name, y, z in zip(STEP_NAMES, (0, 0.5), (0.2, 0.4), strict=True):
        g = world.find(f"geom[@name='{name}']")
        pos = np.fromstring(g.get("pos"), sep=" ")
        size = np.fromstring(g.get("size"), sep=" ")
        assert g.get("type") == "box"
        assert pos[1] - size[1] == y and pos[2] + size[2] == pytest.approx(z)
        assert float(g.get("margin")) == 0.002
