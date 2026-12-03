"""Live relay timing consumers: zero simulator, optimizer or contact routing."""

from contextlib import nullcontext
from itertools import pairwise
from types import SimpleNamespace as NS

import pytest
import torch

from native_stand.simulation.playback import run_loop
from native_stand.simulation.relay_playback import ScheduledControls
from native_stand.tasks.jump.relay_playback import Handover

FROZEN_TEST_SCOPE = "PORTABLE"


def test_five_real_frames_key_edge_fixed_turnback_and_actual_anchor():
    q = torch.zeros(1, 6)
    h = Handover(q)
    for t in range(0, 40, 10):
        assert h.observe(torch.full((1, 22), float(t)), t, True, q) is None
    # Early held key is not queued and cannot trigger when history becomes ready.
    assert h.observe(torch.full((1, 22), 40.0), 40, True, q) is None
    assert h.observe(torch.full((1, 22), 50.0), 50, False, q) is None
    adopted = torch.full((1, 6), 0.75)
    assert h.observe(torch.full((1, 22), 60.0), 60, True, adopted) == "jump"
    command = torch.tensor([[2.0, 0.0, 0.34]])
    obs = h.jump_observation(command, 60)
    assert obs.shape == (1, 115)
    assert obs[0, :110:22].tolist() == [20.0, 30.0, 40.0, 50.0, 60.0]
    torch.testing.assert_close(obs[0, 110:113], torch.tensor([0.5, 0.0, 0.68]))
    torch.testing.assert_close(
        h.target(torch.ones_like(q), 60), adopted.lerp(torch.ones_like(q), 1 / 3)
    )
    for t in range(70, 760, 10):
        assert h.observe(torch.zeros(1, 22), t, True, adopted) is None
    second = adopted + 1
    assert h.observe(torch.zeros(1, 22), 760, True, second) == "motion"
    for t in range(770, 840, 10):
        assert h.observe(torch.zeros(1, 22), t, True, second) is None
    assert len(h.events) == 2
    torch.testing.assert_close(h.anchor, second)
    h.reset()
    assert h.count == 0 and h.owner == "motion" and not h.events


def test_schedule_uses_simulation_tick_and_pause_cannot_advance_history():
    with pytest.raises(ValueError):
        ScheduledControls(vx=2, yaw=0, jump_at_ms=41)
    c = ScheduledControls(vx=2, yaw=0, jump_at_ms=40)

    class Plant:
        physics_dt = 0
        execution = NS(tick=0)
        edges = []

        def step(self, controls):
            if controls.jump_key:
                self.edges.append(self.execution.tick)
            self.execution.tick += 1

    p = Plant()
    run_loop(p, c, steps=60)
    assert p.edges == [40]
    c.paused = True
    with pytest.raises(ValueError, match="headless暂停"):
        run_loop(p, c, steps=1)
    assert p.execution.tick == 60


def test_web_jump_key_is_a_level_and_gui_cannot_steal_owner():
    from native_stand.simulation.playback_panel import WebControls

    plant = NS(
        plan=NS(
            assets={"relay_inputs": "fixture"},
            control=NS(height_command_m=0.34),
            job=NS(control=NS(height_command_m=0.34)),
            output_contract={},
        ),
        terrain=None,
        recording=False,
        telemetry=lambda: {},
        jump_block=lambda: None,
    )
    controls = WebControls(plant)
    controls.sync(plant)
    accepted = controls.plan.apply({"jump_key": True, "vx": 2.0, "yaw": 0.0, "paused": False})
    assert accepted["jump_accepted"]
    # A tap can release before the player polls. The accepted edge still survives.
    controls.plan.apply({"jump_key": False})
    controls.key(ord("j"))
    controls.next_read = 0.0
    controls.sync(plant)
    assert controls.jump_requested and controls.vx == 2.0
    controls.jump_requested = False
    controls.key(ord("j"))
    controls.next_read = 0.0
    controls.sync(plant)
    assert not controls.jump_requested


def test_web_spawn_selection_is_applied_by_relay_reset():
    from native_stand.simulation.playback_panel import WebControls
    from native_stand.simulation.relay_playback import RelayPlayer

    visited = []
    p = RelayPlayer.__new__(RelayPlayer)
    p.telemetry = lambda: {"spawn": p.spawn}
    arena = NS(default_spawn="platform_drop", spawns={"platform_drop": [3, 4], "flat": [1, 2]})
    world = NS(
        drive=NS(adopted=torch.zeros(1, 6)),
        terrain=arena,
        command=torch.zeros(1, 3),
        jump_ms=800,
        device="cpu",
        _begin=lambda *, nominal, spawn: visited.append(spawn),
    )
    prepared = NS(assets={}, job=NS(control=NS(height_command_m=0.34)), output_contract={})
    p._initialize(prepared, NS(actor=torch.nn.Identity()), world)
    previous = p.handover

    controls = WebControls(p)
    controls.plan.apply({"vx": 0.8, "yaw": 0.2})
    controls.plan.apply({"scene": "flat"})
    controls.sync(p)
    assert controls.paused and controls.reset_requested and (controls.vx, controls.yaw) == (0, 0)
    p.reset()
    assert visited == ["platform_drop", "flat"]
    assert p.handover is not previous and p.handover.count == 0


def test_isaac_gui_j_press_repeat_release_uses_same_edge_contract(monkeypatch):
    import sys

    from native_stand.simulation.playback import Controls
    from native_stand.simulation.relay_playback import IsaacPlayer

    callbacks = []
    inputs = NS(J=1, SPACE=2, R=3, UP=4, DOWN=5, LEFT=6, RIGHT=7)
    kinds = NS(KEY_PRESS=1, KEY_RELEASE=2, KEY_REPEAT=3)
    interface = NS(subscribe_to_keyboard_events=lambda keyboard, fn: callbacks.append(fn))
    carb_input = NS(
        KeyboardInput=inputs, KeyboardEventType=kinds, acquire_input_interface=lambda: interface
    )
    appwindow = NS(get_default_app_window=lambda: NS(get_keyboard=lambda: object()))
    monkeypatch.setitem(sys.modules, "carb", NS(input=carb_input))
    monkeypatch.setitem(sys.modules, "carb.input", carb_input)
    monkeypatch.setitem(sys.modules, "omni", NS(appwindow=appwindow))
    monkeypatch.setitem(sys.modules, "omni.appwindow", appwindow)
    plant = IsaacPlayer.__new__(IsaacPlayer)
    plant.plan = NS(assets={"gui": True})
    control = Controls()
    plant.bind_controls(control)
    callbacks[0](NS(input=inputs.J, type=kinds.KEY_PRESS))
    assert control.jump_key
    callbacks[0](NS(input=inputs.J, type=kinds.KEY_REPEAT))
    assert control.jump_key and not control.jump_requested
    callbacks[0](NS(input=inputs.J, type=kinds.KEY_RELEASE))
    assert not control.jump_key
    plant.web_owner = True
    plant.bind_controls(control)
    assert len(callbacks) == 1


def test_headless_web_pause_waits_for_input_without_advancing_tick():
    from native_stand.simulation.playback import Controls

    class External(Controls):
        external_input = True
        reads = 0

        def sync(self, plant):
            self.reads += 1
            if self.reads == 2:
                assert plant.execution.tick == 0
                self.paused = False

    p = NS(execution=NS(tick=0), physics_dt=0)

    def step(_):
        p.execution.tick += 1

    p.step = step
    c = External(paused=True)
    run_loop(p, c, steps=1)
    assert p.execution.tick == 1 and c.reads == 2


@pytest.mark.parametrize("jump_ms", [700, 800, 850])
def test_timed_turnback_keeps_its_own_contract_and_drops_requests_during_blend(jump_ms):
    h = Handover(torch.zeros(1, 6), jump_ms=jump_ms)
    turnback = 50 + jump_ms
    for tick in range(0, 50, 10):
        h.observe(torch.zeros(1, 22), tick, False, torch.zeros(1, 6))
    assert h.observe(torch.zeros(1, 22), 50, True, torch.zeros(1, 6)) == "jump"
    for tick in range(60, turnback, 10):
        assert h.observe(torch.zeros(1, 22), tick, False, torch.zeros(1, 6)) is None
    obs = h.jump_observation(torch.tensor([[2.0, 0.0, 0.34]]), turnback - 10)
    torch.testing.assert_close(
        obs[0, -2:], torch.tensor([(jump_ms - 10) / 1000, (jump_ms - 10) / jump_ms])
    )
    q = torch.full((1, 6), 0.5)
    frame = torch.zeros(1, 22)
    assert h.observe(frame, turnback, False, q, requested=True) == "motion"
    assert h.trigger_block(turnback) == "return_blend"
    torch.testing.assert_close(
        h.target(torch.ones_like(q), turnback), q.lerp(torch.ones_like(q), 1 / 3)
    )
    assert h.observe(frame, turnback + 10, True, q, requested=True) is None
    assert h.observe(frame, turnback + 20, True, q) is None
    assert h.observe(frame, turnback + 30, True, q) is None
    assert h.trigger_block(turnback + 30) is None
    h.observe(frame, turnback + 40, False, q)
    assert h.observe(frame, turnback + 50, True, q) == "jump"


def test_keyboard_interrupt_closes_viewer_before_plant(monkeypatch, tmp_path):
    import mujoco.viewer

    from native_stand.simulation import playback

    events = []
    viewer = NS(
        cam=NS(distance=0, elevation=0, lookat=torch.zeros(3).numpy()),
        lock=nullcontext,
        m=None,
        close=lambda: events.append("viewer"),
    )
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *a, **kw: viewer)

    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(playback, "run_loop", interrupted)
    plant = NS(
        model=object(), data=NS(qpos=torch.zeros(3).numpy()), close=lambda: events.append("plant")
    )
    prepared = NS(assets={}, job=NS(task="motion"))
    with pytest.raises(KeyboardInterrupt):
        playback._run_player(
            prepared, None, plant, {}, tmp_path, headless=False, steps=None, no_save=True
        )
    assert events == ["viewer", "plant"]


def test_web_button_and_held_key_do_not_queue_ineligible_jumps():
    from native_stand.simulation.playback_panel import WebControls

    block = ["history"]
    plant = NS(
        plan=NS(
            assets={"relay_inputs": "fixture"},
            job=NS(control=NS(height_command_m=0.34)),
            output_contract={},
        ),
        terrain=None,
        recording=False,
        telemetry=lambda: {},
        jump_block=lambda: block[0],
    )
    c = WebControls(plant)
    assert c.plan.snapshot()["jump_supported"]
    c.plan.apply({"paused": False})

    def sync():
        c.next_read = 0
        c.sync(plant)

    sync()
    assert not c.plan.apply({"jump": True})["jump_accepted"]
    block[0] = None
    sync()
    assert not c.jump_requested
    assert c.plan.apply({"jump": True})["jump_accepted"]
    assert not c.plan.apply({"jump": True})["jump_accepted"]
    sync()
    assert c.jump_requested
    c.jump_requested = False
    for state in ("jump", "return_blend"):
        block[0] = state
        sync()
        assert not c.plan.apply({"jump": True})["jump_accepted"]
        c.plan.apply({"jump_key": False})
        assert not c.plan.apply({"jump_key": True})["jump_accepted"]
    block[0] = None
    sync()
    assert not c.jump_requested
    assert "jump_accepted" not in c.plan.apply({"jump_key": True})  # Still held.
    c.plan.apply({"jump_key": False})
    assert c.plan.apply({"jump_key": True})["jump_accepted"]
    c.plan.apply({"paused": True})
    c.plan.apply({"paused": False})
    sync()
    assert not c.jump_requested
    c.plan.jump_supported = False
    with pytest.raises(ValueError, match="不支持"):
        c.plan.apply({"jump": True})


def test_relay_preflight_names_missing_pair_and_rejects_a_changed_model(tmp_path):
    import json

    from native_stand.artifacts.io import file_sha256
    from native_stand.simulation.relay_playback import prepare

    fixture = tmp_path / "bound"
    fixture.write_text("fixture")
    ref = {"path": str(fixture), "sha256": file_sha256(fixture)}
    packet = dict.fromkeys(("run_record", "source_release", "runtime_paths", "jump"), ref)
    manifest = tmp_path / "playback_inputs.json"
    manifest.write_text(json.dumps(packet))
    with pytest.raises(ValueError, match="handoff lacks motion"):
        prepare(fixture, manifest)
    packet["motion"] = {**ref, "sha256": "0" * 64}
    manifest.write_text(json.dumps(packet))
    with pytest.raises(ValueError, match="Relay input SHA differs"):
        prepare(fixture, manifest)
    with pytest.raises(ValueError, match="mujoco --scene source"):
        prepare(
            fixture, manifest, engine="isaac", solver_profile="relay_flat_recontact_damped_2mm_v1"
        )


def test_gui_pacing_does_not_add_dt_after_slow_physics(monkeypatch):
    import time

    from native_stand.simulation import playback

    clock = [0.0]
    slept = []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda delay: slept.append(delay))
    p = NS(physics_dt=0.001, execution=NS(tick=0))

    def step(c):
        clock[0] += 0.02
        p.execution.tick += 1

    p.step = step
    viewer = NS(is_running=lambda: True, sync=lambda: None)
    playback.run_loop(p, playback.Controls(), steps=2, viewer=viewer)
    assert slept == []


@pytest.mark.parametrize(("first_frame_s", "loop_s"), [(0.012, 0.080), (0.100, 0.1491)])
def test_gui_recovers_short_render_stalls_with_bounded_backlog(monkeypatch, first_frame_s, loop_s):
    import time

    from native_stand.simulation.playback import Controls, run_loop

    clock = 0.0
    rendered = []

    def advance(seconds):
        nonlocal clock
        clock += seconds

    def render():
        rendered.append(clock)
        if len(rendered) == 1:
            advance(first_frame_s)

    monkeypatch.setattr(time, "monotonic", lambda: clock)
    monkeypatch.setattr(time, "sleep", advance)
    plant = NS(physics_dt=0.001, execution=NS(tick=0), step=lambda _: advance(0.0001))
    viewer = NS(is_running=lambda: True, sync=render)
    result = run_loop(plant, Controls(), steps=80, viewer=viewer, viewer_fps=25)
    assert result["physics_steps"] == 80
    assert result["loop_wall_s"] == pytest.approx(loop_s)
    assert len(rendered) >= 2
    assert all(b - a >= 0.040 - 1e-9 for a, b in pairwise(rendered))


def test_gui_resume_and_reset_rebase_the_pacing_clock(monkeypatch):
    import time

    from native_stand.simulation.playback import Controls, run_loop

    clock = 0.0
    started = []
    idle = 0
    controls = Controls(paused=True)
    execution = NS(tick=0)

    def advance(seconds):
        nonlocal clock
        clock += seconds

    def sync(plant):
        nonlocal idle
        if idle < 5:
            assert plant.execution.tick == 0
            idle += 1
            return
        controls.paused = False
        controls.reset_requested = plant.execution.tick == 1

    def step(_):
        started.append(clock)
        execution.tick += 1

    def reset():
        advance(0.020)
        execution.tick = 0

    monkeypatch.setattr(time, "monotonic", lambda: clock)
    monkeypatch.setattr(time, "sleep", advance)
    controls.sync = sync
    plant = NS(physics_dt=0.001, execution=execution, step=step, reset=reset)
    viewer = NS(is_running=lambda: True, sync=lambda: None)
    result = run_loop(plant, controls, steps=2, viewer=viewer)
    assert started == pytest.approx([5 / 60, 5 / 60 + 0.021])
    assert result["loop_wall_s"] == pytest.approx(5 / 60 + 0.022)
    assert execution.tick == 1


def test_static_arena_can_sync_viewer_using_integration_state():
    from native_stand.simulation import playback

    synced = []
    p = NS(physics_dt=0.0, execution=NS(tick=0), step=lambda _: None)
    viewer = NS(is_running=lambda: True, sync=lambda **kw: synced.append(kw))
    playback.run_loop(p, playback.Controls(), steps=1, viewer=viewer, viewer_state_only=True)
    assert synced == [{"state_only": True}]
