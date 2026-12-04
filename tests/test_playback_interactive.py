"""Portable tests for unified web ownership, contracts, and no-save lifecycle."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from native_stand.simulation import playback
from native_stand.simulation.playback_panel import PlaybackCommands, WebControls

FROZEN_TEST_SCOPE = "PORTABLE"


def plant_stub():
    return NS(
        plan=NS(
            job=NS(control=NS(height_command_m=0.34)),
            output_contract={"height_command_range_m": [0.2, 0.4]},
        ),
        terrain=NS(spawns={"flat": [0, 0], "steep_waves_H1": [0, 3.1]}),
        recording=False,
        execution=NS(tick=0),
        physics_dt=0.001,
        telemetry=lambda: {"vx": 0.12, "height": None},
    )


def test_web_owns_commands_without_clamping_and_explicit_scene_reset():
    p = plant_stub()
    controls = WebControls(p)
    controls.plan.apply({"vx": 5.2, "yaw": -0.8, "height": 0.2})
    controls.key(265)
    controls.sync(p)
    assert (controls.vx, controls.yaw, controls.height) == (5.2, -0.8, 0.2)
    assert controls.plan.snapshot()["target"]["vx"] == 5.2
    controls.plan.apply({"scene": "steep_waves_H1"})
    controls.next_read = 0
    controls.sync(p)
    assert controls.reset_requested and p.spawn == "steep_waves_H1"
    assert (controls.vx, controls.yaw) == (0, 0)
    assert not controls.plan.consume()["reset"]
    controls.fault("closure")
    assert controls.paused and controls.plan.snapshot()["error"] == "closure"


def test_keyboard_command_ramps_on_physics_clock_through_press_reverse_and_release():
    plant = plant_stub()
    controls = WebControls(plant)

    def read(tick):
        plant.execution.tick = tick
        controls.next_read = controls.next_publish = 0
        controls.sync(plant)
        return controls.vx, controls.yaw

    controls.plan.apply({"paused": False, "keyboard_drive": {"vx": 2.0, "yaw": -1.0}})
    assert read(0) == read(0) == (0.0, 0.0)
    assert read(10) == pytest.approx((0.04, -0.04))
    assert read(125) == pytest.approx((0.5, -0.5))
    status = controls.plan.snapshot()
    assert status["target"] == {"vx": 2.0, "yaw": -1.0}
    assert status["telemetry"]["keyboard_command"] == [0.5, -0.5]
    assert read(500) == (2.0, -1.0)

    controls.plan.apply({"keyboard_drive": {"vx": -2.0, "yaw": 1.0}})
    assert read(500) == (2.0, -1.0)
    assert read(750) == pytest.approx((1.0, 0.0))
    assert read(1000) == pytest.approx((0.0, 1.0))
    assert read(1500) == (-2.0, 1.0)

    controls.plan.apply({"keyboard_drive": {"vx": 0.0, "yaw": 0.0}})
    assert read(1500) == (-2.0, 1.0)
    assert read(1625) == pytest.approx((-1.5, 0.5))
    assert read(2000) == (0.0, 0.0)


def test_panel_rate_uses_active_simulation_time_and_resets_after_pause(monkeypatch):
    from native_stand.simulation import playback_panel

    plant = plant_stub()
    controls = WebControls(plant)
    plant.telemetry = lambda: {"simulation_time_s": plant.execution.tick * plant.physics_dt}
    clock = 0.0
    monkeypatch.setattr(playback_panel.time, "monotonic", lambda: clock)

    def read(wall, tick):
        nonlocal clock
        clock, plant.execution.tick = wall, tick
        controls.sync(plant)
        return controls.plan.snapshot()["telemetry"]["real_time_factor"]

    controls.plan.apply({"paused": False})
    assert read(0.0, 20) is None
    assert read(0.5, 420) == pytest.approx(0.8)
    controls.plan.apply({"paused": True})
    assert read(0.7, 420) is None
    controls.plan.apply({"paused": False})
    assert read(10.0, 420) is None
    assert read(10.5, 820) == pytest.approx(0.8)
    controls.plan.apply({"reset": True})
    assert read(10.7, 820) is None
    controls.reset_requested = False
    assert read(11.0, 30) is None
    assert read(11.5, 530) == pytest.approx(1.0)


def test_rm_stair_c_panel_height_owner_gate_and_stale_input():
    p = plant_stub()
    p.motion_height_bounds = (0.20, 0.40)
    p.plan.assets = {
        "relay_inputs": "jump",
        "relay_manual_models": {"stair": {}},
        "relay_stair_c": {"variant": "b2-combined"},
        "relay_live_motion": {
            "inference_spec": {"output_contract": {"height_command_range_m": [0.20, 0.40]}}
        },
    }
    panel = PlaybackCommands(p)
    assert panel.snapshot()["model_selections"] == ("Motion", "Stair", "Auto")
    assert panel.snapshot()["requested_model_selection"] == "Auto"
    assert panel.consume()["model_selection"] == "Auto"
    panel.apply({"model_selection": "Motion"})
    assert panel.consume()["model_selection"] == "Motion"
    epoch = panel.snapshot()["drive_epoch"]
    panel.apply({"height": 0.20, "drive_epoch": epoch})
    for step, expected in [(1, 0.21), (1, 0.22), (-1, 0.21), (-1, 0.20), (-1, 0.20)]:
        assert panel.apply({"height_step_cm": step, "drive_epoch": epoch})["height"] == expected
    panel.apply({"model_selection": "Stair"})
    panel.consume()
    with pytest.raises(ValueError, match="固定高度"):
        panel.apply({"height_step_cm": 1})
    panel.apply({"model_selection": "Motion"})
    panel.set_relay_gates(False, True, ("Motion", "Stair"))
    with pytest.raises(ValueError, match="先切回 Motion"):
        panel.apply({"model_selection": "Auto"})
    panel.set_relay_gates(False, True, ("Motion", "Stair", "Auto"))
    panel.apply({"model_selection": "Auto", "paused": False})
    epoch = panel.snapshot()["drive_epoch"]
    assert panel.consume()["model_selection"] == "Auto"
    panel.apply({"height": 0.40, "vx": 1.7, "drive_epoch": epoch})
    assert panel.snapshot()["height"] == 0.40 and not panel.apply({"jump": True})["jump_accepted"]
    panel.set_relay_gates(False, False, ("Motion",))
    with pytest.raises(ValueError, match="回切期间"):
        panel.apply({"height_step_cm": -1, "drive_epoch": epoch})
    with pytest.raises(ValueError, match="Stair C 接管"):
        panel.apply({"vx": 1.7, "drive_epoch": epoch})
    with pytest.raises(ValueError, match="可直接切回 Motion"):
        panel.apply({"model_selection": "Stair"})
    panel.apply({"model_selection": "Motion", "stop": True})
    assert panel.consume()["model_selection"] == "Motion"
    panel.clear_motion(height=0.25, selected_model="Motion")
    panel.set_relay_gates(False, True)
    with pytest.raises(ValueError, match="已清杆"):
        panel.apply({"vx": 1.7, "drive_epoch": epoch})
    assert panel.snapshot()["height"] == 0.25 and panel.snapshot()["target"]["vx"] == 0
    panel.apply({"reset": True})
    assert panel.snapshot()["requested_model_selection"] == "Auto"
    assert panel.consume()["model_selection"] == "Auto"


def test_space_toggles_server_pause_and_respawn_clears_fault_and_commands():
    plant = plant_stub()
    controls = WebControls(plant)
    assert controls.plan.apply({"toggle_pause": True})["paused"] is False
    epoch = controls.plan.snapshot()["drive_epoch"]
    controls.plan.apply({"keyboard_drive": {"vx": 1.0, "yaw": 0.5}, "drive_epoch": epoch})
    assert controls.plan.apply({"toggle_pause": True})["paused"] is True
    with pytest.raises(ValueError, match="已清杆"):
        controls.plan.apply({"keyboard_drive": {"vx": 1.0, "yaw": 0.5}, "drive_epoch": epoch})
    controls.fault("离开有限RM地图")
    controls.plan.apply({"height_step_cm": 1})
    controls.plan.apply({"reset": True})

    def step(_):
        assert not controls.reset_requested and (controls.vx, controls.yaw) == (0, 0)
        plant.execution.tick += 1

    def reset():
        assert controls.paused and controls.height == 0.34
        assert controls.plan.snapshot()["error"] is None
        plant.execution.tick = 0
        controls.plan.apply({"toggle_pause": True})
        controls.next_read = 0

    plant.physics_dt = 0
    plant.execution.tick = 40
    plant.step, plant.reset = step, reset
    playback.run_loop(plant, controls, steps=1)
    assert plant.execution.tick == 1


@pytest.mark.parametrize(
    "command",
    ["switch", {"stop": True}, {"paused": True}, {"reset": True}, {"scene": "steep_waves_H1"}],
)
def test_keyboard_clear_cancels_ramp_without_replaying_old_target(command):
    plant = plant_stub()
    controls = WebControls(plant)
    controls.plan.apply({"paused": False, "vx": 1.0, "yaw": 0.0})
    controls.sync(plant)
    controls.plan.apply({"keyboard_drive": {"vx": 2.0, "yaw": 1.0}})
    controls.next_read = 0
    controls.sync(plant)
    assert (controls.vx, controls.yaw) == (1.0, 0.0)
    plant.execution.tick = 100
    controls.sync(plant)
    assert (controls.vx, controls.yaw) == pytest.approx((1.4, 0.4))
    if command == "switch":
        controls.clear_motion()
    else:
        controls.plan.apply(command)
    controls.next_read = 0
    controls.sync(plant)
    assert (controls.vx, controls.yaw) == (0.0, 0.0)
    if controls.paused:
        controls.plan.apply({"keyboard_drive": {"vx": 2.0, "yaw": 1.0}})
    controls.plan.apply({"paused": False, "vx": -1.5, "yaw": 0.3})
    plant.execution.tick = 0
    controls.next_read = 0
    controls.sync(plant)
    assert (controls.vx, controls.yaw) == (-1.5, 0.3)
    plant.execution.tick = 1000
    controls.sync(plant)
    assert (controls.vx, controls.yaw) == (-1.5, 0.3)


@pytest.mark.parametrize(
    "payload",
    [
        {"height": 0.45},
        {"vx": float("nan")},
        {"skill": "Recovery"},
        {"scene": "fake"},
        {"paused": 1},
        {"vx": True},
        {"keyboard_drive": {"vx": 1.0}},
        {"keyboard_drive": {"vx": 1.0, "yaw": float("inf")}},
        {"keyboard_drive": {"vx": 1.0, "yaw": 0.0}, "vx": 2.0},
        {"height_step_cm": True},
        {"height_step_cm": 2},
        {"height_step_cm": 1, "height": 0.34},
        {"toggle_pause": True, "paused": False},
    ],
)
def test_invalid_commands_are_atomic(payload):
    p = PlaybackCommands(plant_stub())
    before = p.snapshot()
    with pytest.raises(ValueError):
        p.apply(payload)
    assert p.snapshot() == before


def test_no_save_uses_memory_build_and_cleans_on_exit(monkeypatch):
    from native_stand.artifacts import io

    p = NS(recording=True, physics_dt=0.001, close=lambda: None)
    folders = []

    def create(prepared, *, directory):
        folders.append(directory)
        (directory / "control.so").write_bytes(b"build")
        return NS(path=Path("model.pt"), sha256="a" * 64), p, {}, directory

    monkeypatch.setattr(playback, "create_player", create)
    monkeypatch.setattr(
        playback, "run_loop", lambda *a, **k: {"physics_steps": 2, "loop_wall_s": 0.0025}
    )
    monkeypatch.setattr(io, "write_npz", lambda *a: pytest.fail("unexpected trace write"))
    monkeypatch.setattr(io, "write_json", lambda *a: pytest.fail("unexpected result write"))
    result = playback.run(NS(assets={}), headless=True, steps=2, no_save=True)
    assert result["real_time_factor"] == pytest.approx(0.8)
    assert not result["saved"] and not p.recording
    assert folders[0].parent == Path("/dev/shm") and not folders[0].exists()


def test_atlas_rotation_keeps_actual_grid_vertices_and_boundary_rejects():
    from native_stand.simulation.playback_terrain import Atlas

    h = np.arange(151 * 301, dtype=np.float32).reshape(151, 301)
    a = Atlas([h] * 4, 0.02)
    # First tile x in [-7.5,-4.5], y in [3,9].
    ix, iy = round((-0.0 - 7.5 - a.x0) / 0.02), round((3 - a.y0) / 0.02)
    np.testing.assert_array_equal(a.z[iy : iy + 301, ix : ix + 151], h.T[:, ::-1])
    with pytest.raises(ValueError, match="有限"):
        a.height(np.array([[20.0, 0.0]]))


def test_legacy_wheel_cap_is_rejected_before_engine(tmp_path):
    import json

    from test_motion_production_integration import make_job

    job, _ = make_job(tmp_path, retention=False)
    run = tmp_path / "legacy"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": job.as_run_record()}))
    (run / "model.pt").write_bytes(b"not-loaded")
    with pytest.raises(ValueError, match="4.8"):
        playback.plan(run, "model.pt")


def test_explicit_http_binding_uses_same_command_owner():
    import json
    import urllib.request

    from native_stand.simulation.playback_panel import start
    from native_stand.students.motion_panel import stop

    commands = PlaybackCommands(plant_stub())
    server, _ = start(commands, 0, host="127.0.0.1")
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(
            url + "/command",
            data=b'{"vx":0.5,"paused":false}',
            headers={"Content-Type": "application/json"},
        )
        result = json.load(opener.open(request, timeout=3))
        assert result["target"]["vx"] == 0.5
        assert commands.consume()["vx"] == 0.5
        snapshot = json.load(opener.open(url + "/telemetry", timeout=3))
        assert snapshot["paused"] is False and snapshot["recording"] is False
    finally:
        stop(server)


def test_served_page_includes_packaged_keyboard_and_memory_charts():
    import urllib.request

    from native_stand.simulation.playback_panel import start
    from native_stand.students.motion_panel import stop

    server, _ = start(PlaybackCommands(plant_stub()), 0)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        html = opener.open(f"http://127.0.0.1:{server.server_port}/", timeout=3).read().decode()
        assert "/*PLAYBACK_SCRIPT*/" not in html
        assert "document.addEventListener('keydown'" in html
        assert "window.addEventListener('blur'" in html
        assert "history.length>300" in html
        assert "localStorage" not in html and "sessionStorage" not in html
    finally:
        stop(server)


def test_keyboard_focus_guard_excludes_editors_but_not_action_buttons():
    script = (
        Path(__file__).resolve().parents[1] / "src/native_stand/simulation/playback_panel.js"
    ).read_text()
    guard = script.split("function editable(element) {", 1)[1].split("function positive", 1)[0]
    assert "'INPUT','SELECT','TEXTAREA'" in guard
    assert "BUTTON" not in guard


def test_model_only_resolution_checks_deployment_identity(tmp_path):
    import json

    from native_stand.artifacts.io import file_sha256
    from native_stand.simulation.playback import resolve_model_run

    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "run.json").write_text("{}")
    source = run / "checkpoints/source.pt"
    source.write_bytes(b"source")
    assert resolve_model_run(source)[:2] == (run, source)
    export = tmp_path / "export"
    export.mkdir()
    actor = export / "actor.pt"
    actor.write_bytes(b"actor")
    manifest = {
        "version": "wheel_leg_deployment_v1",
        "files": {"actor.pt": file_sha256(actor)},
        "source": {"path": str(source), "sha256": file_sha256(source)},
    }
    (export / "manifest.json").write_text(json.dumps(manifest))
    assert resolve_model_run(actor)[:2] == (run, actor)
    actor.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA"):
        resolve_model_run(actor)


def test_jump_plan_binds_model_identity_and_deployment_before_task_dispatch(tmp_path, monkeypatch):
    import json
    from dataclasses import replace

    from test_motion_production_integration import make_job

    from native_stand.artifacts.io import file_sha256
    from native_stand.simulation import jump_backend, playback

    job, _ = make_job(tmp_path, retention=False)
    checkpoint = tmp_path / "actor.pt"
    checkpoint.write_bytes(b"actor fixture: never deserialize")
    manifest = {
        "version": "wheel_leg_deployment_v1",
        "files": {"actor.pt": file_sha256(checkpoint)},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": job.as_run_record()}))
    # Isolate the public loading boundary from host-only Jump assets and physics.
    jump_job = replace(
        job,
        task="jump",
        assets={"jump_bindings": {"asset": {"sha256": "fixture"}}, "jump_contract_data": {}},
    )
    monkeypatch.setattr("native_stand.artifacts.runtime_paths.execution_job", lambda _: jump_job)
    monkeypatch.setattr(jump_backend, "validate_job", lambda _: None)
    prepared = playback.plan(run, checkpoint)
    assert prepared.assets["checkpoint_sha256"] == file_sha256(checkpoint)
    assert prepared.assets["deployment_manifest"] == manifest
    checkpoint.write_bytes(b"replaced actor")
    with pytest.raises(ValueError, match="manifest"):
        playback.plan(run, checkpoint)
    (tmp_path / "manifest.json").unlink()
    monkeypatch.setattr(
        "native_stand.artifacts.checkpoint.load_actor_source",
        lambda _: NS(sha256=file_sha256(checkpoint), payload={}),
    )
    with pytest.raises(ValueError, match="实际模型SHA"):
        playback.create_player(prepared)


def test_cli_default_arena_and_explicit_source_share_existing_plan(monkeypatch):
    from native_stand.cli import main

    seen = []

    def fake_plan(*args, **kwargs):
        seen.append(kwargs)
        return NS(record=lambda: {"physics_steps": 0})

    monkeypatch.setattr(playback, "plan", fake_plan)
    assert main(["play", "--checkpoint", "fixture.pt", "--dry-run", "--json"]) == 0
    assert seen[-1]["arena"] is True
    assert main(["play", "--checkpoint", "fixture.pt", "--scene", "source", "--dry-run"]) == 0
    assert seen[-1]["arena"] is False
    assert main(["play", "--checkpoint", "fixture.pt", "--terrain-map", "--dry-run"]) == 0
    assert seen[-1]["arena"] is False and seen[-1]["terrain_map"] is True
