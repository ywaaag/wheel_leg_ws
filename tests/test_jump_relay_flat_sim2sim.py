"""Portable relay protocol against a scripted public playback consumer."""

from types import SimpleNamespace

import numpy as np

from native_stand.artifacts.io import file_sha256, read_json, write_json
from native_stand.simulation import jump_relay_sim2sim as runner
from native_stand.simulation.playback import PlaybackPlan

FROZEN_TEST_SCOPE = "PORTABLE"


def test_cli_checks_readback_before_engine_and_retains_actual_failed_step(tmp_path, monkeypatch):
    from native_stand.cli import main

    handoff = tmp_path / "handoff.json"
    packet = {
        "jump": {"path": "test-actor.pt"},
        "source_release": {"path": str(tmp_path / "frozen" / "source_release.json")},
    }
    write_json(handoff, packet)
    config = dict(
        version=runner.VERSION,
        relay_inputs=dict(path=str(handoff), sha256=file_sha256(handoff)),
        engines=["mujoco"],
        speeds_m_s=[1.0, 2.0],
        trigger_ms=1800,
        ramp_ms=250,
        steps_per_case=3900,
        limits=dict(integration_steps=7800, wall_s=60, storage_bytes=64 * 1024**2),
    )
    path = tmp_path / "protocol.json"
    write_json(path, config)

    class Job(SimpleNamespace):
        def as_run_record(self):
            return {"control": {}}

    has_readback = False

    def plan(_, checkpoint, *, relay_inputs, engine, solver_profile):
        assert relay_inputs == handoff
        return PlaybackPlan(
            tmp_path / "source",
            (tmp_path / checkpoint).resolve(),
            Job(
                task="motion",
                action=SimpleNamespace(version="relay"),
                control=SimpleNamespace(effort_limits_nm=[40, 40, 4.8] * 2),
            ),
            {
                "engine": engine,
                "asset_sha256": "a",
                "relay_packet": packet,
                "solver_profile": solver_profile,
                "relay_diagnostic_readback": runner.READBACK if has_readback else None,
            },
            {},
            {"physics_ms": 1, "PD_ms": 5, "Actor_ms": 10, "blend_ms": 30, "jump_ms": 800},
        )

    monkeypatch.setattr(runner, "playback_plan", plan)
    constructed = []

    class Player:
        motion_source_sha256 = "motion-open-file-sha"

        def __init__(self):
            self.scene = SimpleNamespace(
                actual_ticks=0, physical_contract={"ground": "plane"}, collision_readback={}
            )
            self.env = SimpleNamespace(scene=self.scene)
            self.resets = 0
            self.reset()

        def reset(self):
            self.resets += 1
            # The scene counter is cumulative across reset and is separate from control time.
            self.execution = SimpleNamespace(tick=0)
            self.handover = SimpleNamespace(events=[])
            self.owned = [False]
            self.command = [[0.0, 0.0, 0.34]]
            self.policy = {False: [], True: []}

        def step(self, controls):
            t = self.execution.tick
            if controls.jump_key:
                self.handover.events.append(dict(tick=t, owner="jump"))
            if t == 2600:
                self.handover.events.append(dict(tick=t, owner="motion"))
            owner = 1800 <= t < 2600
            if t % 10 == 0:
                self.policy[owner].append(t)
            self.owned.append(owner)
            self.command.append([controls.vx, controls.yaw, 0.34])
            self.execution.tick += 1
            self.scene.actual_ticks += 1
            if self.resets == 1 and t == 20:
                raise runner.PhysicalFault("measured-bad-stroke")

        def trace(self):
            size = self.execution.tick + 1
            result = {
                key: np.zeros((size, width) if width else size)
                for key, width in runner.FRAME_WIDTHS.items()
            }
            result.update(
                tick=np.arange(size),
                jump_owner=np.array(self.owned),
                command=np.array(self.command),
            )
            for name, owner, width in (("jump", True, 115), ("motion", False, 31)):
                ticks = np.array(self.policy[owner], dtype=np.int64)
                result[f"{name}_policy_tick"] = ticks
                result[f"{name}_observation"] = np.zeros((len(ticks), width))
                result[f"{name}_mean"] = np.zeros((len(ticks), 6))
            return result

        def close(self):
            pass

    def create(prepared, *, directory):
        assert prepared.assets["engine"] == "mujoco"
        constructed.append(Player())
        return SimpleNamespace(sha256="jump-open-file-sha"), constructed[-1], {}, directory

    monkeypatch.setattr(runner, "create_player", create)
    out = tmp_path / "output"
    argv = ["sim2sim", "--config", str(path), "--output", str(out), "--json"]
    assert main([*argv, "--dry-run"]) != 0 and not constructed and not out.exists()
    has_readback = True
    assert main([*argv, "--dry-run"]) == 0 and not constructed and not out.exists()
    assert main(argv) == 0 and len(constructed) == 1
    result = read_json(out / "result.json")
    assert result["status"] == "PARTIAL" and result["actual_integration_steps"] == 3921
    fault, success = result["cases"]
    assert fault["fault"] == "measured-bad-stroke" and fault["physics"] == 21
    assert fault["end_kind"] == "PHYSICAL_FAULT" and fault["task_outcome"] == "UNKNOWN"
    assert success["end_kind"] == "WINDOW_COMPLETE" and success["jump_owner_time_s"] == 0.8
    assert success["last_applied_command"] == [2.0, 0.0, 0.34]
    assert success["task_outcome"] == "UNKNOWN" and not result["capability_accepted"]
    assert all(file_sha256(c["trace"]) == c["trace_sha256"] for c in result["cases"])
    with np.load(success["trace"]) as trace:
        np.testing.assert_allclose(trace["command"][[1, 251], 0], [0, 2])
    identity = read_json(out / "mujoco" / "plan.json")
    assert identity["jump_loaded_sha256"] == "jump-open-file-sha"
    assert identity["motion_loaded_sha256"] == "motion-open-file-sha"

    # The recorder must replay the same command schedule. An interactive
    # constant speed or another checkpoint must not silently override it.
    from native_stand.simulation import playback

    config["speeds_m_s"] = [2.0]
    write_json(path, config)
    capture = tmp_path / "capture"
    cmd = [
        "play",
        "--checkpoint",
        str(tmp_path / "test-actor.pt"),
        "--relay-capture-protocol",
        str(path),
        "--engine",
        "mujoco",
        "--scene",
        "source",
        "--headless",
        "--capture-dir",
        str(capture),
        "--json",
    ]
    captures = []

    def capture_run(prepared, **options):
        captures.append((prepared.assets["flat_relay_capture"], options))
        return {"capture": str(capture)}

    monkeypatch.setattr(playback, "run", capture_run)
    assert main([*cmd, "--dry-run"]) == 0 and not captures and not capture.exists()
    assert main([*cmd, "--vx", "2"]) != 0 and not captures
    assert main(cmd) == 0
    schedule, options = captures[0]
    assert (schedule["speed"], schedule["ramp_ms"], schedule["trigger_ms"]) == (2, 250, 1800)
    assert options == dict(headless=True, steps=3900, no_save=True, capture_dir=capture)
