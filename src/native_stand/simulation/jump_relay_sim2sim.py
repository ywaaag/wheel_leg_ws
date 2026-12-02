"""Bounded flat relay protocol over the public playback factory and trace consumer."""

import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from native_stand.artifacts import source_identity
from native_stand.artifacts.io import file_sha256, json_digest, write_json, write_npz

from .playback import create_player, run_loop
from .playback import plan as playback_plan
from .relay_diagnostic import FLAT_RELAY_SOLVERS, FRAME_WIDTHS, READBACK, PhysicalFault
from .relay_playback import ScheduledControls

VERSION = "jump_relay_flat_sim2sim_v1"
BASE_SOLVER = "closure_contact_tight_v1"
CATCH_MS = 1200

POLICY_SIGNALS = ("policy_tick", "observation", "mean")


def _plans(config):
    ref = config["relay_inputs"]
    inputs = Path(ref["path"]).resolve()
    payload = inputs.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("Relay handoff SHA differs")
    packet = json.loads(payload)
    engines, speeds = config["engines"], config["speeds_m_s"]
    if (
        not isinstance(engines, list)
        or not engines
        or any(engine not in ("mujoco", "isaac") for engine in engines)
        or len(set(engines)) != len(engines)
    ):
        raise ValueError("Declare one or both distinct relay backends")
    if len(engines) == 2 and engines[-1] != "isaac":
        raise ValueError("Isaac must be last; its application closes at process exit")
    if (
        not isinstance(speeds, list)
        or not 1 <= len(speeds) <= 3
        or any(type(v) not in (int, float) or not 0 <= v <= 2 for v in speeds)
        or len(speeds) != len(set(speeds))
    ):
        raise ValueError("Relay flat check admits up to three distinct forward speeds in 0..2 m/s")
    trigger, ramp, steps = (config[k] for k in ("trigger_ms", "ramp_ms", "steps_per_case"))
    if (
        any(type(v) is not int or v % 10 for v in (trigger, ramp, steps))
        or not 40 <= trigger <= 4000
        or not 0 <= ramp <= trigger
        or not trigger < steps <= 8000
    ):
        raise ValueError("Relay schedule requires bounded 10ms-grid times")
    solver = config.get("mujoco_solver", BASE_SOLVER)
    if solver not in (BASE_SOLVER, "relay_contact_stop_guard_v1", *FLAT_RELAY_SOLVERS):
        raise ValueError("Unknown flat relay MuJoCo solver")
    capture = config.get("capture_poses", False)
    if type(capture) is not bool:
        raise ValueError("capture_poses must be boolean")
    planned = steps * len(engines) * len(speeds)
    limits = config["limits"]
    if (
        type(limits["integration_steps"]) is not int
        or limits["integration_steps"] < planned
        or type(limits["wall_s"]) not in (int, float)
        or not math.isfinite(limits["wall_s"])
        or limits["wall_s"] <= 0
        or type(limits["storage_bytes"]) is not int
        or limits["storage_bytes"] < planned * (3072 if capture else 1024) + 16 * 1024**2
    ):
        raise ValueError("Explicit relay physical, wall and storage bounds required")

    plans = []
    for engine in engines:
        try:
            prepared = playback_plan(
                None,
                packet["jump"]["path"],
                relay_inputs=inputs,
                engine=engine,
                solver_profile=solver if engine == "mujoco" else None,
            )
        except ValueError as error:
            raise ValueError(f"{engine} relay playback preflight refused: {error}") from error
        if (
            prepared.assets["engine"] != engine
            or prepared.assets.get("relay_diagnostic_readback") != READBACK
            or (engine == "mujoco" and prepared.assets["solver_profile"] != solver)
        ):
            raise ValueError(
                f"{engine} playback does not offer {READBACK} for this scene and solver"
            )
        if prepared.assets["relay_packet"] != packet:
            raise ValueError("Relay handoff changed during playback preflight")
        clock = prepared.timing
        if (clock["physics_ms"], clock["PD_ms"], clock["Actor_ms"], clock["blend_ms"]) != (
            1,
            5,
            10,
            30,
        ):
            raise ValueError("Unexpected relay clock")
        if steps < trigger + clock["jump_ms"] + CATCH_MS:
            raise ValueError("Relay evidence requires the full 1200ms return window")
        plans.append(replace(prepared, assets={**prepared.assets, "relay_diagnostic": True}))
    return plans, planned


def plan(config):
    plans, count = _plans(config)
    return dict(
        operation="sim2sim",
        mode=VERSION,
        readback=READBACK,
        engines=[p.record() for p in plans],
        maximum_integration_steps=count,
        speeds_m_s=config["speeds_m_s"],
        yaw_rad_s=0.0,
        height_m=0.34,
        trigger_ms=config["trigger_ms"],
        ramp_ms=config["ramp_ms"],
        steps_per_case=config["steps_per_case"],
        limits=config["limits"],
        starts_engine=False,
        writes=False,
        capability_accepted=False,
        **({"capture_poses": True} if config.get("capture_poses") else {}),
    )


def capture_plan(config, engine, checkpoint):
    """Select one recorded replay from an existing flat protocol."""
    if config.get("version") != VERSION or len(config.get("speeds_m_s", ())) != 1:
        raise ValueError("Flat relay capture requires a single-speed sim2sim protocol")
    plans, _ = _plans(config)
    prepared = next((p for p in plans if p.assets["engine"] == engine), None)
    if prepared is None or prepared.checkpoint != Path(checkpoint).resolve():
        raise ValueError("Capture engine or checkpoint differs from the sim2sim protocol")
    capture = dict(
        speed=config["speeds_m_s"][0],
        ramp_ms=config["ramp_ms"],
        trigger_ms=config["trigger_ms"],
        steps=config["steps_per_case"],
        wall_s=config["limits"]["wall_s"],
        protocol_sha256=json_digest(config),
    )
    return replace(prepared, assets={**prepared.assets, "flat_relay_capture": capture})


def _trace_error(trace, active, *, complete):
    needed = {"tick", *FRAME_WIDTHS}
    needed.update(f"{owner}_{key}" for owner in ("jump", "motion") for key in POLICY_SIGNALS)
    missing = sorted(needed - trace.keys())
    if missing:
        return "Missing playback diagnostic signals: " + ", ".join(missing)
    if not np.array_equal(trace["tick"], np.arange(active + 1)):
        return "Playback trace does not cover the observed engine clock"
    for name, width in FRAME_WIDTHS.items():
        data = np.asarray(trace[name])
        shape = (active + 1, width) if width else (active + 1,)
        if data.shape != shape or data.dtype.kind not in "buif":
            return f"Playback {name} does not match the 1ms trace shape or dtype"
        if complete and not np.isfinite(data).all():
            return f"Playback {name} is nonfinite"
    if not np.isin(trace["jump_owner"], (0, 1)).all():
        return "Invalid playback control owner"
    recorded_ticks = []
    for owner, width in (("jump", 115), ("motion", 31)):
        ticks = np.asarray(trace[f"{owner}_policy_tick"])
        if (
            ticks.ndim != 1
            or ticks.dtype.kind not in "iu"
            or np.any(ticks % 10)
            or np.any(np.diff(ticks) <= 0)
            or np.any((ticks < 0) | (ticks >= active))
            or np.asarray(trace[f"{owner}_observation"]).shape != (len(ticks), width)
            or np.asarray(trace[f"{owner}_mean"]).shape != (len(ticks), 6)
        ):
            return "Playback policy signals do not match the declared relay contract"
        if (np.asarray(trace["jump_owner"])[ticks + 1] != (owner == "jump")).any():
            return "Playback policy signals do not belong to the actual control owner"
        recorded_ticks.append(ticks)
    if complete and not np.array_equal(
        np.sort(np.concatenate(recorded_ticks)), np.arange(0, active, 10)
    ):
        return "Playback raw policy signals do not cover the complete case"
    return None


class FlatControls(ScheduledControls):
    def __init__(self, speed, base, scene, *, trigger_ms, ramp_ms, deadline):
        super().__init__(
            vx=speed, yaw=0, jump_at_ms=base + (1_000_000 if trigger_ms is None else trigger_ms)
        )
        self.speed, self.base = speed, base
        self.scene, self.first_step = scene, scene.actual_ticks
        self.ramp_ms, self.deadline = ramp_ms, deadline

    def sync(self, plant):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("relay flat diagnostic wall limit")
        if plant.execution.tick - self.base != self.scene.actual_ticks - self.first_step:
            raise RuntimeError("Relay control and engine clocks diverged")
        elapsed = (plant.execution.tick - self.base) // 10 * 10
        self.vx = self.speed * (min(1.0, elapsed / self.ramp_ms) if self.ramp_ms else 1.0)
        super().sync(plant)


def run(config, output):
    plans, scheduled = _plans(config)
    output = Path(output).resolve()
    for prepared in plans:
        release = Path(prepared.assets["relay_packet"]["source_release"]["path"]).parent
        if any(output.is_relative_to(root.resolve()) for root in (prepared.run, release)):
            raise ValueError("Relay output must be outside the source handoff and frozen release")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", config)
    write_json(output / "source_identity.json", source_identity.record(Path(__file__).parents[1]))
    deadline = time.monotonic() + config["limits"]["wall_s"]
    steps = config["steps_per_case"]
    rows = []
    setup_errors = {}
    total = 0
    exhausted = None

    for prepared in plans:
        if exhausted or time.monotonic() >= deadline:
            exhausted = exhausted or "WALL_LIMIT"
            break
        engine = prepared.assets["engine"]
        engine_path = output / engine
        engine_path.mkdir()
        if config.get("capture_poses"):
            prepared = replace(
                prepared, assets={**prepared.assets, "capture_dir": str(engine_path)}
            )
        try:
            source, player, binding, _ = create_player(prepared, directory=engine_path)
        except (OSError, ValueError, RuntimeError) as error:
            setup_errors[engine] = str(error)
            break
        try:
            scene = player.env.scene
            write_json(
                engine_path / "plan.json",
                dict(
                    playback=prepared.record(),
                    jump_loaded_sha256=source.sha256,
                    motion_loaded_sha256=player.motion_source_sha256,
                    binding=binding,
                    physical_contract=scene.physical_contract,
                    collision_readback=scene.collision_readback,
                ),
            )
            for i, speed in enumerate(config["speeds_m_s"]):
                if time.monotonic() >= deadline:
                    exhausted = "WALL_LIMIT"
                    break
                if i:
                    player.reset()
                start = player.execution.tick
                before = scene.actual_ticks
                end_kind, fault = "WINDOW_COMPLETE", None
                controls = FlatControls(
                    speed,
                    start,
                    scene,
                    trigger_ms=config["trigger_ms"],
                    ramp_ms=config["ramp_ms"],
                    deadline=deadline,
                )
                try:
                    run_loop(player, controls, steps=steps)
                except TimeoutError as error:
                    end_kind, fault = "WALL_LIMIT", str(error)
                except PhysicalFault as error:
                    end_kind, fault = "PHYSICAL_FAULT", str(error)
                except (ValueError, RuntimeError, FloatingPointError) as error:
                    end_kind, fault = "ENGINEERING_ERROR", str(error)
                consumed = scene.actual_ticks - before
                total += consumed
                arrays = player.trace()
                trace_issue = _trace_error(arrays, consumed, complete=end_kind == "WINDOW_COMPLETE")
                events = [{**e, "tick": e["tick"] - start} for e in player.handover.events]
                expected = [
                    ("jump", config["trigger_ms"]),
                    ("motion", config["trigger_ms"] + prepared.timing["jump_ms"]),
                ]
                tick = np.arange(consumed + 1)
                jump_held = (tick > expected[0][1]) & (tick <= expected[1][1])
                if end_kind == "WINDOW_COMPLETE" and (
                    consumed != steps
                    or trace_issue
                    or [(e["owner"], e["tick"]) for e in events] != expected
                    or not np.array_equal(arrays["jump_owner"], jump_held)
                ):
                    end_kind, fault = (
                        "ENGINEERING_ERROR",
                        (trace_issue or "Actual physical steps or relay handoff differ from plan"),
                    )
                trace = engine_path / f"case_{i}.npz"
                write_npz(trace, arrays)
                capture = None
                if config.get("capture_poses"):
                    capture_dir = engine_path / f"capture_{i}"
                    player.save_capture(capture_dir)
                    capture = dict(
                        path=str(capture_dir / "capture.json"),
                        sha256=file_sha256(capture_dir / "capture.json"),
                    )
                final_command = arrays["command"][-1] if not trace_issue else None
                rows.append(
                    dict(
                        engine=engine,
                        environment_id=0,
                        speed_m_s=speed,
                        last_applied_command=final_command.tolist()
                        if final_command is not None and np.isfinite(final_command).all()
                        else None,
                        physics=consumed,
                        actual_active_time_s=consumed * 0.001,
                        jump_owner_time_s=(
                            float(np.count_nonzero(arrays["jump_owner"][1:])) * 0.001
                            if not trace_issue
                            else None
                        ),
                        task_outcome="UNKNOWN",
                        end_kind=end_kind,
                        events=events,
                        fault=fault,
                        trace_issue=trace_issue,
                        trace=str(trace),
                        trace_sha256=file_sha256(trace),
                        **({"capture": capture} if capture is not None else {}),
                    )
                )
                write_json(output / "cases.json", rows)
                if (
                    sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
                    > config["limits"]["storage_bytes"]
                ):
                    exhausted = "STORAGE_LIMIT"
                    break
                if end_kind == "WALL_LIMIT":
                    exhausted = end_kind
                    break
        except (AttributeError, OSError, ValueError, RuntimeError) as error:
            setup_errors[engine] = str(error)
            break
        finally:
            player.close()
    completed = {(row["engine"], row["speed_m_s"]) for row in rows}
    result = dict(
        status="COMPLETE"
        if total == scheduled
        and not (exhausted or setup_errors)
        and all(row["end_kind"] == "WINDOW_COMPLETE" for row in rows)
        else "PARTIAL",
        version=VERSION,
        readback=READBACK,
        actual_integration_steps=total,
        protocol_sha256=json_digest(config),
        cases=rows,
        not_run=[
            dict(engine=engine, speed_m_s=speed, environment_id=0, end_kind=exhausted or "NOT_RUN")
            for engine in config["engines"]
            for speed in config["speeds_m_s"]
            if (engine, speed) not in completed
        ],
        limit_reached=exhausted,
        setup_errors=setup_errors,
        capability_accepted=False,
        physical_equivalence_claimed=False,
        PPO_updates=0,
    )
    write_json(output / "result.json", result)
    return result
