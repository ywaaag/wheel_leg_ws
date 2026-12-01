"""Bounded command/event diagnostics through the existing MotionPlayer physics loop."""

from __future__ import annotations

import dataclasses
import math
import time
from bisect import bisect_right
from operator import itemgetter
from pathlib import Path

import numpy as np

from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json, write_npz
from native_stand.tasks.motion.replication_metrics import summarize, validate_turn_fidelity

VERSION = "motion_replication_probe_v1"
STAIR_VERSION = "motion_stair_probe_v1"
STAIR_SPEED2_VERSION = "motion_stair_probe_v2"
STAIR_VERSIONS = (STAIR_VERSION, STAIR_SPEED2_VERSION)
# Frozen USD reference gradients, transposed from modal_basis.json. Unit vector
# norm, not per-motor peak; these are reference-pose modes, not live decoupling.
MODES = np.array(
    [
        [-0.7071067811726777, -0.7071067812004174, 0, 0],
        [-0.707229012938308, 0.706984528301933, 0, 0],
        [0, 0, 0.7071067811865476, -0.7071067811865476],
        [0, 0, 0.7071603185038644, 0.7070532398154421],
    ]
)


def validate(cfg):
    if (
        cfg["version"] not in (VERSION, "motion_replication_probe_v2", *STAIR_VERSIONS)
        or not 1 <= len(cfg["cases"]) <= 64
    ):
        raise ValueError("Expected bounded replication cases")
    if cfg["version"] in ("motion_replication_probe_v2", *STAIR_VERSIONS) and not cfg["plant"].get(
        "motion_vm1_contract"
    ):
        raise ValueError("Motion replication v2 requires SHA-bound vM1 MuJoCo plant")
    stairs = cfg["version"] in STAIR_VERSIONS
    if stairs:
        from native_stand.tasks.motion.stair_curriculum import validate as validate_course

        from .stair_scene import load_scene

        validate_course(cfg["stair_curriculum"])
        expected = (
            "motion040_stair020_curriculum_v2"
            if cfg["version"] == STAIR_SPEED2_VERSION
            else "motion040_stair020_curriculum_v1"
        )
        if cfg["stair_curriculum"]["version"] != expected:
            raise ValueError("Stair protocol and curriculum versions differ")
        load_scene(cfg["stair_scene"])
        if cfg.get("actor_packet_age_ms") != 20:
            raise ValueError("Stair baseline retains nominal 20ms Actor packet age")
    if not 1 <= cfg["wall_s"] <= 1800 or not 1 <= cfg["max_physics_steps"] <= 2000000:
        raise ValueError("Explicit finite wall/physical limits required")
    if not 1 <= cfg["max_output_bytes"] <= 512 * 2**20:
        raise ValueError("Explicit bounded output required")
    if "actor_packet_age_ms" in cfg and (
        type(cfg["actor_packet_age_ms"]) is not int or cfg["actor_packet_age_ms"] not in (0, 20, 30)
    ):
        raise ValueError("Explicit Actor packet stress must be 0, 20 or 30ms")
    names = set()
    steps = 0
    for c in cfg["cases"]:
        if stairs:
            spawn = c.get("spawn_xy")
            if (
                c.get("command_interpolation") != "linear"
                or type(c.get("stair_trial")) is not bool
                or not isinstance(spawn, list)
                or len(spawn) != 2
                or not all(isinstance(x, int | float) and math.isfinite(x) for x in spawn)
                or abs(spawn[0]) > 1.0
                or not -5 <= spawn[1] <= -0.6
                or c.get("role") != "development"
                or c.get("events")
            ):
                raise ValueError(
                    "Stair baseline requires explicit legal approach spawn/development role"
                )
        if c["name"] in names or Path(c["name"]).name != c["name"]:
            raise ValueError("Unique safe case names required")
        names.add(c["name"])
        if c["role"] not in ("train", "development", "holdout") or type(c["seed"]) is not int:
            raise ValueError("Explicit episode role and seed required")
        if not 5 <= c["duration_s"] <= 60:
            raise ValueError("Bounded 5-60s cases required")
        if not 0 <= c["score_window_s"][0] < c["score_window_s"][1] <= c["duration_s"]:
            raise ValueError("Explicit score window required")
        if "turn_fidelity" in c:
            validate_turn_fidelity(c["turn_fidelity"])
        if "capability" in c:
            from native_stand.tasks.motion.capability_matrix import validate as validate_capability

            validate_capability(c["capability"])
        spin_limit = c.get("pure_spin_endpoint_rad_s")
        if spin_limit is not None and (
            cfg["version"] != "motion_replication_probe_v2"
            or type(spin_limit) not in (int, float)
            or not 2 < abs(spin_limit) <= 15
            or c["role"] == "train"
            or c.get("terrain")
            or c.get("events")
            or c.get("capability", {}).get("ability") != "M03"
            or c["capability"].get("mode") != "spin"
        ):
            raise ValueError("Explicit fixed-weight pure-spin assessment required above 2 rad/s")
        if "transition_checks" in c:
            rows = c["transition_checks"]
            if not isinstance(rows, list) or not rows:
                raise ValueError("Explicit physical transition windows required")
            for spec in rows:
                if (
                    set(spec) != {"windows_s", "roll_peak_rad", "pitch_peak_rad", "steady"}
                    or type(spec["steady"]) is not bool
                    or not 0 < spec["roll_peak_rad"] <= math.radians(8)
                    or not 0 < spec["pitch_peak_rad"] <= math.radians(10)
                    or not spec["windows_s"]
                    or any(
                        not 0 <= start < stop <= c["duration_s"] or stop - start < 0.01
                        for start, stop in spec["windows_s"]
                    )
                ):
                    raise ValueError("Invalid physical transition window")
        if "terrain" in c:
            from .playback_terrain import FAMILIES

            if c["terrain"] not in FAMILIES or not cfg["plant"].get("terrain_scene"):
                raise ValueError("Explicit SHA-bound H1 terrain required")
        if "execution_stress" in c:
            stress = c["execution_stress"]
            if (
                set(stress) != {"version", "friction", "root_mass_scale", "target_ms", "wheel_ms"}
                or stress["version"] != "motion_bounded_execution_stress_v1"
            ):
                raise ValueError("Explicit execution stress contract required")
            if (
                not 0.3 <= stress["friction"] <= 0.8
                or not 0.8 <= stress["root_mass_scale"] <= 1.2
                or stress["target_ms"] not in (0, 5, 10)
                or len(stress["wheel_ms"]) != 2
                or any(type(x) is not int or not 0 <= x <= 20 for x in stress["wheel_ms"])
            ):
                raise ValueError("Bounded execution stress required")
        times = []
        for row in c["commands"]:
            if len(row) != 4 or not all(
                isinstance(x, int | float) and math.isfinite(x) for x in row
            ):
                raise ValueError("Finite time/vx/yaw/height knots required")
            if (
                not 0 <= row[0] < c["duration_s"]
                or abs(row[1]) > 3.6
                or abs(row[2]) > (2 if spin_limit is None else abs(spin_limit))
                or not 0.2 <= row[3] <= 0.4
            ):
                raise ValueError("Command outside declared Motion scope")
            if spin_limit is not None and (
                row[1] != 0 or row[3] != 0.34 or row[2] * spin_limit < 0
            ):
                raise ValueError("High-yaw probe is signed pure spin at 0.34 m")
            times.append(row[0])
            limit = 2.0 if cfg["version"] == STAIR_SPEED2_VERSION else 0.8
            if stairs and (
                row[1] < 0 or row[1] > limit or row[2] != 0 or not 0.34 <= row[3] <= 0.4
            ):
                raise ValueError("Stair baseline outside its versioned forward speed/height scope")
        if (
            not times
            or times[0] != 0
            or any(b <= a for a, b in zip(times, times[1:], strict=False))
        ):
            raise ValueError("Ordered command knots must start at zero")
        if spin_limit is not None and (c["commands"][0][2] != 0 or c["commands"][-1][2] != 0):
            raise ValueError("High-yaw probe must start and return to zero")
        if spin_limit is not None:
            start, stop = c["score_window_s"]
            yaw_in_window = [
                float(command_at(c, start)[1]),
                float(command_at(c, stop)[1]),
                *(row[2] for row in c["commands"] if start < row[0] < stop),
            ]
            if any(abs(value - spin_limit) > 1e-6 for value in yaw_in_window):
                raise ValueError("High-yaw scoring window must hold the declared spin endpoint")
        if stairs:
            if c["commands"][0][1:] != [0, 0, 0.34] or not any(
                row[3] == 0.4 for row in c["commands"]
            ):
                raise ValueError("Stair baseline must raise from .34 to .40 before travel")
            for i, row in enumerate(c["commands"]):
                if row[1] and (i == 0 or c["commands"][i - 1][3] != 0.4 or row[3] != 0.4):
                    raise ValueError("Finish raising height before accelerating")
            if (
                cfg["version"] == STAIR_SPEED2_VERSION
                and max(row[1] for row in c["commands"]) != 2.0
            ):
                raise ValueError("Speed2 baseline must explicitly request 2m/s")
        for e in c.get("events", []):
            if not 0 < e["at_s"] < c["duration_s"]:
                raise ValueError("Event outside episode")
            if e["kind"] == "push_velocity":
                if e["axis"] not in ("forward", "lateral") or abs(e["delta_mps"]) not in (0.5, 1.0):
                    raise ValueError("Explicit .5/1m/s diagnostic state push required")
            elif e["kind"] == "modal":
                if (
                    e["mode"] not in range(4)
                    or e["sign"] not in (-1, 1)
                    or e["peak_Nm"] not in (2, 6)
                    or e["duration_s"] != 0.1
                ):
                    raise ValueError("Explicit unit modal vector peak and 100ms required")
            else:
                raise ValueError("Unsupported physical event")
        steps += round(c["duration_s"] * 1000)
    if steps > cfg["max_physics_steps"] or steps * 650 + 2**20 > cfg["max_output_bytes"]:
        raise ValueError("Insufficient declared physical/output budget")
    return cfg


def command_at(case, seconds):
    knots = case["commands"]
    linear = case.get("command_interpolation") == "linear"
    lookup = seconds if linear else seconds + 1e-9
    left = max(0, bisect_right(knots, lookup, key=itemgetter(0)) - 1)
    if linear:
        a = np.asarray(knots[left][1:], dtype=np.float64)
        if left == len(knots) - 1:
            return a.astype(np.float32)
        b = np.asarray(knots[left + 1][1:], dtype=np.float64)
        fraction = np.clip((seconds - knots[left][0]) / (knots[left + 1][0] - knots[left][0]), 0, 1)
        return (a + (b - a) * fraction).astype(np.float32)
    return np.asarray(knots[left][1:], np.float32)


def event_torque(case, tick):
    tau = np.zeros(6)
    for e in case.get("events", []):
        if e["kind"] == "modal" and round(e["at_s"] * 1000) <= tick < round(
            (e["at_s"] + 0.1) * 1000
        ):
            phase = (tick - round(e["at_s"] * 1000)) / 100
            tau[[0, 1, 3, 4]] += (
                MODES[e["mode"]] * e["sign"] * e["peak_Nm"] * math.sin(math.pi * phase)
            )
    return tau


def prepare(cfg):
    from native_stand.learning.inference import InferenceSpec, load_model
    from native_stand.simulation.playback import plan

    base = cfg["plant"]
    if base.get("terrain_scene"):
        from .playback_terrain import load_atlas

        load_atlas(base["terrain_scene"])
    if base.get("motion_vm1_contract"):
        from .motion_vm1_plant import load_contract

        reference = load_contract(base["motion_vm1_contract"])
        if base["solver_profile"] != reference["solver_profile"]:
            raise ValueError("vM1 plant solver override differs from frozen reference")
    prepared = plan(
        base["run"],
        base["checkpoint"],
        path_mapping=base["path_mapping"],
        checkpoint_sha256=base["sha256"],
        solver_profile=base["solver_profile"],
    )
    ref = cfg["actor"]
    spec = InferenceSpec.from_record(ref["inference"])
    model = load_model(ref["path"], spec, sha256=ref["sha256"])
    if "routing_teachers" in ref:
        from native_stand.learning.distillation.routing import (
            ActionLabels,
            RoutedReference,
            Teacher,
        )

        teachers = []
        for row in ref["routing_teachers"]:
            teacher_spec = InferenceSpec.from_record(row["inference"])
            teachers.append(
                Teacher(
                    row["name"],
                    load_model(row["path"], teacher_spec, sha256=row["sha256"]),
                    ActionLabels(**row["labels"]),
                    row["priority"],
                    {},
                    row["qualified"],
                    row["observation_domain"],
                )
            )
        model = dataclasses.replace(
            model,
            actor=RoutedReference(
                teachers, dict(kind="motion_contract", contract=spec.output_contract), spec.kind
            ),
        )
    for field, digest in (
        ("prefix_onnx", "prefix_sha256"),
        ("prefix_output_contract", "prefix_output_contract_sha256"),
    ):
        if (
            prepared.job.assets.get(field)
            and file_sha256(prepared.job.assets[field]) != prepared.job.assets[digest]
        ):
            raise ValueError("Common player dependency SHA differs: " + field)
    if (
        spec.input_dim != 31
        or spec.kind != "tanh"
        or spec.input_contract["version"] != "multiskill_mcu_v2"
    ):
        raise ValueError("Only explicit deterministic Motion31 Actor supported")
    low, high = spec.output_contract["height_command_range_m"]
    if any(not low <= row[3] <= high for c in cfg["cases"] for row in c["commands"]):
        raise ValueError("Teacher requested outside its own height contract")
    job = dataclasses.replace(
        prepared.job,
        model=dataclasses.replace(
            prepared.job.model,
            actor_hidden_dims=spec.hidden_dims,
            action_version=spec.output_contract["action_version"],
        ),
        action=dataclasses.replace(
            prepared.job.action,
            version=spec.output_contract["action_version"],
            leg_scale_rad=spec.output_contract["leg_halfwidth_rad"],
        ),
    )
    timing = dict(prepared.timing)
    if "actor_packet_age_ms" in cfg:
        for key in ("actor_packet_nominal_ms", "actor_leg_packet_nominal_ms"):
            timing[key] = cfg["actor_packet_age_ms"]
    assets = dict(prepared.assets)
    if base.get("motion_vm1_contract"):
        assets["motion_vm1_contract"] = base["motion_vm1_contract"]
    if cfg.get("version") in STAIR_VERSIONS:
        if (
            spec.output_contract["leg_halfwidth_rad"] != 0.5
            or spec.output_contract["wheel_halfwidth_rad_s"] != 80
        ):
            raise ValueError("Stair baseline retains the source 050/80 action envelope")
        assets["stair_scene"] = cfg["stair_scene"]
    prepared = dataclasses.replace(
        prepared, job=job, output_contract=spec.output_contract, timing=timing, assets=assets
    )
    return prepared, model


def from_file(path, *, dry_run=False, stop_requested=None, diagnostic_controller_factory=None):
    from native_stand.simulation.control_core import ControlCore, build
    from native_stand.simulation.mujoco_playback import MotionPlayer

    cfg = validate(read_json(path))
    prepared, model = prepare(cfg)
    receipt = dict(
        version=cfg["version"],
        actor=cfg["actor"],
        common_plan=prepared.record(),
        protocol_sha256=file_sha256(path),
        PPO_updates=0,
        BC_rounds=0,
        contact_force_readback="mj_contactForce after step/forward; includes positive-distance margin constraints",
        planned_physics_steps=sum(round(c["duration_s"] * 1000) for c in cfg["cases"]),
        starts_engine=not dry_run,
        writes=not dry_run,
    )
    if cfg["version"] in STAIR_VERSIONS:
        receipt.update(
            stair_scene=cfg["stair_scene"],
            stair_curriculum=cfg["stair_curriculum"],
            training_ready=False,
            validation_scope="bounded nominal MuJoCo development baseline; no PPO/BC",
        )
    if dry_run:
        return receipt
    root = Path(cfg["output"])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "protocol.json", cfg)
    binding = build(root / "control.so")
    started = time.monotonic()
    results = []
    total_steps = 0
    write_json(root / "progress.json", dict(physics_steps=0, completed=False))
    for case in cfg["cases"]:
        if stop_requested is not None and stop_requested():
            break
        if time.monotonic() - started >= cfg["wall_s"] or total_steps >= cfg["max_physics_steps"]:
            break
        output = root / case["name"]
        output.mkdir()
        rows = []
        plant = None
        termination = None
        physics = 0
        try:
            case_plan = prepared
            if "terrain" in case:
                terrain_job = dataclasses.replace(
                    prepared.job,
                    assets={**prepared.job.assets, "terrain_scene": cfg["plant"]["terrain_scene"]},
                )
                case_plan = dataclasses.replace(
                    prepared, job=terrain_job, assets={**prepared.assets, "terrain_map": True}
                )
            core = ControlCore(binding, prepared.output_contract)
            controller = (
                diagnostic_controller_factory(case) if diagnostic_controller_factory else None
            )
            plant = MotionPlayer(
                case_plan,
                model.source.payload,
                core,
                actor=model.actor,
                diagnostic_controller=controller,
            )
            plant.recording = False
            if "terrain" in case:
                plant.spawn = case["terrain"]
                # A flat-pose reset in the middle of rough ground can begin
                # with deeply penetrating wheels. Enter from a real flat
                # approach, rather than projecting or certifying that reset.
                direction = next(row[1] for row in case["commands"] if row[1])
                plant.terrain.spawns[plant.spawn][1] = 9.4 if direction < 0 else 2.6
                plant.reset()
            if "execution_stress" in case:
                stress = case["execution_stress"]
                plant.model.geom_friction[:, 0] = stress["friction"]
                plant.model.body_mass[plant.robot_body] *= stress["root_mass_scale"]
                plant.model.body_inertia[plant.robot_body] *= stress["root_mass_scale"]
                plant.execution.timing.update(
                    target_nominal_ms=stress["target_ms"],
                    wheel_transport_nominal_ms=stress["wheel_ms"],
                )
                plant.mj.mj_setConst(plant.model, plant.data)
            if cfg["version"] in STAIR_VERSIONS:
                plant.terrain.spawns["flat"] = list(case["spawn_xy"])
                plant.reset()
            # Same legal position reset; seed changes only a declared tiny root velocity.
            rng = np.random.default_rng(case["seed"])
            jitter = rng.uniform(-0.002, 0.002, 6)
            plant.data.qvel[:6] = jitter
            plant.mj.mj_forward(plant.model, plant.data)
            initial = dict(
                qpos=plant.data.qpos.tolist(),
                qvel=plant.data.qvel.tolist(),
                jitter_contract="root free joint velocity uniform[-.002,.002], linear m/s; angular rad/s",
                actual_physics_dt_s=float(plant.model.opt.timestep),
                actual_solver=plant.solver_readback,
                actual_timing=dict(plant.execution.timing),
                actual_control=dataclasses.asdict(plant.execution.control),
                actual_actuator_ctrlrange=plant.model.actuator_ctrlrange.tolist(),
                actual_actuator_gears=plant.actuator_gears.tolist(),
                actual_model=plant.model_metadata,
                modal_basis_model_leg_order=MODES.tolist(),
            )
            if "execution_stress" in case or "terrain" in case:
                initial["case_environment"] = dict(
                    terrain=case.get("terrain", "flat"),
                    terrain_reset="legal standing on planar approach"
                    if "terrain" in case
                    else "original flat reset",
                    execution_stress=case.get("execution_stress"),
                    friction=plant.model.geom_friction.tolist(),
                    robot_mass=float(plant.model.body_mass[plant.robot_body]),
                )
            if abs(float(plant.model.opt.timestep) - 0.001) > 1e-12:
                raise ValueError("Actual physical clock is not 1ms")
            for tick in range(round(case["duration_s"] * 1000)):
                if tick % 100 == 0 and stop_requested is not None and stop_requested():
                    termination = "stop_requested"
                    break
                if time.monotonic() - started >= cfg["wall_s"]:
                    termination = "wall_limit"
                    break
                pushes = np.zeros(3)
                for e in case.get("events", []):
                    if e["kind"] == "push_velocity" and tick == round(e["at_s"] * 1000):
                        rotation = plant.data.xmat[plant.robot_body].reshape(3, 3)
                        flu = rotation[:, [2, 0, 1]] * [-1.0, -1.0, 1.0]
                        delta = flu[:, 0 if e["axis"] == "forward" else 1] * e["delta_mps"]
                        plant.data.qvel[:3] += delta
                        pushes += delta
                        plant.mj.mj_forward(plant.model, plant.data)
                command = command_at(case, tick * 0.001)
                external = event_torque(case, tick)
                from native_stand.simulation.playback import Controls

                before = plant.actual_physics_steps
                try:
                    plant.step(
                        Controls(
                            vx=float(command[0]), yaw=float(command[1]), height=float(command[2])
                        ),
                        external_torque_nm=external,
                    )
                finally:
                    physics += plant.actual_physics_steps - before
                    total_steps += plant.actual_physics_steps - before
                if tick % 1000 == 999:
                    write_json(
                        root / "progress.json", dict(physics_steps=total_steps, completed=False)
                    )
                s = plant.telemetry()
                r = plant.last_record
                e = plant.execution
                rows.append(
                    dict(
                        time=plant.data.time,
                        command=command.copy(),
                        **{
                            k: s[k]
                            for k in (
                                "vx",
                                "vy",
                                "yaw",
                                "height",
                                "roll",
                                "pitch",
                                "q",
                                "dq",
                                "position_xy",
                            )
                        },
                        vx_world=float(s["vx_world"]),
                        vy_world=float(s["vy_world"]),
                        normal_force_N=[
                            s["normal_force_geometric_right_N"],
                            s["normal_force_geometric_left_N"],
                        ],
                        positive_gap_normal_force_N=[
                            s["positive_gap_normal_force_geometric_right_N"],
                            s["positive_gap_normal_force_geometric_left_N"],
                        ],
                        raw=r["raw"].copy(),
                        observation=r["observation"].copy(),
                        previous=r["previous"].copy(),
                        requested=e.requested.copy(),
                        adopted=e.core.adopted.copy(),
                        raw_PD=e.raw_PD.copy(),
                        driver=e.driver.copy(),
                        motor=e.motor.copy(),
                        NET=e.NET.copy(),
                        external=external.copy(),
                        root_velocity_delta_world=pushes,
                        control_owner=(2 if r["owner"] == "Stair" else 1) if controller else 2,
                        policy_sample=(tick % 10 == 0),
                        actor_input_tick_ms=tick // 10 * 10,
                        physical_observation_age_ms=prepared.timing["actor_packet_nominal_ms"],
                    )
                )
                if "terrain" in case:
                    rows[-1]["terrain"] = s["terrain"]
                if cfg["version"] in STAIR_VERSIONS:
                    from .stair_scene import physical_snapshot

                    rows[-1]["root_z"] = s["root_z"]
                    rows[-1]["root_velocity_world_mps"] = plant.data.qvel[:3].copy()
                    rows[-1].update(physical_snapshot(plant))
                stair_trial = cfg["version"] in STAIR_VERSIONS and case["stair_trial"]
                outside = (
                    abs(s["roll"]) > 0.5
                    or abs(s["pitch"]) > (1.05 if stair_trial else 0.5)
                    or not (
                        0.10 <= s["root_z"] <= 1.0 if stair_trial else 0.12 <= s["height"] <= 0.46
                    )
                )
                if outside:
                    termination = "attitude_or_height_boundary"
                    break
        except Exception as exc:
            termination = f"{type(exc).__name__}: {exc}"
        finally:
            if plant is not None:
                plant.close()
            write_json(root / "progress.json", dict(physics_steps=total_steps, completed=False))
        if rows:
            trace = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
            trace = {
                k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in trace.items()
            }
            write_npz(output / "trace.npz", trace)
            if cfg["version"] in STAIR_VERSIONS and case["stair_trial"]:
                from native_stand.tasks.motion.stair_curriculum import score

                report = score(trace, case, termination, cfg["stair_curriculum"])
            else:
                report = summarize(trace, case, termination, cfg["gates"])
            if cfg["version"] in STAIR_VERSIONS:
                report["teacher_eligible"] = False
                if not case["stair_trial"]:
                    report["flat_control_no_stair_contact"] = not bool(
                        (trace["riser_contact_N"] > 2).any()
                    )
                    if not report["flat_control_no_stair_contact"]:
                        report["passed"] = False
                        report["status"] = "FAILED"
                        report["flat_control_invalid_reason"] = "unexpected stair contact"
                report["mechanical_audit"] = (
                    "NOT_RUN; solver contacts do not cover excluded self pairs"
                )
            # Public dataset identity; one physical episode can never be split by frame.
            mask = trace["policy_sample"].astype(bool)
            key = json_digest(
                dict(protocol=receipt["protocol_sha256"], case=case, actor=cfg["actor"]["sha256"])
            )
            write_npz(
                output / "observations.npz",
                dict(
                    states=trace["observation"][mask],
                    episodes=np.zeros(mask.sum(), int),
                    physical_episode_keys=np.full(mask.sum(), key),
                    roles=np.full(mask.sum(), case["role"]),
                    sample_ids=np.array([f"{key}:{i}" for i in np.flatnonzero(mask)]),
                    control_owner=trace["control_owner"][mask].copy(),
                    transition_valid=np.full(mask.sum(), termination is None),
                    condition_scenario=np.full(mask.sum(), case["scenario"]),
                ),
            )
            report.update(initial_state=initial, trace_sha256=file_sha256(output / "trace.npz"))
        else:
            report = dict(status="UNKNOWN", termination=termination, teacher_eligible=False)
        row = dict(case=case, physics_steps=physics, **report)
        results.append(row)
        write_json(output / "summary.json", row)
        write_json(
            root / "result.json",
            dict(
                **receipt,
                results=results,
                physics_steps=total_steps,
                elapsed_s=time.monotonic() - started,
                all_cases_executed=len(results) == len(cfg["cases"]),
            ),
        )
        if sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) >= cfg["max_output_bytes"]:
            break
    final = dict(
        **receipt,
        results=results,
        physics_steps=total_steps,
        elapsed_s=time.monotonic() - started,
        all_cases_executed=len(results) == len(cfg["cases"]),
        C_binding=binding,
        actual_output_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
    )
    write_json(root / "result.json", final)
    write_json(root / "progress.json", dict(physics_steps=total_steps, completed=True))
    return final
