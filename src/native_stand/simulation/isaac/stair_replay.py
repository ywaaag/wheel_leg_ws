"""Read-only fixed-weight Stair replay on a SHA-bound Isaac source release."""

from __future__ import annotations

import shutil
import signal
import sys
from pathlib import Path

from native_stand.artifacts.io import file_sha256, read_json, write_json, write_json_new

VERSION = "stair_atomic_isaac_replay_v1"
PARTITIONS = {"qualification", "train", "development", "holdout"}
ROLLING_SPEED_MPS = 0.35  # Frozen v5 rolling-finish metric, in addition to stood.


def bound(ref):
    path = Path(ref["path"])
    if file_sha256(path) != ref["sha256"]:
        raise ValueError(f"Stair frozen identity differs: {path}")
    return path


def ref(path):
    return dict(path=str(Path(path).resolve()), sha256=file_sha256(path))


def validate(protocol):
    if protocol["version"] != VERSION or protocol["partition"] not in PARTITIONS:
        raise ValueError("Explicit Stair Isaac replay version and partition required")
    plant = read_json(bound(protocol["plant"]))
    if plant["config"]["task"] != "stair" or plant["config"]["action"]["version"] != (
        "stair_atomic_physical025_v1"
    ):
        raise ValueError("Replay requires the frozen atomic Stair plant")
    release = plant["source"]["release"]
    manifest = bound(release)
    if manifest.parent / "src" != Path(plant["source"]["root"]):
        raise ValueError("Frozen Stair source root does not match release")
    if (
        protocol["gpu_uuid"] != plant["config"]["assets"]["physical_gpu_uuid"]
        or protocol["shared_GPU_allowed"] is not True
        or protocol["bounded_physical_io_only"] is not True
    ):
        raise ValueError("Replay needs an explicit same-GPU bounded physical I/O allocation")
    groups = protocol["groups"]
    sizes = {len(group["counters"]) for group in groups}
    counters = [c for group in groups for c in group["counters"]]
    if (
        not 1 <= len(groups) <= 8
        or len(sizes) != 1
        or not 1 <= next(iter(sizes)) <= 48
        or len(set(counters)) != len(counters)
        or any(type(x) is not int or x < 1 for x in counters)
        or any(group["level"] not in (0, 2) for group in groups)
    ):
        raise ValueError("Replay requires unique legal reset counters and bounded paired rows")
    models = protocol["models"]
    names = [model["name"] for model in models]
    if not 1 <= len(names) <= 5 or len(set(names)) != len(names):
        raise ValueError("Replay requires a small set of unique candidates")
    for model in models:
        bound(model["checkpoint"])
        if "run" in model:
            bound(model["run"])
            bound(model["semantics"])
        elif protocol["partition"] == "qualification":
            raise ValueError("Qualification requires a complete PPO source and its frozen run")
    if (
        not 100 <= protocol["max_policy_steps"] <= 1300
        or not 30 <= protocol["wall_s"] <= 1800
        or not 8 * 2**20 <= protocol["max_output_bytes"] <= 512 * 2**20
        or protocol["minimum_free_bytes"] < 4 * 2**30
        or protocol["minimum_free_mib"] < 14000
    ):
        raise ValueError("Replay requires finite wall, tick, disk and GPU reserves")
    return plant


def _make_plant(job, template, refs, tap):
    import torch

    from native_stand.artifacts.checkpoint import load_actor_source
    from native_stand.learning.ppo.stair_atomic import inference_spec
    from native_stand.simulation.isaac import stair_backend as backend
    from native_stand.simulation.isaac.legacy_support import activate_view

    motion = load_actor_source(bound(refs["motion_controller"]))
    actor, decoder = backend.load_motion_controller(
        motion.payload, read_json(bound(refs["motion_controller_run"])), template, job
    )
    center = decoder.center.centers(torch.tensor([job.control.height_command_m]))[0].tolist()
    if center != inference_spec(job).output_contract["center_rad"]:
        raise ValueError("Replay does not use the frozen Stair center")
    physical = backend.plant_spec(template, job, motion.payload)
    activate_view(job.assets["frozen_source_root"], job.assets["frozen_bundle"])
    sys.path.insert(0, template["asset_module_root"])
    from isaaclab.app import AppLauncher

    from native_stand.simulation.isaac.motion_backend import framework_binding

    framework = framework_binding(job, AppLauncher)
    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        app = AppLauncher(
            dict(headless=True, device=job.runtime.device, multi_gpu=False, fast_shutdown=True)
        ).app
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    core = None
    try:
        from native_stand.command_v6.runtime.configure import verify_asset_import
        from native_stand.simulation.isaac.environment import environment
        from native_stand.simulation.isaac.stair_skill import StairSkill
        from native_stand.simulation.isaac.stair_training import TrainingEnvironment

        class MeasuredSkill(StairSkill):
            def _terminal_and_next_motion(self, safety_end, guards):
                done, stood = super()._terminal_and_next_motion(safety_end, guards)
                if tap.terminal:
                    tap.terminal(done, stood, safety_end)
                return done, stood

        engine = job.assets[backend.SERIAL_EXECUTION_KEY]
        if engine != backend.PIPELINED_EXECUTION:
            raise ValueError("Replay plant must be the explicit v5 pipelined implementation")
        skill = MeasuredSkill(
            actor,
            decoder,
            decoder,
            reward_version=job.reward.version,
            action_version=job.action.version,
            solver=job.assets["stair_impact_solver"],
            compact_execution=True,
            fused_geometry=True,
        )
        core = environment(
            physical,
            "MotionZeroStudent",
            envs=job.runtime.envs,
            job=job,
            source=None,
            prefix=None,
            corrections=None,
            measurement=tap,
            skill=skill,
        )
        verify_asset_import(physical)
        return TrainingEnvironment(core, app, skill, framework, refs, motion.payload, job=job)
    except BaseException:
        try:
            if core is not None:
                core.close()
        finally:
            app.close()
        raise


def _load(model, plant, job, contract):
    from native_stand.artifacts.checkpoint import load_actor_source, load_source
    from native_stand.artifacts.source_release import verify
    from native_stand.learning.inference import InferenceSpec, from_source
    from native_stand.learning.ppo.stair_atomic import inference_spec

    checkpoint = bound(model["checkpoint"])
    plant_spec = inference_spec(job)
    if "run" in model:
        parent = read_json(bound(model["run"]))
        sem = read_json(bound(model["semantics"]))
        release = parent["source"]["release"]
        manifest = bound(release)
        verify(manifest.parent, expected=release["content_sha256"])
        source = load_source(checkpoint)
        payload = source.payload
        if (
            payload["run_identity"] != model["original_run"]
            or payload["logical_run_id"] != parent["logical_run_id"]
            or payload["source_identity"] != parent["source"]
            or payload["update"] != payload["counters"]["updates"]
            or payload["update"] != model["update"]
            or payload["stage"] != "formal"
            or payload["stair_contract_sha256"] != sem["contract_sha256"]
            or sem["contract_sha256"] != contract
            or any(
                parent["config"][key] != plant["config"][key]
                for key in ("control", "observation", "action")
            )
        ):
            raise ValueError(f"Complete Stair source identity differs: {model['name']}")
    else:
        source = load_actor_source(checkpoint)
    spec = InferenceSpec.from_record(source.payload["inference_spec"])
    if (
        spec.kind != plant_spec.kind
        or spec.input_contract != plant_spec.input_contract
        or spec.output_contract != plant_spec.output_contract
    ):
        raise ValueError("Stair replay Actor physical decoder or MCU input differs")
    return from_source(source, spec).actor


def summarize(rows):
    import numpy as np

    times = [r["confirm_s"] for r in rows if r["rolling"]]
    return dict(
        episodes=len(rows),
        terminal=sum(r["terminal"] for r in rows),
        safety_ended=sum(r["safety_ended"] for r in rows),
        impacted=sum(r["impact_tick"] is not None for r in rows),
        dual_wheel_crossed=sum(r["crossed_tick"] is not None for r in rows),
        whole_cleared=sum(r["whole_clear_s"] is not None for r in rows),
        supported=sum(r["supported_clear_s"] is not None for r in rows),
        confirmed=sum(r["stood"] for r in rows),
        rolling_confirmed=len(times),
        within_1s=sum(t <= 1.0 for t in times),
        confirm_median_s=float(np.median(times)) if times else None,
        confirm_p90_s=float(np.quantile(times, 0.90)) if times else None,
        main_first=sum(r["load_order"] == "main_first" for r in rows),
        auxiliary_first=sum(r["load_order"] == "auxiliary_first" for r in rows),
        simultaneous=sum(r["load_order"] == "simultaneous" for r in rows),
        neither=sum(r["load_order"] == "neither" for r in rows),
    )


def score(summary):
    """Safety, supported rolling success, then time and intermediate evidence."""
    return (
        -summary["safety_ended"],
        summary["rolling_confirmed"],
        summary["confirmed"],
        summary["within_1s"],
        -(summary["confirm_p90_s"] or 100.0),
        -(summary["confirm_median_s"] or 100.0),
        summary["supported"],
        summary["whole_cleared"],
        summary["dual_wheel_crossed"],
    )


def _record(plant, tap, actor, group, protocol, target, model, stop_file):
    import numpy as np
    import torch

    from native_stand.artifacts.io import write_npz
    from native_stand.learning.ppo.assembly import ACTOR_KEY, CONTROL_KEY

    core, skill = plant.core, plant.skill
    progress = skill.progress
    cont = progress.continuous
    catch = cont.edge_catch
    rows = plant.num_envs
    steps = protocol["max_policy_steps"]
    device = core.device
    skill.set_level(group["level"])
    core.identified_dr.episodes.copy_(torch.tensor(group["counters"], device=device) - 1)
    plant.reset()
    if core.identified_dr.episodes.tolist() != group["counters"]:
        raise RuntimeError("Frozen Stair did not reproduce the declared reset counters")
    data = core.robot.data
    distance = core.motion_stair_edges - data.root_pos_w.torch[:, 1]
    initial = (
        torch.cat(
            (
                distance[:, None],
                data.root_pos_w.torch - core.scene.env_origins,
                data.root_quat_w.torch,
                data.root_vel_w.torch,
                data.joint_pos.torch,
                data.joint_vel.torch,
            ),
            dim=-1,
        )
        .cpu()
        .numpy()
    )
    dr = core.identified_dr
    perturbation = (
        torch.cat(
            [
                getattr(dr, key).reshape(rows, -1)
                for key in (
                    "amplitude",
                    "bias",
                    "scales",
                    "strength",
                    "kp",
                    "kd",
                    "kv",
                    "packet_age",
                    "leg_packet_age",
                    "target_delay",
                    "root_mass",
                    "com",
                    "mu",
                    "restitution",
                    "push",
                    "push_steps",
                )
            ],
            dim=-1,
        )
        .cpu()
        .numpy()
        .copy()
    )
    start = core.motion_timing.base.tick
    marks = torch.full((rows, 2), -1, dtype=torch.long, device=device)
    first_terminal = torch.full((rows,), -1, dtype=torch.long, device=device)
    ended_state = torch.zeros((rows, 12), device=device)
    states = torch.empty((steps, rows, 31), device=device)
    physical = torch.empty((steps, rows, 6), device=device)
    previous = torch.empty_like(physical)
    requested_previous = torch.empty_like(physical)
    adopted_after = torch.empty_like(physical)
    owned = torch.zeros((steps, rows), dtype=torch.bool, device=device)
    samples = torch.zeros((steps, rows, 8), device=device)
    tread_z = core.scene.env_origins[:, 2] + core.motion_stair_rise

    def observe():
        tick = core.motion_timing.base.tick - start
        active = first_terminal < 0
        unseen = marks < 0
        events = torch.stack((progress.impact, progress.crossed), -1)
        marks.copy_(torch.where(active[:, None] & unseen & events, tick, marks))

    def terminal(done, stood, safety):
        new = (first_terminal < 0) & done
        tick = core.motion_timing.base.tick - start
        first_terminal.copy_(torch.where(new, tick, first_terminal))
        snapshot = torch.stack(
            (
                stood,
                safety,
                progress.hold,
                progress.impact_speed,
                cont.stand_forward / progress.hold.clamp_min(1),
                cont.impact_ticks,
                cont.whole_clear,
                cont.supported_clear,
                catch.main_onset,
                catch.aux_onset,
                catch.wheel_clear,
                skill.body_weight_N,
            ),
            dim=-1,
        )
        ended_state.copy_(torch.where(new[:, None], snapshot, ended_state))

    print(f"REPLAY {model} {protocol['partition']} level={group['level']} rows={rows}", flush=True)
    tap.observe, tap.terminal = observe, terminal
    interruption = None
    last = 0
    try:
        for i in range(steps):
            if i % 5 == 0 and stop_file.exists():
                interruption = read_json(stop_file)["reason"]
                break
            obs = plant.observations()
            x = obs[ACTOR_KEY]
            target_physical = actor.mean(x)
            states[i].copy_(x)
            physical[i].copy_(target_physical)
            previous[i].copy_(core.motion_timing.base.adopted)
            owned[i].copy_(obs[CONTROL_KEY].flatten() & (first_terminal < 0))
            samples[i].copy_(
                torch.stack(
                    (
                        data.root_lin_vel_w.torch[:, 1],
                        data.root_pos_w.torch[:, 2] - tread_z,
                        progress.hold * 0.001,
                        skill.wheel_top[:, 0],
                        skill.wheel_top[:, 1],
                        progress.crossed,
                        cont.whole_clear >= 0,
                        cont.supported_clear >= 0,
                    ),
                    -1,
                )
            )
            # Keep the real transport adoption, not the next Actor request.
            plant.step(target_physical)
            requested_previous[i].copy_(skill.entry_target)
            adopted_after[i].copy_(core.motion_timing.base.adopted)
            last = i + 1
            if bool((first_terminal >= 0).all()):
                break
    finally:
        tap.observe, tap.terminal = None, None
    ticks = core.motion_timing.base.tick - start
    first = first_terminal.cpu().numpy()
    evidence = ended_state.cpu().numpy()
    events = marks.cpu().numpy()
    where = owned[:last].cpu().numpy()
    tick_idx, row_idx = np.nonzero(where)
    if len(row_idx):
        values = states[:last].cpu().numpy()[where]
        policy = physical[:last].cpu().numpy()[where]
        diag = samples[:last].cpu().numpy()[where]
    else:
        values, policy, diag = np.empty((0, 31)), np.empty((0, 6)), np.empty((0, 8))
    details = []
    for j, (ended, metric, (impact, cross)) in enumerate(zip(first, evidence, events, strict=True)):
        (
            success,
            unsafe,
            hold,
            impact_speed,
            forward,
            elapsed,
            whole,
            support,
            main,
            aux,
            clear,
            weight,
        ) = metric
        main = None if main < 0 or ended < 0 else round(float(main) * 0.001, 3)
        aux = None if aux < 0 or ended < 0 else round(float(aux) * 0.001, 3)
        load_order = (
            "neither"
            if main is None and aux is None
            else "main_first"
            if aux is None or (main is not None and main < aux)
            else "auxiliary_first"
            if main is None or aux < main
            else "simultaneous"
        )
        details.append(
            dict(
                level=group["level"],
                reset_counter=group["counters"][j],
                row=j,
                distance_m=float(initial[j, 0]),
                terminal=bool(ended >= 0),
                terminal_tick=int(ended) if ended >= 0 else None,
                impact_tick=int(impact) if impact >= 0 else None,
                crossed_tick=int(cross) if cross >= 0 else None,
                stood=bool(success),
                safety_ended=bool(unsafe),
                confirm_s=round(float(elapsed) * 0.001, 3) if success else None,
                hold_s=float(hold) * 0.001 if ended >= 0 else None,
                stance_forward_mps=float(forward) if success else None,
                impact_speed_mps=float(impact_speed) if impact >= 0 and ended >= 0 else None,
                rolling=bool(success and forward >= ROLLING_SPEED_MPS),
                whole_clear_s=round(float(whole) * 0.001, 3) if whole >= 0 and ended >= 0 else None,
                supported_clear_s=round(float(support) * 0.001, 3)
                if support >= 0 and ended >= 0
                else None,
                main_load_s=main,
                auxiliary_load_s=aux,
                load_order=load_order,
                body_weight_N=float(weight) if ended >= 0 else None,
            )
        )
    trace = write_npz(
        target,
        dict(
            states=values.astype(np.float32),
            behavior_physical=policy.astype(np.float32),
            row=row_idx,
            pre_action_policy_tick=tick_idx,
            reset_counters=np.asarray(group["counters"]),
            initial=initial,
            perturbation=perturbation,
            telemetry=diag.astype(np.float32),
            telemetry_fields=np.array(
                [
                    "world_forward_mps",
                    "height_above_tread_m",
                    "hold_s",
                    "left_main_tread_N",
                    "right_main_tread_N",
                    "dual_crossed",
                    "whole_clear",
                    "supported_clear",
                ]
            ),
            first_terminal=first,
            events=events,
            previous_adopted=previous[:last].cpu().numpy()[where],
            entry_target=requested_previous[:last].cpu().numpy()[where],
            post_step_adopted=adopted_after[:last].cpu().numpy()[where],
        ),
    )
    record = dict(
        level=group["level"],
        trace=ref(trace),
        episodes=details,
        physics_steps=ticks * rows,
        noise_clock_start_tick=int(start),
        interruption=interruption,
    )
    print(f"ENDED {model} {summarize(details)}", flush=True)
    return record


def execute_frozen_replay(protocol_path):
    from contextlib import contextmanager
    from dataclasses import replace

    import torch

    from native_stand.artifacts.io import json_digest
    from native_stand.artifacts.runtime_paths import execution_job
    from native_stand.artifacts.source_release import verify
    from native_stand.experiments.config import job_from_record
    from native_stand.learning.ppo.performance import Measurement
    from native_stand.learning.ppo.stair_atomic import inference_spec
    from native_stand.simulation.isaac import stair_backend as backend
    from native_stand.simulation.recovery_isaac.backend import require_idle_gpu
    from native_stand.tasks.stair.observations import PRIVILEGED_FIELDS
    from native_stand.tasks.stair.spec import CRITIC

    class Tap(Measurement):
        def __init__(self):
            super().__init__(True, "cuda:0")
            self.observe = self.terminal = None

        @contextmanager
        def section(self, name, **_):
            yield
            if name == "stair.measure_and_score" and self.observe:
                self.observe()

    path = Path(protocol_path)
    protocol = read_json(path)
    source = validate(protocol)
    output = Path(protocol["output"])
    release = source["source"]["release"]
    verify(bound(release).parent, expected=release["content_sha256"])
    if not Path(backend.__file__).resolve().is_relative_to(source["source"]["root"]):
        raise ValueError("Child did not import the frozen Isaac plant")
    job = execution_job(job_from_record(source["config"]))
    backend.validate_job(job)
    template, refs = backend._inputs(job)
    spec = inference_spec(job)
    contract = json_digest(
        dict(
            dependencies={k: v["sha256"] for k, v in refs.items()},
            actor_fields=spec.input_contract,
            crit=CRITIC,
            privileged_fields=PRIVILEGED_FIELDS,
            impact_solver=job.assets["stair_impact_solver"],
            output=spec.output_contract,
        )
    )
    resource = require_idle_gpu(
        protocol["gpu_uuid"],
        dict(
            mode="shared_authorized",
            authorization=ref(path),
            storage_path=str(output),
            minimum_disk_free_bytes=protocol["minimum_free_bytes"],
            minimum_free_MiB=protocol["minimum_free_mib"],
            bounded_physical_io_only=True,
        ),
        allow_bounded_diagnostic_owner=True,
    )
    candidates = [(row, _load(row, source, job, contract)) for row in protocol["models"]]
    job = replace(job, runtime=replace(job.runtime, envs=len(protocol["groups"][0]["counters"])))
    torch.manual_seed(job.runtime.seed)
    tap = Tap()
    scene = _make_plant(job, template, refs, tap)
    results = []
    total = 0
    interrupted = False
    try:
        scene.core.render_enabled = False
        physics = scene.core.motion_stair_readback
        if (
            physics["rise_m"] != 0.2
            or physics["solver"]["position_iterations"] != 64
            or physics["solver"]["velocity_iterations"] != 6
        ):
            raise ValueError("Replay does not match the 20 cm TGS64/6 plant")
        for mid, (model, actor) in enumerate(candidates):
            groups = []
            actor.to(scene.core.device)
            for gid, group in enumerate(protocol["groups"]):
                if (output / "stop.json").exists():
                    interrupted = True
                    break
                if shutil.disk_usage(output).free < protocol["minimum_free_bytes"]:
                    interrupted = True
                    break
                if sum(p.stat().st_size for p in output.iterdir()) > protocol["max_output_bytes"]:
                    raise ValueError("Stair replay exhausted output cap")
                torch.manual_seed(job.runtime.seed)
                with torch.inference_mode():
                    receipt = _record(
                        scene,
                        tap,
                        actor,
                        group,
                        protocol,
                        output / f"model_{mid:02d}_group_{gid:02d}.npz",
                        model["name"],
                        output / "stop.json",
                    )
                groups.append(receipt)
                total += receipt["physics_steps"]
                write_json(
                    output / "progress.json", dict(physics_steps=total, completed_groups=gid + 1)
                )
                if receipt["interruption"]:
                    interrupted = True
                    break
            actor.cpu()
            rows = [ep for group in groups for ep in group["episodes"]]
            results.append(dict(model=model, groups=groups, summary=summarize(rows)))
            if interrupted:
                break
        paired = results[0]["groups"]
        import numpy as np

        for result in results[1:] if not interrupted else []:
            for a, b in zip(paired, result["groups"], strict=True):
                with (
                    np.load(a["trace"]["path"], allow_pickle=False) as x,
                    np.load(b["trace"]["path"], allow_pickle=False) as y,
                ):
                    if not np.allclose(
                        x["initial"], y["initial"], rtol=0, atol=2e-5
                    ) or not np.array_equal(x["perturbation"], y["perturbation"]):
                        raise ValueError(
                            "Paired models did not replay identical resets and perturbations"
                        )
        ranking = sorted(results, key=lambda row: score(row["summary"]), reverse=True)
        write_json_new(
            output / "result.json",
            dict(
                version=VERSION,
                protocol_sha256=file_sha256(path),
                partition=protocol["partition"],
                task="stair",
                diagnostic_source_sha256=file_sha256(__file__),
                source_release=release,
                execution_contract=contract,
                frozen_motion=refs["motion_controller"],
                physics=physics,
                gpu=resource,
                results=results,
                ranking=[r["model"]["name"] for r in ranking],
                physics_steps=total,
                all_cases_executed=not interrupted,
                deterministic_actor_mean=True,
                hardware="NOT_RUN",
            ),
        )
    finally:
        scene.close()
