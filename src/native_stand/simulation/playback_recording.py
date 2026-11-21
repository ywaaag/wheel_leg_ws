"""Formal recording entry: existing poses, or a bounded Isaac Jump playback."""

import math
import os
import subprocess
import sys
from itertools import repeat
from pathlib import Path

from native_stand.artifacts import pose_recording, video
from native_stand.artifacts.io import read_json, write_json_new
from native_stand.artifacts.source_release import worker_environment
from native_stand.experiments.config import job_from_record

from .playback import resolve_model_run


def _bound_trace(report, trace, capture):
    report["trace"], report["capture"] = (
        pose_recording.file_ref(trace),
        pose_recording.file_ref(capture),
    )
    spec, poses = pose_recording.load_poses(
        report["trace"], report["capture"], path_mapping=report["path_mapping"]
    )
    ticks = poses["ticks"]
    frames = len(
        pose_recording.frame_ticks(ticks, spec["physics_dt_s"], report["fps"], report["speed"])
    )
    hold = _hold_frames(spec, report["fps"])
    return dict(
        task=spec["task"],
        original_usd=spec["original_usd"],
        frames_source=len(ticks),
        duration_sim_s=(int(ticks[-1]) - int(ticks[0])) * spec["physics_dt_s"],
        frames=frames + hold,
        terminal_hold_frames=hold,
    )


def _hold_frames(spec, fps):
    return round(0.6 * fps) if spec.get("terminal") is not None else 0


def _with_terminal_hold(frames, duration):
    last = None
    for last in frames:
        yield last
    if last is not None:
        yield from repeat(last, duration)


def _bound_jump(report, args, output):
    if args.capture is not None:
        raise ValueError("--capture is metadata for --trace only")
    if args.run is None:
        run, checkpoint, deployment = resolve_model_run(args.checkpoint)
        if deployment:
            raise ValueError("Isaac Jump recording requires a full checkpoint, not an export")
    else:
        run = args.run.resolve(strict=True)
        checkpoint = run / args.checkpoint
    record = pose_recording.file_ref(run / "run.json")
    config = read_json(record["path"])["config"]
    assets = config["assets"]
    levels = assets.get("jump_course", {}).get("levels", [])
    release = assets.get("source_release")
    if (
        config["task"] != "jump"
        or config["backend"] != "isaac"
        or not release
        or assets.get("jump_objective") != "jump_first_takeoff_course_v1"
        or assets.get("jump_compute") != "cuda_firmware_warp_inverse_v1"
        or config["runtime"]["device"] != "cuda:0"
        or not levels
    ):
        raise ValueError("Checkpoint recording requires a published Isaac CUDA Jump skill run")
    release_manifest = pose_recording.verify_ref(release)
    if Path(config["source_root"]).resolve() != Path(release_manifest["path"]).parent / "src":
        raise ValueError("Jump recording source differs from the run's release")
    path = pose_recording.file_ref(checkpoint)
    if args.checkpoint_sha256 is not None and path["sha256"] != args.checkpoint_sha256:
        raise ValueError("Recording checkpoint SHA differs")
    if output.resolve().is_relative_to(run):
        raise ValueError("Write video outside the source training run")
    steps = 600 if args.steps is None else args.steps
    if not 1 <= steps <= 600:
        raise ValueError("Use 1–600 policy steps for bounded Jump recording")
    level = args.course_level
    if level is None:
        level = next(i for i, q in enumerate(levels) if q["objective"] == 2)
    if not 0 <= level < len(levels):
        raise ValueError("Jump recording course level is outside the frozen curriculum")
    if args.sample_seed is not None and not 0 <= args.sample_seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit sampling seed")
    folder = output.with_suffix(".capture")
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Recording capture folder already exists: " + str(folder))
    report.update(
        input="checkpoint",
        task="jump",
        run=str(run),
        run_record=record,
        checkpoint=path,
        source_release=release,
        capture_directory=str(folder),
        environments=1,
        policy_steps_max=steps,
        physics_ticks_max=10 * steps,
        course_level=level,
        lesson=levels[level],
        sample_seed=args.sample_seed,
        actor_mode="deterministic_mean" if args.sample_seed is None else "seeded_raw_normal",
    )


def plan(args):
    output, receipt = video.destination(args.output)
    if not 1 <= args.fps <= 60 or not math.isfinite(args.speed) or not 0.25 <= args.speed <= 4:
        raise ValueError("Use 1–60 FPS and 0.25–4× playback speed")
    report = dict(
        action="record-plan",
        output=str(output),
        receipt=str(receipt),
        fps=args.fps,
        speed=args.speed,
        camera=args.camera,
        path_mapping=(pose_recording.file_ref(args.path_mapping) if args.path_mapping else None),
        writes=False,
        starts_engine=False,
        extra_physics_steps=0,
        PPO_updates=0,
    )
    if args.trace is None:
        _bound_jump(report, args, output)
    else:
        if any(
            x is not None
            for x in (
                args.run,
                args.checkpoint_sha256,
                args.steps,
                args.course_level,
                args.sample_seed,
            )
        ):
            raise ValueError(
                "An offline trace does not accept checkpoint or physical execution options"
            )
        report.update(
            input="trace",
            **_bound_trace(
                report, args.trace, args.capture or args.trace.with_name("capture.json")
            ),
        )
    return report


def _capture_jump(report):
    folder = Path(report["capture_directory"])
    folder.mkdir(mode=0o700, parents=True)
    req = folder / "request.json"
    write_json_new(req, dict(**report, shared_GPU_allowed=True, bounded_physical_io_only=True))
    pose_recording.verify_ref(report["run_record"])
    config = read_json(report["run_record"]["path"])["config"]
    env, cwd = worker_environment(job_from_record(config), run_dir=folder, environment=os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        ENABLE_CAMERAS="0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    log = folder / "capture.log"
    try:
        with log.open("wb") as stream:
            captured = subprocess.run(
                [
                    sys.executable,
                    "-BP",  # Keep the adjacent simulation/mujoco.py out of top-level imports.
                    "-c",
                    "import runpy, sys; from pathlib import Path; "
                    "runpy.run_path(sys.argv[1])['capture'](Path(sys.argv[2]))",
                    str(Path(__file__).with_name("jump_video_capture.py")),
                    str(req),
                ],
                env=env,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=420,
                check=False,
            )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Isaac recording hit its 420 s wall-clock bound; see {log}") from exc
    if captured.returncode:
        raise RuntimeError(f"Isaac recording exited {captured.returncode}; see {log}")
    report.update(
        trace=pose_recording.file_ref(folder / "trace.npz"),
        capture=pose_recording.file_ref(folder / "capture.json"),
    )


def record(report):
    from .usd_pose_video import HEIGHT, WIDTH, render

    video.encoder_path()
    if report["input"] == "checkpoint":
        _capture_jump(report)
    spec, poses = pose_recording.load_poses(
        report["trace"], report["capture"], path_mapping=report["path_mapping"]
    )
    ticks = pose_recording.frame_ticks(
        poses["ticks"], spec["physics_dt_s"], report["fps"], report["speed"]
    )
    hold = _hold_frames(spec, report["fps"])
    with render(spec, poses, ticks, camera=report["camera"], speed=report["speed"]) as (
        stream,
        renderer,
    ):
        return video.encode(
            report["output"],
            _with_terminal_hold(stream, hold),
            width=WIDTH,
            height=HEIGHT,
            fps=report["fps"],
            expected_frames=len(ticks) + hold,
            provenance=dict(
                version="wheel_leg_video_v1",
                task=spec["task"],
                trace=report["trace"],
                capture=report["capture"],
                original_usd=spec["original_usd"],
                checkpoint=spec.get("checkpoint"),
                checkpoint_update=spec.get("checkpoint_update"),
                terminal_hold_frames=hold,
                input=report["input"],
                renderer=renderer,
                speed=report["speed"],
                camera=report["camera"],
                rendered_sim_s=float(ticks[-1] - ticks[0]) * spec["physics_dt_s"],
                physics_ticks_recorded=int(poses["ticks"][-1] - poses["ticks"][0]),
                physics_ticks_executed=spec["actual_physics_ticks"]
                if report["input"] == "checkpoint"
                else 0,
                PPO_updates=0,
                capability_accepted=False,
            ),
        )
