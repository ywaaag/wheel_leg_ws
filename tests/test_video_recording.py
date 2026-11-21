"""Portable checks for the formal recording boundary and exact terminal identity."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from native_stand.artifacts import pose_recording
from native_stand.artifacts.io import file_sha256
from native_stand.cli import main

FROZEN_TEST_SCOPE = "PORTABLE"


def sample_trace(tmp_path, *, legacy=False, duplicate=False, missing_terminal=False):
    usd = tmp_path / "original.usda"
    usd.write_text("#usda 1.0")
    path = tmp_path / "trace.npz"
    ticks = [100, 110, 117] if not duplicate else [100, 100, 117]
    np.savez(
        path,
        ticks=ticks,
        body_names=["robot", "wheel"],
        body_position_m=np.zeros((3, 2, 3)),
        body_quaternion_xyzw=np.broadcast_to([0.0, 0.0, 0.0, 1.0], (3, 2, 4)),
    )
    metadata = dict(
        original_usd=dict(path=usd.name, sha256=file_sha256(usd)),
        trace_sha256=file_sha256(path),
        pose_quaternion_order="xyzw",
        physics_dt_s=0.001,
        terminal_tick=118 if missing_terminal else 117,
        PPO_updates=0,
        recorded_frames=3,
    )
    if legacy:
        metadata["source_release_sha256"] = "dummy"
    else:
        metadata.update(
            version=pose_recording.VERSION,
            task="stair",
            scene_boxes=[dict(center_m=[0, 2.5, 0.1], size_m=[5, 5, 0.2])],
        )
    m = tmp_path / "capture.json"
    m.write_text(json.dumps(metadata))
    return path, m, usd


@pytest.mark.parametrize("legacy", [False, True])
def test_offline_record_plan_preserves_the_exact_last_tick_and_never_creates_output(
    tmp_path, capsys, legacy
):
    trace, meta, usd = sample_trace(tmp_path, legacy=legacy)
    output = tmp_path / "missing" / "new.mp4"
    assert (
        main(["record", "--trace", str(trace), "--output", str(output), "--dry-run", "--json"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["task"] == ("jump" if legacy else "stair")
    assert plan["extra_physics_steps"] == 0
    assert not plan["writes"] and not plan["starts_engine"] and not output.parent.exists()
    assert plan["original_usd"]["sha256"] == file_sha256(usd)
    info, arrays = pose_recording.load_poses(plan["trace"], plan["capture"])
    t = pose_recording.frame_ticks(arrays["ticks"], info["physics_dt_s"], 60, 0.25)
    assert t[0] == 100 and t[-1] == 117 and len(t) == 5
    assert plan["capture"]["path"] == str(meta)


@pytest.mark.parametrize("malformed", ["duplicate", "terminal", "asset", "trace"])
def test_offline_record_rejects_mismatched_pose_and_asset_identity(tmp_path, malformed):
    trace, meta, usd = sample_trace(
        tmp_path, duplicate=malformed == "duplicate", missing_terminal=malformed == "terminal"
    )
    if malformed == "asset":
        usd.write_text("another USD on the same path")
    if malformed == "trace":
        trace.write_bytes(trace.read_bytes() + b"extra")
    with pytest.raises(ValueError, match="ticks|terminal|SHA"):
        pose_recording.load_poses(pose_recording.file_ref(trace), pose_recording.file_ref(meta))


def test_jump_record_plan_uses_one_fresh_complete_lesson_without_starting_an_engine(
    tmp_path, capsys, monkeypatch
):
    from native_stand.simulation import playback_recording

    run = tmp_path / "run"
    src = tmp_path / "frozen" / "src"
    src.mkdir(parents=True)
    release = src.parent / "source_release.json"
    release.write_text("{}")
    run.mkdir()
    (run / "run.json").write_text(
        json.dumps(
            dict(
                config=dict(
                    task="jump",
                    backend="isaac",
                    source_root=str(src),
                    runtime={"device": "cuda:0"},
                    assets=dict(
                        source_release=pose_recording.file_ref(release),
                        jump_objective="jump_first_takeoff_course_v1",
                        jump_compute="cuda_firmware_warp_inverse_v1",
                        jump_course={
                            "levels": [{"objective": 0}, {"objective": 1}, {"objective": 2}]
                        },
                    ),
                )
            )
        )
    )
    model = run / "model.pt"
    model.write_bytes(b"test payload, never deserialized on dry-run")

    def refuse(*_args, **_kw):
        pytest.fail("dry-run unexpectedly invoked the Isaac capture")

    monkeypatch.setattr(playback_recording, "_capture_jump", refuse)
    dest = tmp_path / "recordings" / "show.mp4"
    assert (
        main(
            [
                "record",
                "--checkpoint",
                str(model),
                "--steps",
                "301",
                "--sample-seed",
                "42",
                "--output",
                str(dest),
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["checkpoint"]["sha256"] == file_sha256(model)
    assert plan["run"] == str(run) and plan["course_level"] == 2 and plan["sample_seed"] == 42
    assert plan["physics_ticks_max"] == 3010 and plan["PPO_updates"] == 0
    assert not dest.parent.exists()
    assert not Path(plan["capture_directory"]).exists()


def test_capture_keeps_first_terminal_pose_instead_of_end_of_step_or_reset(monkeypatch):
    import torch

    from native_stand.simulation import jump_video_capture as capture

    measurement = capture.PoseMeasurement()
    scene = SimpleNamespace(
        actual_ticks=0,
        scene=SimpleNamespace(env_origins=torch.tensor([[1.0, 0.0, 0.0]])),
        robot=SimpleNamespace(body_names=["robot"]),
    )
    request = {"level": 2, "kind": "ground_active_jump"}
    obs = {"student_actor": torch.zeros((1, 37))}

    def sample(env):
        return dict(
            body_position_m=torch.tensor([[1.0 + float(env.scene.actual_ticks), 0.0, 0.4]]),
            body_quaternion_xyzw=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        )

    monkeypatch.setattr(capture, "_sample_links", sample)
    env = SimpleNamespace(
        scene=scene,
        courses=[SimpleNamespace(level=0)],
        requests=[request],
        reset=lambda: obs,
        device="cpu",
        completed=[],
    )

    def step(raw):
        assert raw.shape == (1, 6)
        for _ in range(10):
            with measurement.section("jump_PhysX_step"):
                scene.actual_ticks += 1
        if scene.actual_ticks == 20:
            env.completed.append(dict(request=request, success=True))
            return dict(dones=[True], extras={"episode_physics_steps": [7]})
        return dict(dones=[False], observations=obs)

    env.step = step
    actor = SimpleNamespace(to=lambda _: None, mean=lambda _: torch.zeros(1, 6))
    arrays, evidence = capture._rollout(
        env,
        actor,
        measurement,
        dict(
            course_level=2,
            policy_steps_max=10,
            physics_ticks_max=100,
            sample_seed=None,
        ),
    )
    assert measurement.observe is None
    assert evidence["terminal_tick"] == 17 and evidence["actual_physics_ticks"] == 20
    assert arrays["ticks"].tolist() == [0, 10, 17]
    assert arrays["body_position_m"][:, 0, 0].tolist() == [0, 10, 17]
