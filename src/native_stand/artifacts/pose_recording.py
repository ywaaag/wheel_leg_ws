"""Common input for offline replay: artifact identity plus recorded rigid poses."""

import math
from pathlib import Path

import numpy as np

from .io import file_sha256, read_json
from .runtime_paths import RuntimePaths

VERSION = "wheel_leg_pose_capture_v1"
FIELDS = ("ticks", "body_names", "body_position_m", "body_quaternion_xyzw")


def file_ref(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=file_sha256(path))


def verify_ref(ref):
    actual = file_ref(ref["path"])
    if actual["sha256"] != ref["sha256"]:
        raise ValueError("Recording file SHA differs: " + actual["path"])
    return actual


def load_poses(trace_ref, capture_ref, *, path_mapping=None):
    verify_ref(trace_ref)
    verify_ref(capture_ref)
    capture = Path(capture_ref["path"])
    spec = read_json(capture)
    if not isinstance(spec, dict):
        raise ValueError("Recording requires a capture.json manifest")
    version = spec.get("version")
    if version == VERSION:
        task = spec.get("task")
    elif version is None and spec.get("PPO_updates") == 0 and "source_release_sha256" in spec:
        task = "jump"  # Original Jump capture sidecars, preserved as written.
    else:
        raise ValueError("Unsupported pose capture version")
    if spec.get("pose_quaternion_order") != "xyzw" or trace_ref["sha256"] != spec.get(
        "trace_sha256"
    ):
        raise ValueError("Capture does not bind this trace SHA or xyzw frame")
    dt = spec.get("physics_dt_s")
    if not isinstance(dt, int | float) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Capture requires the measured physics tick duration")
    if not isinstance(task, str) or not task.isascii() or not 1 <= len(task) <= 32:
        raise ValueError("Invalid capture task label")
    asset = spec.get("original_usd")
    if not isinstance(asset, dict) or not {"path", "sha256"} <= asset.keys():
        raise ValueError("Capture requires an original USD path and SHA")
    path = capture.parent / asset["path"]
    if path_mapping:
        verify_ref(path_mapping)
        path = RuntimePaths.from_assets({"path_mapping": path_mapping}).resolve(path)
    asset = verify_ref(dict(asset, path=str(path)))
    with np.load(trace_ref["path"], allow_pickle=False) as archive:
        if not set(FIELDS) <= set(archive.files):
            raise ValueError("Capture is missing measured poses, body names or physics ticks")
        pose = {key: archive[key] for key in FIELDS}
        for key in ("C_phase", "clearance_m", "normal_N"):
            if key in archive:
                pose[key] = archive[key]
    ticks, names, pos, quat = (pose[k] for k in FIELDS)
    if (
        ticks.ndim != 1
        or not 2 <= len(ticks) <= 12001
        or ticks.dtype.kind not in "iu"
        or int(ticks[0]) < 0
        or np.any(ticks[1:] <= ticks[:-1])
    ):
        raise ValueError("Pose ticks must be strictly increasing integers")
    if (
        names.ndim != 1
        or not 1 <= len(names) <= 256
        or names.dtype.kind != "U"
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid or duplicate rigid-body names")
    n, b = len(ticks), len(names)
    if (
        pos.shape != (n, b, 3)
        or quat.shape != (n, b, 4)
        or pos.dtype.kind != "f"
        or quat.dtype.kind != "f"
        or not np.isfinite(pos).all()
        or not np.isfinite(quat).all()
        or not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=1e-3, rtol=0)
    ):
        raise ValueError("Invalid recorded link position or xyzw quaternion")
    for key, shape in (("C_phase", (n,)), ("clearance_m", (n, 2)), ("normal_N", (n, 2))):
        if key in pose and (
            pose[key].shape != shape
            or pose[key].dtype.kind not in "uif"
            or not np.isfinite(pose[key]).all()
        ):
            raise ValueError("Invalid pose telemetry: " + key)
    terminal = spec.get("terminal_tick")
    if (
        spec.get("recorded_frames", n) != n
        or spec.get("last_pose_tick", int(ticks[-1])) != ticks[-1]
        or (terminal is not None and terminal != ticks[-1])
        or (spec.get("terminal") is not None and not isinstance(spec["terminal"], dict))
    ):
        raise ValueError("Capture count or true terminal pose is missing")
    body = spec.get("root_body", "robot")
    if body not in names:
        raise ValueError("Capture root_body is missing from the observed link order: " + str(body))
    boxes = spec.get("scene_boxes", [])
    if not isinstance(boxes, list) or len(boxes) > 32:
        raise ValueError("scene_boxes must be a bounded list of measured static boxes")
    for box in boxes:
        if not isinstance(box, dict) or set(box) != {"center_m", "size_m"}:
            raise ValueError("Scene box requires center_m and size_m")
        center, size = (np.asarray(box[key], dtype=float) for key in ("center_m", "size_m"))
        if (
            center.shape != (3,)
            or size.shape != (3,)
            or not np.isfinite([center, size]).all()
            or (size <= 0).any()
        ):
            raise ValueError("Invalid measured scene box")
    ground_z = spec.get("ground_z_m", 0.0)
    if not isinstance(ground_z, int | float) or not math.isfinite(ground_z):
        raise ValueError("Invalid ground plane height")
    return dict(spec, task=task, original_usd=asset, root_body=body, ground_z_m=ground_z), pose


def frame_ticks(ticks, tick_seconds, fps, speed):
    seconds = (int(ticks[-1]) - int(ticks[0])) * tick_seconds
    duration = seconds / speed
    if not math.isfinite(duration) or duration * fps > 3599:
        raise ValueError("Recording exceeds the 3600-frame output bound")
    count = max(2, round(duration * fps) + 1)
    return np.linspace(ticks[0], ticks[-1], count)
