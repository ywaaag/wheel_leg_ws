"""Load a SHA-bound, offline closed-chain pose bank through Motion's config."""

import math

from native_stand.artifacts.io import file_sha256, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths

ASSET_KEY = "motion_relay_receive_bank"
VERSION = "motion_closed_chain_receive_bank_v1"


def validate_gpu_sharing(job):
    sharing = job.assets.get("motion_relay_gpu_sharing")
    if sharing is not None and (
        set(sharing) - {"mode", "excluded_sessions", "approved_viewers", "approved_stair_runs"}
        or not {"mode", "excluded_sessions", "approved_viewers"} <= set(sharing)
        or sharing["mode"] not in ("shared", "identified_shared")
        or not isinstance(sharing["excluded_sessions"], list)
        or not all(isinstance(x, str) and len(x) == 36 for x in sharing["excluded_sessions"])
        or not isinstance(sharing["approved_viewers"], list)
        or any(
            set(x) != {"executable", "entrypoint"}
            or not isinstance(x["executable"], str)
            or not x["executable"].startswith("/")
            or not isinstance(x["entrypoint"], str)
            or "/" in x["entrypoint"]
            or not x["entrypoint"].endswith(".py")
            for x in sharing["approved_viewers"]
        )
        or not isinstance(sharing.get("approved_stair_runs", []), list)
        or any(
            set(x) != {"path", "session", "run_sha256"}
            or x["session"] not in sharing["excluded_sessions"]
            or not isinstance(x["path"], str)
            or not x["path"].startswith("/")
            or not isinstance(x["run_sha256"], str)
            or len(x["run_sha256"]) != 64
            for x in sharing.get("approved_stair_runs", [])
        )
    ):
        raise ValueError("Motion receive GPU sharing must preserve explicit session exclusions")
    return sharing


def read_bank(job, *, expected_asset_sha256):
    from native_stand.tasks.motion.split_course import RELAY_RECEIVE_COURSE

    ref = job.assets.get(ASSET_KEY)
    if job.curriculum.version != RELAY_RECEIVE_COURSE:
        if ref is not None:
            raise ValueError("Motion receive bank requires its declared course")
        return None
    if not ref or set(ref) != {"path", "sha256"}:
        raise ValueError("Motion receive course requires a SHA-bound closed-chain bank")
    validate_gpu_sharing(job)
    path = RuntimePaths.from_assets(job.assets).resolve(ref["path"])
    if file_sha256(path) != ref["sha256"]:
        raise ValueError("Motion receive pose bank SHA differs")
    bank = read_json(path)
    from native_stand.tasks.motion.relay_receive import LEVELS, POSE_HEIGHTS

    names = bank["joint_names"]
    if (
        bank["version"] != VERSION
        or bank["asset_sha256"] != expected_asset_sha256
        or len(names) != len(set(names))
        or len(bank["levels"]) != len(LEVELS)
        or job.model.actor_input != 31
        or job.model.critic_input != 881
        or job.action.leg_scale_rad != 0.50
        or job.action.wheel_scale_rad_s != 80.0
        or job.assets.get("stair_scene")
        or any(x != "flat" for x in job.assets["branch_course"]["terrain_by_axis"].values())
    ):
        raise ValueError("Motion receive bank must match the independent 31D/050/80 V4 plant")

    def vector(row, key, width):
        return len(row[key]) == width and all(math.isfinite(x) for x in row[key])

    for level in bank["levels"]:
        if len(level) != 4 * len(POSE_HEIGHTS):
            raise ValueError("Motion receive level must cover all six height bins and tilt signs")
        for i, row in enumerate(level):
            if (
                abs(row["height_m"] - (POSE_HEIGHTS[i // 4] + 0.001)) > 1e-6
                or not 0 <= row["closure_m"] <= 1e-4
                or not row["chassis_gap_m"] >= 0.02
                or not vector(row, "q", len(names))
                or not vector(row, "dq", len(names))
                or not vector(row, "quaternion", 4)
                or abs(sum(x * x for x in row["quaternion"]) - 1.0) > 1e-6
                or not vector(row, "wheel_gain", 2)
                or not vector(row, "angular_w", 3)
                or not vector(row, "offline_wheel_gaps_m", 2)
                or not all(0 <= g <= 0.005 for g in row["offline_wheel_gaps_m"])
                or not abs(row["vertical_mps"]) <= 0.12
            ):
                raise ValueError("Motion receive bank contains a malformed pose or contact gap")
    return bank
