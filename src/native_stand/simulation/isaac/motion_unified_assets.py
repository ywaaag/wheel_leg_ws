"""v3/v4 bank, plant and measured zero-PPO qualification boundaries."""

from __future__ import annotations

import math

from native_stand.artifacts.io import file_sha256, json_digest, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion import unified_v4 as v4

DEFAULT = "source_motion_tgs"
TGS128 = "motion_impact_tgs128_8_v1"


def physical_identity(job):
    from native_stand.tasks.motion.branch_state import confirmation_execution_identity

    return confirmation_execution_identity(job)


def asset_key_for_course(version):
    if version == v4.COURSE:
        return v4.ASSET_KEY
    if version == u.COURSE:
        return u.ASSET_KEY
    return None


def asset_config(job):
    key = asset_key_for_course(job.curriculum.version)
    if key is None:
        return None, None
    return key, job.assets.get(key)


def read_banks(job, *, expected_asset_sha256):
    key = asset_key_for_course(job.curriculum.version)
    if key is None:
        if job.assets.get(u.ASSET_KEY) is not None or job.assets.get(v4.ASSET_KEY) is not None:
            raise ValueError("Unified Motion banks are only valid with unified v3/v4 courses")
        return None
    other = v4.ASSET_KEY if key == u.ASSET_KEY else u.ASSET_KEY
    if job.assets.get(other) is not None:
        raise ValueError("Job cannot declare both v3 and v4 unified asset blocks")
    config = job.assets.get(key)
    if (
        not config
        or set(config) != {"receive", "drop", "solver", "physical_evidence"}
        or config["solver"] not in (DEFAULT, TGS128)
        or job.model.actor_input != 31
        or job.model.critic_input != 881
        or job.action.version != "motion_multiheight020_support_center_050_80_v1"
        or job.action.leg_scale_rad != 0.5
        or job.action.wheel_scale_rad_s != 80
        or tuple(job.control.effort_limits_nm) != (40, 40, 4.8, 40, 40, 4.8)
        or job.assets.get("stair_scene")
    ):
        raise ValueError("Unified Motion requires 31D/881D, 050/80 and the original V4 limits")
    from .motion_relay_assets import validate_gpu_sharing
    from .motion_unified_poses import DROP_BANK, RECEIVE_BANK

    validate_gpu_sharing(job)

    paths = RuntimePaths.from_assets(job.assets)
    banks = []
    for name, version, groups, width in (
        ("receive", RECEIVE_BANK, u.RECEIVE_LEVELS, 4 * len(u.RECEIVE_HEIGHTS)),
        ("drop", DROP_BANK, u.DROP_LEVELS, 5 * len(u.DROP_LENGTHS)),
    ):
        ref = config[name]
        if (
            set(ref) != {"path", "sha256"}
            or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]
        ):
            raise ValueError("Unified Motion bank identity differs: " + name)
        bank = paths.read(ref["path"])
        names = bank["joint_names"]
        if (
            bank["version"] != version
            or bank["asset_sha256"] != expected_asset_sha256
            or len(names) != len(set(names))
            or len(bank["levels"]) != len(groups)
        ):
            raise ValueError("Unified Motion bank parent geometry or layout differs")
        for i, rows in enumerate(bank["levels"]):
            if len(rows) != width:
                raise ValueError("Unified Motion bank does not cover its declared pose bins")
            for j, row in enumerate(rows):
                for label, n in (
                    ("q", len(names)),
                    ("dq", len(names)),
                    ("quaternion", 4),
                    ("wheel_gain", 2),
                    ("angular_w", 3),
                    ("wheel_gaps_m", 2),
                ):
                    if len(row[label]) != n or not all(math.isfinite(x) for x in row[label]):
                        raise ValueError("Unified Motion malformed seed " + label)
                if (
                    not 0 <= row["closure_m"] <= 1e-4
                    or not row["chassis_gap_m"] >= 0.02
                    or not row["min_gap_m"] >= -1e-5
                    or not math.isfinite(row["height_m"])
                    or abs(sum(v * v for v in row["quaternion"]) - 1) > 1e-6
                    or math.hypot(*row["angular_w"])
                    > (groups[i][3] if name == "receive" else groups[i][4]) + 1e-6
                ):
                    raise ValueError("Unified Motion seed violates geometric margins")
                if name == "receive" and (
                    row["nominal_height_m"] != u.RECEIVE_HEIGHTS[j // 4]
                    or not 0 <= row["geometry_envelope_fraction"] <= 1
                    or abs(row["vertical_mps"]) > groups[i][4] + 1e-6
                ):
                    raise ValueError("Unified Motion receive height/rate differs")
                if name == "drop" and (
                    row["nominal_leg_length_m"] != u.DROP_LENGTHS[j // 5]
                    or any(
                        abs(x - row["nominal_leg_length_m"]) > 1e-5
                        for x in row["hip_to_wheel_lengths_m"]
                    )
                ):
                    raise ValueError("Unified Motion drop hip-wheel length differs")
        banks.append(bank)
    if banks[0]["joint_names"] != banks[1]["joint_names"]:
        raise ValueError("Unified Motion release banks must bind the same articulation order")
    return banks


def require_physical_evidence(job):
    """Train only after the same source and solver passed the bounded zero-PPO physical gate."""
    key, config = asset_config(job)
    is_v4 = key == v4.ASSET_KEY
    ref = config["physical_evidence"]
    if not ref:
        raise ValueError(
            "Unified Motion needs zero-PPO 25–35 cm physical acceptance before a worker"
        )
    paths = RuntimePaths.from_assets(job.assets)
    path = paths.resolve(ref["path"])
    evidence = read_json(path)
    expected_version = "motion_v4_physical_gate_v1" if is_v4 else "motion_v3_drop_physical_gate_v1"
    if (
        set(ref) != {"path", "sha256"}
        or file_sha256(path) != ref["sha256"]
        or evidence["version"] != expected_version
        or evidence["status"] != "PASSED"
        or evidence["ppo_updates"] != 0
        or evidence["plant_sha256"] != physical_identity(job)
        or evidence["source_sha256"] != job.initialization.sha256
        or evidence["solver_request"] != config["solver"]
        or evidence["grid_sha256"]
        != json_digest([[h, v] for h in (0.05, 0.10, 0.15, 0.25, 0.35) for v in (0.0, 1.0, 2.0)])
        or not evidence["has_both_modes_all_grid_points"]
        or not evidence["all_high_rows_touched"]
        or not 0 <= evidence["high_closure_m"] <= 0.002
        or not 0 <= evidence["high_wheel_penetration_m"] <= 0.001
    ):
        raise ValueError("Unified Motion physical qualification differs from this frozen job")
    if is_v4 and (
        not evidence.get("stair_down_verified")
        or not evidence.get("rough_h1_verified")
        or not evidence.get("dynamic_schedule_verified")
        or evidence.get("stair_down_steps") != v4.STAIR_DOWN_COUNT
    ):
        raise ValueError(
            "Motion v4 physical qualification must verify stair_down_10, rough_h1, and dynamic_speed"
        )
    return evidence


def configure_solver(cfg, value):
    if value == TGS128:
        from .stair_scene import configure_solver as configure

        configure(cfg, {"position_iterations": 128, "velocity_iterations": 8})


def solver_readback(env, value):
    from pxr import Usd, UsdPhysics

    stage = env.sim.stage
    robot = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    roots = [p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError("Cannot identify unified articulation solver")
    sim = stage.GetPrimAtPath(env.sim.cfg.physics_prim_path)
    result = {"requested": value, "solver_type": sim.GetAttribute("physxScene:solverType").Get()}
    for axis in ("Position", "Velocity"):
        authored = roots[0].GetAttribute(f"physxArticulation:solver{axis}IterationCount").Get()
        lo = sim.GetAttribute(f"physxScene:min{axis}IterationCount").Get()
        hi = sim.GetAttribute(f"physxScene:max{axis}IterationCount").Get()
        if authored is None or lo is None or hi is None:
            raise ValueError("Cannot read effective PhysX iteration limits")
        result[axis.lower() + "_iterations"] = max(lo, min(authored, hi))
    if result["solver_type"] != "TGS" or (
        value == TGS128
        and (result["position_iterations"], result["velocity_iterations"]) != (128, 8)
    ):
        raise ValueError("Unified TGS articulation solver readback does not match")
    return result
