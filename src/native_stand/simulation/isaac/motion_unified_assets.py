"""v3 bank, plant and measured zero-PPO qualification boundaries."""

from __future__ import annotations

import math
from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.tasks.motion import complete_matrix as matrix
from native_stand.tasks.motion import drop_receive
from native_stand.tasks.motion import unified_level as u

DEFAULT = "source_motion_tgs"
TGS128 = "motion_impact_tgs128_8_v1"
PROGRESSIVE_EVIDENCE_VERSION = "motion_downhill_native_physics_v2"
OUTCOME_EVIDENCE_VERSION = "motion_downhill_native_physics_v4"
MAX_DIAGNOSTIC_FORCE_BY_WEIGHT = 40.0
RUNOUT_MAX_VERIFIED_IMPULSE_MPS = 0.50  # whole-robot vertical momentum per kg, per 1 ms
DESCENT_PROBE_TREADS = {"single": (1,), "transition": (1, 2), "ten_tail": (9, 10)}


def physical_identity(job):
    from native_stand.tasks.motion.branch_state import confirmation_execution_identity

    return confirmation_execution_identity(job)


def read_banks(job, *, expected_asset_sha256):
    config = job.assets.get(u.ASSET_KEY)
    if job.curriculum.version not in u.COURSE_REWARDS:
        if config is not None:
            raise ValueError("Motion v3 banks are only valid with the v3 course")
        return None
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
        raise ValueError("Motion v3 requires 31D/881D, 050/80 and the original V4 limits")
    from .motion_relay_assets import validate_gpu_sharing
    from .motion_unified_poses import DROP_BANK, RECEIVE_BANK

    validate_gpu_sharing(job)

    paths = RuntimePaths.from_assets(job.assets)
    banks = []
    for key, version, groups, width in (
        ("receive", RECEIVE_BANK, u.RECEIVE_LEVELS, 4 * len(u.RECEIVE_HEIGHTS)),
        ("drop", DROP_BANK, u.DROP_LEVELS, 5 * len(u.DROP_LENGTHS)),
    ):
        ref = config[key]
        if (
            set(ref) != {"path", "sha256"}
            or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]
        ):
            raise ValueError("Motion v3 bank identity differs: " + key)
        bank = paths.read(ref["path"])
        names = bank["joint_names"]
        if (
            bank["version"] != version
            or bank["asset_sha256"] != expected_asset_sha256
            or len(names) != len(set(names))
            or len(bank["levels"]) != len(groups)
        ):
            raise ValueError("Motion v3 bank parent geometry or layout differs")
        for i, rows in enumerate(bank["levels"]):
            if len(rows) != width:
                raise ValueError("Motion v3 bank does not cover its declared pose bins")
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
                        raise ValueError("Motion v3 malformed seed " + label)
                if (
                    not 0 <= row["closure_m"] <= 1e-4
                    or not row["chassis_gap_m"] >= 0.02
                    or not row["min_gap_m"] >= -1e-5
                    or not math.isfinite(row["height_m"])
                    or abs(sum(v * v for v in row["quaternion"]) - 1) > 1e-6
                    or math.hypot(*row["angular_w"])
                    > (groups[i][3] if key == "receive" else groups[i][4]) + 1e-6
                ):
                    raise ValueError("Motion v3 seed violates geometric margins")
                if key == "receive" and (
                    row["nominal_height_m"] != u.RECEIVE_HEIGHTS[j // 4]
                    or not 0 <= row["geometry_envelope_fraction"] <= 1
                    or abs(row["vertical_mps"]) > groups[i][4] + 1e-6
                ):
                    raise ValueError("Motion v3 receive height/rate differs")
                if key == "drop" and (
                    row["nominal_leg_length_m"] != u.DROP_LENGTHS[j // 5]
                    or any(
                        abs(x - row["nominal_leg_length_m"]) > 1e-5
                        for x in row["hip_to_wheel_lengths_m"]
                    )
                ):
                    raise ValueError("Motion v3 drop hip-wheel length differs")
        banks.append(bank)
    if banks[0]["joint_names"] != banks[1]["joint_names"]:
        raise ValueError("Motion v3 release banks must bind the same articulation order")
    m09 = job.curriculum.version == drop_receive.COURSE
    reference = job.assets.get(drop_receive.POSE_ASSET)
    if m09 != bool(reference):
        raise ValueError("The M09 course and its release bank must be selected together")
    if m09:
        if file_sha256(paths.resolve(reference["path"])) != reference["sha256"]:
            raise ValueError("M09 closed-chain release bank SHA differs")
        bank = paths.read(reference["path"])
        expected = [list(angles) for angles in drop_receive.ATTITUDES]
        if (
            bank["version"] != drop_receive.POSE_VERSION
            or bank["asset_sha256"] != expected_asset_sha256
            or bank["joint_names"] != banks[1]["joint_names"]
            or len(bank["levels"]) != 1
            or [row["pitch_roll_deg"] for row in bank["levels"][0]] != expected
        ):
            raise ValueError("M09 closed-chain release bank scope differs")
        for row in bank["levels"][0]:
            if (
                not 0 <= row["closure_m"] <= 1e-4
                or not abs(min(row["wheel_gaps_m"])) <= 1e-5
                or not row["chassis_gap_m"] >= 0.02
                or not row["min_gap_m"] >= -1e-5
                or not math.isfinite(row["height_m"])
                or len(row["q"]) != len(bank["joint_names"])
                or not all(math.isfinite(x) for x in row["q"])
                or len(row["dq"]) != len(bank["joint_names"])
                or any(row["dq"])
                or row["angular_w"] != [0, 0, 0]
                or abs(sum(x * x for x in row["quaternion"]) - 1) > 1e-6
                or not all(0 < abs(x) * 3.6 < 80 for x in row["wheel_gain"])
            ):
                raise ValueError("M09 release bank geometry or wheel initial state differs")
        banks.append(bank)
    return banks


def require_physical_evidence(job):
    """Train only after the same source and solver passed the bounded drop grid."""
    config = job.assets[u.ASSET_KEY]
    ref = config["physical_evidence"]
    if not ref:
        raise ValueError("Motion v3 needs zero-PPO 25–35 cm physical acceptance before a worker")
    paths = RuntimePaths.from_assets(job.assets)
    path = paths.resolve(ref["path"])
    evidence = read_json(path)
    if (
        set(ref) != {"path", "sha256"}
        or file_sha256(path) != ref["sha256"]
        or evidence["version"] != "motion_v3_drop_physical_gate_v1"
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
        raise ValueError("Motion v3 physical qualification differs from this frozen job")
    return evidence


def require_downhill_evidence(job):
    """A static mesh declaration alone cannot qualify the new collision path."""
    from native_stand.tasks.motion import downhill as d

    ref = job.assets.get(d.EVIDENCE_KEY)
    if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
        raise ValueError(
            "Motion downhill requires a zero-PPO native contact report before training"
        )
    paths = RuntimePaths.from_assets(job.assets)
    path = paths.resolve(ref["path"])
    if file_sha256(path) != ref["sha256"]:
        raise ValueError("Motion downhill physical receipt SHA differs")
    evidence = read_json(path)
    if job.curriculum.version in u.OUTCOME_COURSES:
        return _require_runout_evidence(job, evidence, paths)
    if job.curriculum.version == u.PROGRESSIVE_COURSE:
        return _require_progressive_evidence(job, evidence, paths)
    if (
        evidence.get("version") != "motion_downhill_native_physics_v1"
        or evidence.get("status") != "PASSED"
        or evidence.get("ppo_updates") != 0
        or evidence.get("plant_sha256") != physical_identity(job)
        or evidence.get("source_sha256") != job.initialization.sha256
        or evidence.get("solver_request") != job.assets[u.ASSET_KEY]["solver"]
        or evidence.get("geometry") != d.geometry_configuration()
        or not evidence.get("spawn_and_surface_verified")
        or not evidence.get("contact_pairs_verified")
        or not evidence.get("last_tread_collision_verified")
        or not evidence.get("no_runtime_fault")
        or not 0 <= evidence.get("max_closure_m", math.inf) <= 0.002
        or not 0 <= evidence.get("max_wheel_penetration_m", math.inf) <= 0.001
    ):
        raise ValueError("Motion downhill contact/geometry qualification differs from this job")
    if job.curriculum.version == u.MIXED_COURSE:
        coverage = evidence.get("ten_riser_coverage", {})
        if (
            coverage.get("first_episode_capture_ticks", 0) < 4720
            or coverage.get("last_verified_tread") != d.MAX_RISERS
            or coverage.get("post_last_contact_ticks", 0) < d.FINISH_DWELL_STEPS * 10
            or coverage.get("physx_pair_data_clock_ms") != 1
        ):
            raise ValueError("Motion v5 requires a ten-riser native trace through final recovery")
    return evidence


def _require_runout_evidence(job, evidence, paths):
    from native_stand.artifacts.branch_initialization import read_branch
    from native_stand.artifacts.source_identity import record
    from native_stand.tasks.motion import downhill as d

    branch = read_branch(job.assets)
    parent = branch["source_run"]
    probe = evidence.get("qualification_source", {})
    descent = evidence.get("high_speed", {})
    receipt_names = {
        "v6_checkpoint",
        "v6_rough",
        "v7_rough",
        "high_speed_contact",
        "high_speed_trace",
        "high_speed_runout_loads",
        "high_speed_contact_map",
        "high_speed_momentum",
        "flat_regression",
        "flat_v6",
        "flat_v7",
    }
    directions = {"forward": d.OUTCOME_SPEED_MPS, "reverse": -d.OUTCOME_SPEED_MPS}
    rough_conditions = sorted(
        [family, sign] for family in u.ROUGH_FAMILIES.values() for sign in (-1, 1)
    )
    if (
        evidence.get("version") != OUTCOME_EVIDENCE_VERSION
        or evidence.get("status") != "PASSED"
        or evidence.get("ppo_updates") != 0
        or evidence.get("qualification_scope") != "engine_geometry_and_execution_only"
        or evidence.get("plant_sha256") != physical_identity(job)
        or evidence.get("modules_sha256") != record(job.source_root)["modules_sha256"]
        or evidence.get("solver_request") != job.assets[u.ASSET_KEY]["solver"]
        or evidence.get("geometry") != d.geometry_configuration()
        or probe.get("v6_run_sha256") != parent["sha256"]
        or probe.get("logical_run_id") != paths.read(parent["path"])["logical_run_id"]
        or not 0 < probe.get("model_local_update", 0) <= branch["selected"]["model_local_update"]
        or set(descent) != directions.keys()
        or any(
            row.get("command_mps") != directions[name]
            or row.get("risers") != d.MAX_RISERS
            or row.get("contact_clock_ms") != 1
            or row.get("natural_approach_covered", 0) < 1
            or not all(
                row.get(key) is True
                for key in (
                    "native_bottom_runout_two_wheels",
                    "readback_rigid_and_isolated",
                    "heading_and_adopted_readback",
                    "no_runtime_fault",
                    "finite",
                )
            )
            or not 0 <= row.get("max_rigid_wheel_penetration_m", math.inf) <= 0.001
            or not 0 <= row.get("max_closure_m", math.inf) <= 0.002
            or not _runout_force_verified(row)
            for name, row in descent.items()
        )
        or evidence.get("rough_conditions") != rough_conditions
        or evidence.get("rough_no_runtime_fault") is not True
        or evidence.get("flat_regression_passed") is not True
        or set(evidence.get("raw_receipts", {})) != receipt_names
    ):
        raise ValueError("Motion v7 needs same-source physical, rough and flat regression evidence")
    raw = evidence["raw_receipts"]
    if probe.get("checkpoint_sha256") != raw["v6_checkpoint"]["sha256"]:
        raise ValueError("Motion v7 diagnostic checkpoint identity differs")
    for ref in raw.values():
        if (
            set(ref) != {"path", "sha256"}
            or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]
        ):
            raise ValueError("Motion v7 raw physical receipt identity differs")
    return evidence


def _runout_force_verified(row):
    """Retain the force alarm; resolve only measured single-tick landing impulses."""
    limit = MAX_DIAGNOSTIC_FORCE_BY_WEIGHT
    peak = row.get("max_contact_force_by_weight", math.inf)
    events = row.get("events_over_force_alarm")
    # Controlled releases isolate the plant from the untrained policy's
    # leg extension and recontacts on the descent before the runout.
    if (
        not math.isfinite(peak)
        or not 0 < row.get("direct_release_peak_force_by_weight", math.inf) <= min(limit, peak)
        or not isinstance(events, list)
        or row.get("force_alarm_samples") != len(events)
    ):
        return False
    if peak <= limit:
        return not events
    if not events:
        return False
    seen = set()
    for event in events:
        key = (event["row"], event["tick"], event["link"])
        dv = event["net_vertical_impulse_per_mass_mps"]
        actual = event["measured_vertical_momentum_change_per_mass_mps"]
        if (
            key in seen
            or event["direct_release"] is not False
            or event["link"] not in ("left_wheel", "right_wheel")
            or not limit < event["force_by_weight"] <= peak
            or not -0.001 <= event["min_separation_m"] <= event["max_separation_m"] <= 0.003
            or not 0.99 <= event["minimum_normal_z"] <= 1.001
            or not 0 < dv <= RUNOUT_MAX_VERIFIED_IMPULSE_MPS
            or not abs(actual - dv) <= max(0.005, 0.05 * dv)
            or not 0 <= event["adjacent_peak_force_by_weight"] <= limit
        ):
            return False
        seen.add(key)
    return max(event["force_by_weight"] for event in events) == peak


def require_matrix_evidence(job, *, donor=None):
    """Gate the actual extended terrain plant before spending the new grant."""
    from native_stand.artifacts.source_identity import record

    paths = RuntimePaths.from_assets(job.assets)
    ref = job.assets.get(matrix.EVIDENCE)
    if (
        not isinstance(ref, dict)
        or set(ref) != {"path", "sha256"}
        or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]
    ):
        raise ValueError("Motion full terrain requires a SHA-bound zero-PPO qualification")
    obj = paths.read(ref["path"])
    settings = job.assets[matrix.SCENE].get("grade_contact")
    if job.assets[matrix.SCENE].get("grade_impact_iterations") == list(
        matrix.GRADE_IMPACT_ITERATIONS_FAST
    ) or (
        job.assets.get(matrix.EVIDENCE) is not None
        and matrix.CURB not in job.assets.get("branch_course", {}).get("targets", {})
    ):
        return _require_tgs64_runout8_evidence(job, obj, paths, donor)
    if job.assets[matrix.SCENE].get("curb_witness"):
        return _require_curb_witness(job, obj, paths, donor)
    if job.assets[matrix.SCENE].get("single_side_witness"):
        return _require_single_side_witness(job, obj, paths, donor)
    rows = obj["geometry_cases"]
    expected = {
        (f, g, h, s)
        for g in (16, 20)
        for s in (-1, 1)
        for f, headings in (
            ("grade", ("uphill", "downhill", "diagonal", "cross")),
            ("single_side", ("lane",)),
        )
        for h in headings
    }
    expected |= {(f, 0, "lane", s) for s in (-1, 1) for f in matrix.FAMILIES[2:]}
    version = "motion_full_matrix_zero_ppo_native_v1"
    baseline = obj
    if settings is not None:
        version = "motion_full_matrix_grade_contact_zero_ppo_v2"
        if donor is None or obj["raw_receipts"].get("unchanged_matrix") != donor.assets.get(
            matrix.EVIDENCE
        ):
            raise ValueError("Motion grade repair must retain its frozen non-grade qualifications")
        baseline = require_matrix_evidence(donor)
        expected = {key for key in expected if key[0] == "grade"}

    def penetration(r):
        if settings is None:
            return r["max_native_penetration_m"]
        return r.get("max_exact_plane_penetration_m", math.inf)

    if (
        obj.get("version") != version
        or obj.get("modules_sha256") != record(job.source_root)["modules_sha256"]
        or obj.get("plant_sha256") != physical_identity(job)
        or obj.get("source_sha256") != job.initialization.sha256
        or obj.get("ppo_updates") != 0
        or obj.get("physics_dt_ms") != 1
        or {(r["family"], r["grade_deg"], r["heading"], r["direction"]) for r in rows} != expected
        or len(rows) != len(expected)
        or not {"native_contacts", "actual_geometry", "push_and_spin"}
        <= baseline["raw_receipts"].keys()
        or not baseline.get("zero_command_identity_verified")
        or not baseline.get("spin_visible_intent_both_directions")
        or not baseline.get("external_wrench_evidence")
        or any(
            not r.get("isolated")
            or not r.get("watertight")
            or not r.get("main_wheel_real_contact")
            or not r.get("finite")
            or r.get("runtime_fault") is not False
            or not 0 <= r["max_closure_m"] <= 0.002
            or not 0 <= penetration(r) <= 0.001
            or not 0 <= r["max_contact_height_error_m"] <= 0.002
            for r in rows
        )
    ):
        raise ValueError(
            "Motion full matrix scene, force, signal or native physics qualification failed"
        )
    for artifact in obj["raw_receipts"].values():
        if (
            set(artifact) != {"path", "sha256"}
            or file_sha256(paths.resolve(artifact["path"])) != artifact["sha256"]
        ):
            raise ValueError("Motion full matrix raw evidence changed")
    if settings is not None:
        _require_grade_contact_stress(job, obj, paths, settings)
    return obj


def validate_grade_contact_continuation(job, donor, branch):
    """Validate the repair and return the frozen owner of the descent receipt."""
    from native_stand.artifacts.branch_initialization import CONTINUED_COURSE, read_branch
    from native_stand.experiments.config import job_from_record
    from native_stand.tasks.motion import downhill

    previous = donor.assets["branch_course"]
    current = job.assets["branch_course"]
    scenes = matrix.scene_configurations()
    scene = job.assets.get(matrix.SCENE)
    if scene not in scenes[1:]:
        raise ValueError("Unknown Motion terrain contact repair")
    donor_scene = scenes[scenes.index(scene) - 1]
    expected = {
        **previous,
        "confirmation_execution_sha256": current["confirmation_execution_sha256"],
    }
    if (
        branch["version"] != CONTINUED_COURSE
        or branch.get("downhill_transition")
        or branch.get("preserve_course")
        or job.assets.get("new_independent_authorization") is not False
        or donor.curriculum.version != matrix.COURSE
        or donor.assets.get(matrix.SCENE) != donor_scene
        or current != expected
        or current["confirmation_execution_sha256"] == previous["confirmation_execution_sha256"]
        or branch.get("new_authorization")
        or job.limits.smoke_updates
        or job.limits.formal_updates != branch["shared_remaining_updates"]
        or job.limits.chain_wall_s is not None
        or job.limits.sample_limit is not None
        or not job.notifications.enabled
        or job.notifications != donor.notifications
        or any(
            job.assets.get(key) != donor.assets.get(key)
            for key in (u.ASSET_KEY, downhill.SCENE_KEY, downhill.EVIDENCE_KEY)
        )
        or any(
            getattr(job.runtime, k) != getattr(donor.runtime, k) for k in ("envs", "steps_per_env")
        )
    ):
        raise ValueError("Motion grade repair must keep the v8 course and unused formal credit")
    if donor_scene == scenes[0]:
        return donor

    # Repairs reuse the original v8 descent receipt. Traverse the verified
    # continuation chain to validate it against its original frozen spec.
    lineage = read_branch(donor.assets)
    if lineage is None or lineage["version"] != CONTINUED_COURSE:
        raise ValueError("Motion contact repair needs the settled terrain repair lineage")
    paths = RuntimePaths.from_assets(donor.assets)
    original = job_from_record(paths.read(lineage["source_run"]["path"])["config"])
    return validate_grade_contact_continuation(donor, original, lineage)


def _require_tgs64_runout8_evidence(job, evidence, paths, donor):
    """Gate the TGS 64/8 + 8m-runout + no-curb continuation with fresh zero-PPO evidence."""
    from native_stand.artifacts.source_identity import record
    from native_stand.tasks.motion import downhill as d

    receipts = evidence.get("raw_receipts", {})
    if (
        donor is None
        or evidence.get("version") != "motion_full_matrix_tgs64_runout8_zero_ppo_v1"
        or evidence.get("status") != "PASSED"
        or evidence.get("source_sha256") != job.initialization.sha256
        or evidence.get("modules_sha256") != record(job.source_root)["modules_sha256"]
        or evidence.get("plant_sha256") != physical_identity(job)
        or evidence.get("ppo_updates") != 0
        or evidence.get("physics_dt_ms") != 1
        or evidence.get("downhill_geometry") != d.geometry_configuration(extended_runout=True)
        or set(receipts) != {"full", "grade20", "downhill_runout"}
    ):
        raise ValueError("Motion TGS 64/8 + 8m runout requires fresh zero-PPO evidence")
    raw = {}
    for key, ref in receipts.items():
        if (
            not isinstance(ref, dict)
            or set(ref) != {"path", "sha256"}
            or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]
        ):
            raise ValueError("Motion TGS 64/8 receipt SHA differs: " + key)
        raw[key] = paths.read(ref["path"])
    for key, min_envs, min_ticks in (("full", job.runtime.envs, 3200), ("grade20", 64, 2000)):
        row = raw[key]
        scene = row.get("actual_scene", {})
        solver = scene.get("solver_scope", {})
        groups = row.get("families", {})
        if (
            row.get("source_sha256") != job.initialization.sha256
            or row.get("modules_sha256") != evidence["modules_sha256"]
            or row.get("ppo_updates") != 0
            or row.get("dt_ms") != 1
            or row.get("envs", 0) < min_envs
            or row.get("native_ticks", 0) < min_ticks
            or row.get("result_fault") is not None
            or row.get("rigid_material") is not True
            or scene.get("isolated_meshes") is not True
            or solver.get("regular_grade")
            not in (
                list(matrix.GRADE_IMPACT_ITERATIONS),
                list(matrix.GRADE_IMPACT_ITERATIONS_FAST),
            )
            or not 0 < solver.get("regular_grade_count", 0) <= solver.get("terrain_count", 0)
            or not {"grade:+1", "grade:-1", "single_side:+1", "single_side:-1"} <= groups.keys()
            or any(
                not -0.005 < groups[name].get("lowest_protection_m", -math.inf) <= 0
                or not 0 <= groups[name].get("max_closure_m", math.inf) <= 0.002
                for name in ("grade:+1", "grade:-1", "single_side:+1", "single_side:-1")
            )
        ):
            raise ValueError("Motion TGS 64/8 zero-PPO slope/single-side check failed: " + key)
    if raw["grade20"].get("grade_loaded_rows", 0) < 6:
        raise ValueError("Motion TGS 64/8 requires 20-deg loaded grade verification")
    dh = raw["downhill_runout"]
    if (
        dh.get("ppo_updates") != 0
        or dh.get("runout_m") != d.EXTENDED_RUNOUT_M
        or dh.get("road_exit_count", -1) != 0
        or dh.get("reached_runout_count", 0) <= 0
        or dh.get("completed_count", 0) <= 0
        or dh.get("flat_baseline_regressed") is not False
    ):
        raise ValueError("Motion 8m downhill runout zero-PPO check failed")
    return evidence


def _require_curb_witness(job, evidence, paths, donor):
    """Require measured curb contacts and a paired reconstruction of the last fault."""
    from native_stand.artifacts.branch_initialization import read_branch
    from native_stand.artifacts.source_identity import record
    from native_stand.experiments.config import job_from_record

    receipts = evidence.get("raw_receipts", {})
    if (
        donor is None
        or evidence.get("version") != "motion_full_matrix_curb_witness_zero_ppo_v1"
        or evidence.get("source_sha256") != job.initialization.sha256
        or evidence.get("modules_sha256") != record(job.source_root)["modules_sha256"]
        or evidence.get("plant_sha256") != physical_identity(job)
        or evidence.get("ppo_updates") != 0
        or evidence.get("physics_dt_ms") != 1
        or receipts.get("donor_physics") != donor.assets.get(matrix.EVIDENCE)
        or set(receipts)
        != {"donor_physics", "donor_fault", "saved_old", "saved_new", "curbs", "full", "grade20"}
    ):
        raise ValueError("Motion curb repair must bind the frozen fault and native evidence")
    raw = {}
    for key, ref in receipts.items():
        if (
            set(ref) != {"path", "sha256"}
            or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]
        ):
            raise ValueError("Motion curb contact receipt SHA differs")
        raw[key] = paths.read(ref["path"])
    lineage = read_branch(donor.assets)
    parent = job_from_record(paths.read(lineage["source_run"]["path"])["config"])
    require_matrix_evidence(donor, donor=parent)

    donor_run = Path(paths.resolve(read_branch(job.assets)["source_run"]["path"])).resolve()
    latest_fault = raw["donor_fault"].get("matrix_contact", {})
    old, new = (raw[key].get("saved_pose") or {} for key in ("saved_old", "saved_new"))
    original_geometry = raw["saved_old"].get("actual_scene", {}).get("geometry_sha256")
    n = new.get("translated_reconstructions", 0)
    gap = new.get("original_native_gap_m", math.inf)
    if (
        Path(paths.resolve(receipts["donor_fault"]["path"])).resolve()
        != donor_run.parent / "runtime_fault_detail.json"
        or latest_fault.get("family") != [4]
        or latest_fault.get("matrix_fault") != [True]
        or latest_fault.get("invalid_contact_stream") != [False]
        or not math.isfinite(gap)
        or not gap < -0.005
        or latest_fault.get("minimum_native_gap_m") != [gap]
        or not original_geometry
        or not 0 <= new.get("root_transplant_error_m", math.inf) < 2e-5
        or raw["saved_old"].get("modules_sha256") != record(donor.source_root)["modules_sha256"]
        or raw["saved_old"].get("source_sha256") != job.initialization.sha256
        or old.get("wheel_centers_local_m") != new.get("wheel_centers_local_m")
        or old.get("wheel_axes_world") != new.get("wheel_axes_world")
        or n < 8
        or new.get("verified_corrected") != n
        or new.get("retained_real") != n
        or new.get("retained_reset") != n
        or new.get("synthetic_native_label_only") is not True
        or len(new.get("geometric_bound_m", ())) != n
        or not all(-0.001 <= v <= 0.10 for v in new["geometric_bound_m"])
        or len(new.get("penetration_negative_control_m", ())) != n
        or not all(v < -0.005 for v in new["penetration_negative_control_m"])
    ):
        raise ValueError(
            "Motion curb repair did not separate the archived pose from real penetration"
        )

    conditions = {f"{family}:{sign:+d}" for family in matrix.FAMILIES for sign in (-1, 1)}
    curb_geometry = {
        f"{family}/0": original_geometry[f"{family}/0"] for family in matrix.FAMILIES[2:]
    }
    for key, mode, ticks, envs in (
        ("saved_new", "saved", 100, 32),
        ("curbs", "stress", 2600, 64),
        ("full", "full", 3000, job.runtime.envs),
        ("grade20", "grade20", 2000, 64),
    ):
        row = raw[key]
        scene = row.get("actual_scene", {})
        witness = scene.get("curb_witness", {})
        groups = row.get("families", {})
        scene_geometry = scene.get("geometry_sha256", {})
        solver = scene.get("solver_scope", {})
        if (
            row.get("mode") != mode
            or row.get("source_sha256") != job.initialization.sha256
            or row.get("modules_sha256") != evidence["modules_sha256"]
            or row.get("ppo_updates") != 0
            or row.get("dt_ms") != 1
            or row.get("native_ticks", 0) < ticks
            or row.get("envs", 0) < envs
            or row.get("result_fault") is not None
            or row.get("rigid_material") is not True
            or scene.get("isolated_meshes") is not True
            or any(scene_geometry.get(k) != v for k, v in curb_geometry.items())
            or (
                key == "grade20"
                and ("grade/20" not in scene_geometry or row.get("grade_loaded_rows", 0) < 6)
            )
            or (key != "grade20" and scene_geometry != original_geometry)
            or not scene.get("contact_pairs", {}).get("includes_only_own_lane")
            or solver.get("regular_grade") != list(matrix.GRADE_IMPACT_ITERATIONS)
            or not 0 < solver.get("regular_grade_count", 0) < solver.get("terrain_count", 0)
            or witness.get("version") != matrix.CURB_WITNESS
            or witness.get("same_episode_adjacent_ticks") is not True
            or witness.get("bound_includes_vertical_faces") is not True
            or not conditions <= groups.keys()
            or any(
                groups[name].get("nonzero_team_rows", 0) == 0
                or not -0.005 <= groups[name].get("lowest_protection_m", -math.inf) <= 0
                or not 0 <= groups[name].get("max_closure_m", math.inf) <= 0.002
                for name in conditions
            )
        ):
            raise ValueError(
                "Motion terrain repair needs native contact and closure in each tested condition"
            )
    top = raw["curbs"].get("top_contact_witnesses", {})
    if set(top) != {"6", "7", "8", "9"} or any(
        not any(
            c["load_N"] > 2.0 and c["xyz"][2] > 0.045 and -0.001 <= c["separation_m"] <= 0.002
            for c in case.get("cases", ())
        )
        for case in top.values()
    ):
        raise ValueError("Motion curb repair needs actual main-wheel load on each obstacle top")
    return evidence


def _require_single_side_witness(job, evidence, paths, donor):
    """The prior physical scene is unchanged; qualify only the witness correction."""
    from native_stand.artifacts.branch_initialization import read_branch
    from native_stand.artifacts.source_identity import record
    from native_stand.experiments.config import job_from_record

    receipts = evidence.get("raw_receipts", {})
    if (
        donor is None
        or evidence.get("version") != "motion_full_matrix_single_side_witness_zero_ppo_v1"
        or evidence.get("ppo_updates") != 0
        or evidence.get("physics_dt_ms") != 1
        or evidence.get("source_sha256") != job.initialization.sha256
        or evidence.get("modules_sha256") != record(job.source_root)["modules_sha256"]
        or evidence.get("plant_sha256") != physical_identity(job)
        or receipts.get("donor_physics") != donor.assets.get(matrix.EVIDENCE)
        or set(receipts)
        != {"donor_physics", "old_full", "repaired_full", "grade20", "saved_pose", "donor_fault"}
    ):
        raise ValueError("Motion single-side correction must be bound to its donor and both traces")
    raw = {}
    for key, artifact in receipts.items():
        if (
            set(artifact) != {"path", "sha256"}
            or file_sha256(paths.resolve(artifact["path"])) != artifact["sha256"]
        ):
            raise ValueError("Motion single-side contact qualification receipt changed")
        raw[key] = paths.read(artifact["path"])
    parent = read_branch(donor.assets)["source_run"]["path"]
    ancestor = job_from_record(paths.read(parent)["config"])
    require_matrix_evidence(donor, donor=ancestor)
    for key in ("repaired_full", "grade20"):
        row = raw[key]
        single = row.get("actual_scene", {}).get("single_side_witness", {})
        if (
            row.get("scope") != ("repair_full" if key == "repaired_full" else "repair")
            or row.get("grade_deg") != (8 if key == "repaired_full" else 20)
            or row.get("envs", 0) < (job.runtime.envs if key == "repaired_full" else 72)
            or row.get("source_sha256") != job.initialization.sha256
            or row.get("modules_sha256") != evidence["modules_sha256"]
            or row.get("ppo_updates") != 0
            or row.get("native_ticks", 0) < (2800 if key == "repaired_full" else 2000)
            or row.get("raw_faults") is not None
            or row.get("sample_counts_by_family", {}).get("single_side", 0) < 32
            or row.get("contact_counts", [0, 0, 0])[2] < 32
            or not 0 <= row.get("max_closure_m", math.inf) <= 0.002
            or not -0.005
            <= row.get("minimum_protection_gap_m", {}).get("single_side", -math.inf)
            <= 0
            or single.get("version") != matrix.SINGLE_SIDE_WITNESS
            or single.get("same_episode_adjacent_ticks") is not True
        ):
            raise ValueError(
                "Motion single-side needs safe full-scale and maximum grade contact readback"
            )
    old = raw["old_full"]
    new = raw["repaired_full"]
    replay = raw["saved_pose"]
    control = replay.get("saved_pose_control") or {}
    failure = raw["donor_fault"].get("matrix_contact", {})
    native_gaps = failure.get("minimum_native_gap_m", ())
    failure_path = Path(paths.resolve(receipts["donor_fault"]["path"])).resolve()
    donor_run = Path(paths.resolve(read_branch(job.assets)["source_run"]["path"])).resolve()
    if (
        old.get("scope") != "faithful_exact"
        or old.get("source_sha256") != job.initialization.sha256
        or old.get("ppo_updates") != 0
        or old.get("envs") != job.runtime.envs
        or old.get("seed") != new.get("seed")
        or new["native_ticks"] <= old["native_ticks"]
        or failure_path != donor_run.parent / "runtime_fault_detail.json"
        or failure.get("family") != [2]
        or failure.get("matrix_fault") != [True]
        or not native_gaps
        or not math.isfinite(native_gaps[0])
        or native_gaps[0] >= -0.005
        or replay.get("scope") != "repair_replay"
        or replay.get("source_sha256") != job.initialization.sha256
        or replay.get("modules_sha256") != evidence["modules_sha256"]
        or replay.get("ppo_updates") != 0
        or replay.get("raw_faults") is not None
        or abs(control.get("raw_fault_gap_m", math.inf) - native_gaps[0]) > 1e-8
        or control.get("saved_pose_rows", 0) < 12
        or control.get("safe_reconstructions") != control["saved_pose_rows"]
        or control.get("real_penetration_cases") != control["saved_pose_rows"]
        or control.get("incorrectly_ignored_true_cases") != 0
        or (old.get("events") and not new.get("verified_single_side_corrections"))
    ):
        raise ValueError(
            "Motion single-side needs a matched saved-pose control and the full layout"
        )
    return evidence


def _require_grade_contact_stress(job, evidence, paths, settings):
    material = paths.read(evidence["raw_receipts"]["material_reset_stress"]["path"])
    if (
        job.assets[matrix.SCENE]["wheel_material_write"] != matrix.VERIFIED_WHEEL_MATERIAL
        or material.get("source_sha256") != job.initialization.sha256
        or material.get("modules_sha256") != evidence["modules_sha256"]
        or material.get("ppo_updates") != 0
        or material.get("mixed") is not True
        or material.get("repeated_reset_count", 0) < 600
        or min(material.get(k, 0) for k in ("soft_to_rigid", "rigid_to_soft")) < 40
        or not 0 < material.get("material_reselections", 0) < material.get("rigid_assignments", 0)
        or material.get("failure") != []
    ):
        raise ValueError(
            "Motion wheel material repair requires verified mixed-contact reset stress"
        )
    rows = evidence.get("grade_contact_stress", [])
    if len(rows) < 2 or len({r.get("seed") for r in rows}) != len(rows):
        raise ValueError("Motion grade contact repair needs independent zero-PPO stress seeds")
    checked = set()
    longest = resets = 0
    for case in rows:
        artifact = evidence["raw_receipts"][case["receipt"]]
        row = paths.read(artifact["path"])
        scope = row.get("actual_scope", {})
        contact = scope.get("grade_wheel_contact", {})
        minimum = row.get("minimum_native_gap_m", -math.inf)
        exact = row.get("minimum_exact_grade_gap_m", -math.inf)
        protected = row.get("minimum_protection_gap_m", -math.inf)
        if (
            case["seed"] != row.get("seed")
            or row.get("valid_source_sha256") != job.initialization.sha256
            or row.get("modules_sha256") != evidence["modules_sha256"]
            or row.get("ppo_updates") != 0
            or row.get("native_ticks", 0) < 2000
            or row.get("contacts_observed", 0) < 40
            or row.get("faults") is not None
            or not math.isfinite(minimum)
            or not -0.005 < exact <= 0.0
            or not -0.005 < protected <= 0.0
            or not 0.0 <= row.get("maximum_closure_m", math.inf) <= 0.002
            or scope.get("grade_penetration_geometry") != settings["penetration_geometry"]
            or contact.get("rows", 0) < 20
            or contact.get("other_rows_unchanged") is not True
            or contact.get("rest_offset_m") != settings["rest_offset_m"]
            or len(contact.get("contact_offset_m", [])) != 2
            or any(
                abs(x - settings["main_wheel_contact_offset_m"]) > 1e-7
                for x in contact["contact_offset_m"]
            )
        ):
            raise ValueError(
                "Motion grade repair stress must preserve rigid contact and the 5 mm guard"
            )
        checked.add(case["receipt"])
        longest = max(longest, row["native_ticks"])
        resets += row.get("fully_counted_episode_ends", 0)
    if len(checked) != len(rows) or longest < 5000 or resets < 400:
        raise ValueError(
            "Motion grade repair must cover the original fault horizon and repeated native resets"
        )


def _require_progressive_evidence(job, evidence, paths):
    from native_stand.artifacts.source_identity import module_digests, modules_digest
    from native_stand.tasks.motion import downhill as d

    checks = evidence.get("descent", {})
    get = evidence.get
    if (
        get("version") != PROGRESSIVE_EVIDENCE_VERSION
        or get("status") != "PASSED"
        or get("ppo_updates") != 0
        or get("qualification_scope") != "engine_geometry_and_execution_only"
        or get("plant_sha256") != physical_identity(job)
        or get("source_sha256") != job.initialization.sha256
        or get("modules_sha256") != modules_digest(module_digests(job.source_root))
        or get("solver_request") != job.assets[u.ASSET_KEY]["solver"]
        or get("geometry") != d.geometry_configuration()
        or get("watertight_risers") != list(d.RISERS)
        or set(checks) != DESCENT_PROBE_TREADS.keys()
        or any(
            row.get("verified_treads") != list(DESCENT_PROBE_TREADS[name])
            or row.get("contact_clock_ms") != 1
            or not all(
                row.get(key) is True
                for key in (
                    "isolated_pairs",
                    "rigid_main_wheel_readback",
                    "no_runtime_fault",
                    "finite",
                )
            )
            or not 0 <= row.get("max_closure_m", math.inf) <= 0.002
            or not 0 <= row.get("max_rigid_wheel_penetration_m", math.inf) <= 0.001
            or not 0
            < row.get("max_contact_force_by_weight", math.inf)
            <= MAX_DIAGNOSTIC_FORCE_BY_WEIGHT
            for name, row in checks.items()
        )
        or get("drop_high_passed") is not True
        or get("H1_loaded_nonflat") != sorted(u.ROUGH_FAMILIES.values())
        or get("dynamic_waveforms_verified") != ["burst", "ramp", "step"]
        or set(get("raw_receipts", {})) != {*DESCENT_PROBE_TREADS, "drop_high", "mixed"}
    ):
        raise ValueError("Motion v6 zero-PPO engine/geometry qualification differs from this job")
    for ref in evidence["raw_receipts"].values():
        if (
            set(ref) != {"path", "sha256"}
            or file_sha256(paths.resolve(ref["path"])) != ref["sha256"]
        ):
            raise ValueError("Motion v6 physical raw receipt identity differs")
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
        raise ValueError("Cannot identify v3 articulation solver")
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
        raise ValueError("v3 TGS articulation solver readback does not match")
    return result
