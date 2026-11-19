"""Standalone Stair entry; the same V4 plant and public PPO lifecycle."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from native_stand.artifacts.io import file_sha256
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.tasks.stair.spec import build_task

BINDINGS = (
    "motion_controller",
    "motion_controller_run",
    "runtime_template",
    "legacy_manifest",
    "pose_library",
    "frozen_source_root",
    "frozen_bundle",
    "framework_dependency",
    "stair_scene",
    "delayed_execution",
    "motor_limits",
    "physical_gpu_uuid",
)


def available(job):
    if job.assets.get("preparation_only") and ("runtime_template" not in job.assets):
        return False, "Stair preparation has no bound V4 plant"
    if importlib.util.find_spec("isaaclab") is None:
        return False, "Stair needs the bound Isaac Lab Python environment"
    return True, ""


def validate_job(job):
    import re

    from native_stand.tasks.motion.delayed_execution import validate_configuration
    from native_stand.tasks.motion.execution_limits import validate as motor_limits
    from native_stand.tasks.stair.course import REVIEW_EVERY

    build_task(job)
    if not re.fullmatch(r"cuda:[0-9]+", job.runtime.device) or not job.runtime.headless:
        raise ValueError("Stair v1 requires an explicit headless CUDA device")
    if REVIEW_EVERY % job.storage.metrics_every_updates:
        raise ValueError("Stair review update must also write normal PPO metrics")
    if job.limits.smoke_updates:
        raise ValueError("Stair uses one formal stage; use --max-updates for bounded GPU smoke")
    prepared = job.assets.get("preparation_only") is True
    runnable = job.limits.formal_updates > 0
    if prepared == runnable:
        raise ValueError(
            "Stair preparation must have zero updates; execution needs positive limits"
        )
    if job.assets.keys() == {"preparation_only"}:
        return
    missing = set(BINDINGS) - job.assets.keys()
    if missing:
        raise ValueError("Stair missing frozen V4 bindings: " + ", ".join(sorted(missing)))
    if any(
        name in job.assets
        for name in (
            "terrain_scene",
            "branch_course",
            "source_policy_retention",
            "wheel_contact_dr",
        )
    ):
        raise ValueError("Stair uses single-step terrain and its own reward and course")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", job.assets["physical_gpu_uuid"]):
        raise ValueError("Stair must bind the intended physical GPU UUID")
    optimization = job.assets.get("motion_execution_optimization")
    if optimization is not None:
        from .response_acceleration import VERSION

        if (
            set(optimization) != {"version", "compile_tensor_tick"}
            or optimization["version"] != VERSION
            or type(optimization["compile_tensor_tick"]) is not bool
        ):
            raise ValueError("Stair V4 execution acceleration contract differs")
    motor_limits(job.assets["motor_limits"])
    validate_configuration(job.assets["delayed_execution"])
    from native_stand.simulation.stair_scene import load_scene

    load_scene(job.assets["stair_scene"])


def _inputs(job):
    assets = job.assets
    paths = RuntimePaths.from_assets(assets)
    if file_sha256(assets["runtime_template"]["path"]) != assets["runtime_template"]["sha256"]:
        raise ValueError("Stair frozen V4 template differs")
    template = paths.read(assets["runtime_template"]["path"])
    response = template["motion_identified_response"]
    references = {
        **{
            key: assets[key]
            for key in (
                "motion_controller",
                "motion_controller_run",
                "runtime_template",
                "legacy_manifest",
                "pose_library",
            )
        },
        **{f"stair_{key}": assets["stair_scene"][key] for key in ("usd", "mjcf", "metadata")},
        "framework_manifest": assets["framework_dependency"]["manifest"],
        **{
            key: {"path": template[key + "_path"], "sha256": template[key + "_sha256"]}
            for key in ("asset", "colleague_config", "asset_module")
        },
        "V4": {"path": response["contract"], "sha256": response["contract_sha256"]},
    }
    for key, ref in references.items():
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Stair frozen dependency differs: " + key)
    if (
        Path(references["pose_library"]["path"]).resolve()
        != Path(template["recovery"]["pose_library"]).resolve()
    ):
        raise ValueError("Stair plant does not consume the bound pose library")
    manifest = paths.read(assets["legacy_manifest"]["path"])
    roots = tuple(Path(assets[key]).resolve() for key in ("frozen_source_root", "frozen_bundle"))
    if not manifest or not all(
        any(Path(paths.resolve(path)).resolve().is_relative_to(root) for root in roots)
        and file_sha256(paths.resolve(path)) == digest
        for path, digest in manifest.items()
    ):
        raise ValueError("Stair V4 frozen environment manifest differs")
    return template, references


def preflight(job):
    validate_job(job)
    if job.assets.get("preparation_only"):
        raise ValueError("Stair preparation has no execution allocation")
    _inputs(job)
    from .motion_backend import v4_resource_preflight

    card = job.runtime.device.rsplit(":", 1)[1]
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (
        None,
        card,
        job.assets["physical_gpu_uuid"] if card == "0" else card,
    ):
        raise ValueError("Stair CUDA mapping differs from the declared physical device")
    return v4_resource_preflight(job)


def plant_spec(template, job, motion_source):
    """Only the plant survives; no Motion optimizer, counters, course or rewards are installed."""
    from native_stand.tasks.motion.legacy_spec_adapter import physical_environment_spec
    from native_stand.tasks.motion.progressive_course import stage_from_rows
    from native_stand.tasks.stair.course import LEVELS
    from native_stand.tasks.stair.spec import (
        APPROACH_SECONDS,
        APPROACH_SPEED,
        COURSE,
        STAIR_SECONDS,
    )

    spec = physical_environment_spec(template, job)
    stage = stage_from_rows(
        0,
        job.runtime.envs,
        [
            dict(
                target=[APPROACH_SPEED, 0.0],
                count=job.runtime.envs,
                profile=0,
                amplitude=0.0,
                purpose="motion",  # V4 disables standing push injection on these rows.
                dq_amplitude=0.0,
                mode=-1,
                sign=0,
                axis="stair020",
                endpoint=0,
            )
        ],
        COURSE,
    )
    stage.update(
        terrain_families=["stair020"],
        stair_rise_m=0.20,
        stair_support_phase={
            "name": "contact_handoff_stand",
            "spawn_edge_distance_m": list(LEVELS[0][1]),
        },
    )
    state = {"DR_episode_counters": [0] * job.runtime.envs}
    spec["student_training"]["height_dr_state"] = state
    spec["motion_height_dr"]["state"] = state
    spec["curriculum"].update(episode_length_s=APPROACH_SECONDS + STAIR_SECONDS + 2, stages=[stage])
    spec["curriculum"].pop("episode_curriculum", None)
    spec["action_output"] = motion_source["output_contract"]
    spec.update(
        experiment=job.name,
        seed=job.runtime.seed,
        ppo={"envs": job.runtime.envs, "steps_per_env": job.runtime.steps_per_env},
    )
    return spec


def make_env(job, *, resume_from=None):
    if resume_from is not None:
        raise ValueError("Stair full learner state must enter through the stage adapter")
    return make_measured_env(job, None)


def make_measured_env(job, measurement):
    import signal

    from native_stand.artifacts.checkpoint import load_actor_source

    from .legacy_support import activate_view

    validate_job(job)
    if job.assets.get("preparation_only"):
        raise ValueError("Prepared Stair config cannot open PhysX")
    template, references = _inputs(job)
    motion = references["motion_controller"]
    loaded = load_actor_source(motion["path"])
    if loaded.sha256 != motion["sha256"]:
        raise ValueError("Stair Motion controller SHA differs")
    from native_stand.artifacts.io import read_json

    motion_run = read_json(references["motion_controller_run"]["path"])
    actor, decoder = load_motion_controller(loaded.payload, motion_run, template, job)
    spec = plant_spec(template, job, loaded.payload)
    activate_view(job.assets["frozen_source_root"], job.assets["frozen_bundle"])
    import sys

    sys.path.insert(0, template["asset_module_root"])
    from isaaclab.app import AppLauncher

    from .motion_backend import framework_binding

    framework = framework_binding(job, AppLauncher)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        app = AppLauncher(
            dict(headless=True, device=job.runtime.device, multi_gpu=False, fast_shutdown=False)
        ).app
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    core = None
    try:
        from .environment import environment
        from .stair_skill import StairSkill
        from .stair_training import TrainingEnvironment

        # Independent action version; the same physical center table is
        # intentionally reused for initial balance, and only Stair blends.
        skill = StairSkill(actor, decoder, decoder)
        core = environment(
            spec,
            "MotionZeroStudent",
            envs=job.runtime.envs,
            job=job,
            source=None,
            prefix=None,
            corrections=None,
            measurement=measurement,
            skill=skill,
        )
        from native_stand.command_v6.runtime.configure import verify_asset_import

        verify_asset_import(spec)
        return TrainingEnvironment(core, app, skill, framework, references, loaded.payload)
    except BaseException as primary:
        for resource in (core, app):
            if resource is not None:
                try:
                    resource.close()
                except BaseException as close_error:
                    primary.add_note("Stair resource close failed: " + repr(close_error))
        raise


def load_motion_controller(source, source_run, template, job):
    from native_stand.learning.ppo.networks import StudentNetwork, initial_std
    from native_stand.tasks.motion.action_contract import ActionDecoder
    from native_stand.tasks.motion.encoding import GEOMETRIC_CHANNELS, INPUT_VERSION
    from native_stand.tasks.motion.spec import WIDE_OUTPUT_VERSION

    contract = source["output_contract"]
    layout = source["network_architecture"]
    if (
        source["interface_version"] != INPUT_VERSION
        or source["action_version"] != WIDE_OUTPUT_VERSION
        or contract["action_version"] != WIDE_OUTPUT_VERSION
        or contract["input_version"] != INPUT_VERSION
        or layout["actor_input"] != 31
        or layout["hidden_activation"] != "ELU(alpha=1)"
        or layout["mean_output"] != "Tanh"
        or list(contract["output_order_geometric"]) != list(GEOMETRIC_CHANNELS)
        or contract["input_leg_q_and_previous_scale_rad"] != 1.5
        or contract["input_wheel_previous_scale_rad_s"] != 100.0
        or source_run["config"]["task"] != "motion"
        or not source.get("logical_run_id")
        or source["logical_run_id"] != source_run.get("logical_run_id")
        # Older Motion saves carry asset_sha256=None. The source run still
        # identifies the same exact SHA-bound V4 plant template.
        or source_run["config"]["assets"]["runtime_template_sha256"]
        != job.assets["runtime_template"]["sha256"]
        or source.get("asset_sha256") not in (None, template["asset_sha256"])
        or source["execution_timing"] != job.assets["delayed_execution"]
        or template["interface_version"] != INPUT_VERSION
    ):
        raise ValueError(
            "Stair needs a V4 31D/050/80 Motion controller with the same plant identity"
        )
    decoder = ActionDecoder.from_contract(contract)
    actor = StudentNetwork(
        actor=True,
        input_dim=31,
        hidden_dims=layout["actor_hidden_dims"],
        output_dim=6,
        init_std=initial_std(job),
    )
    actor.load_state_dict(source["actor"], strict=True)
    return actor.eval().requires_grad_(False), decoder


def make_stage_adapter(backend):
    from .stair_training import StairAdapter

    return StairAdapter(backend)
