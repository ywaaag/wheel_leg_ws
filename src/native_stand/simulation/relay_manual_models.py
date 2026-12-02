"""Bind extra Actors to the existing RM Jump relay plant and nominal execution."""

from dataclasses import replace
from pathlib import Path

import torch

from native_stand.artifacts.checkpoint import load_actor_source
from native_stand.artifacts.io import file_sha256, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths, execution_job
from native_stand.experiments.config import job_from_record
from native_stand.learning.inference import InferenceSpec, from_source, spec_for_job
from native_stand.tasks.jump.relay import HEIGHT
from native_stand.tasks.motion.encoding import CHANNELS, FRAME_DIM, encode_task
from native_stand.tasks.recovery.height_context import VERSION as RECOVERY_CRITIC
from native_stand.tasks.stair import atomic
from native_stand.tasks.stair.manual_playback import BASE_HEIGHT

from .recovery_isaac.execution import nominal_timing
from .stair_manual_playback import load_stair_actor, pinned_inputs

STATIONARY_HEIGHT_M = {"stair": BASE_HEIGHT, "recovery": HEIGHT}
_TIMING_FIELDS = (
    "actor_packet_nominal_ms",
    "actor_leg_packet_nominal_ms",
    "target_nominal_ms",
    "wheel_transport_nominal_ms",
    "wheel_tau_ms",
    "input_scales",
)


def _read_ref(ref):
    if file_sha256(ref["path"]) != ref["sha256"]:
        raise ValueError("RM model dependency SHA differs: " + ref["path"])
    return read_json(ref["path"])


def _check_shared(prepared, role, control, timing, asset_sha, v4_sha):
    base = prepared.job.as_run_record()["control"]
    nominal = nominal_timing()
    if (
        control != {**base, "height_command_m": STATIONARY_HEIGHT_M[role]}
        or any(timing.get(k) != nominal[k] for k in _TIMING_FIELDS)
        or asset_sha
        != prepared.assets["relay_packet"]["execution"]["mechanical_stops"]["original_asset_sha256"]
        or v4_sha != prepared.assets["bindings"]["V4"]["sha256"]
    ):
        raise ValueError(f"{role} is not compatible with the RM relay control/asset/V4 contract")


def bind(prepared, *, stair_pin=None, recovery_checkpoint=None, recovery_sha256=None):
    if prepared.assets["engine"] != "mujoco" or not prepared.assets.get("arena_scene"):
        raise ValueError("多模型手动切换需要 MuJoCo RMUC 2027 场景与 Jump/Motion 配对清单")
    refs = {}
    if stair_pin is not None:
        rows, records = pinned_inputs(stair_pin)
        motion_export = _read_ref(prepared.assets["relay_packet"]["motion"]["manifest"])
        if motion_export.get("source", {}).get("sha256") != rows["motion"]["sha256"]:
            raise ValueError("Jump 配对的 Motion Actor 与 Stair pin 的 Motion 来源不同")
        stair = records["stair"]["config"]
        assets = stair["assets"]
        template = _read_ref(RuntimePaths.from_assets(assets).view(assets["runtime_template"]))
        _check_shared(
            prepared,
            "stair",
            stair["control"],
            assets["delayed_execution"],
            template["asset_sha256"],
            template["motion_identified_response"]["contract_sha256"],
        )
        spec = InferenceSpec.from_record(assets["stair_atomic_policy"])
        if spec.kind != atomic.KIND or spec.hidden_dims != tuple(
            stair["model"]["actor_hidden_dims"]
        ):
            raise ValueError("RM Stair requires the explicit atomic 0.25 m Actor contract")
        refs["stair"] = dict(
            checkpoint=rows["stair"]["checkpoint"],
            sha256=rows["stair"]["sha256"],
            update=rows["stair"]["update"],
            logical_run_id=records["stair"]["logical_run_id"],
            inference_spec=spec.record(),
            pinned=rows["stair"],
        )
    if recovery_checkpoint is not None:
        from .playback import resolve_model_run

        run, checkpoint, deployment = resolve_model_run(recovery_checkpoint)
        if deployment is not None:
            raise ValueError("RM Recovery needs a full 1 ms source checkpoint")
        sha = file_sha256(checkpoint)
        if recovery_sha256 is not None and recovery_sha256 != sha:
            raise ValueError("RM Recovery checkpoint SHA differs")
        source = read_json(run / "run.json")
        job = execution_job(job_from_record(source["config"]))
        if (
            job.task != "recovery"
            or job.model.interface != "recovery_cubic_physical_v2"
            or job.model.critic_privileged_version != RECOVERY_CRITIC
            or job.action.version != "recovery_cubic_physical_Gaussian_v2"
            or job.action.order != CHANNELS
            or job.action.wheel_scale_rad_s != 100
            or (job.observation.actor_dim, job.observation.frame_dim) != (31, 22)
            or (job.observation.leg_input_scale_rad, job.observation.wheel_input_scale_rad_s)
            != (1.5, 100.0)
        ):
            raise ValueError("RM Recovery requires the explicit 31D physical Recovery contract")
        runtime = _read_ref(job.assets["recovery_isaac_runtime"])
        output_ref = job.assets["recovery_training_contract"]
        output = _read_ref(output_ref)
        if (
            runtime["version"] != "recovery_preentry48_runtime_v4"
            or runtime["physical_Gaussian_contract_sha256"] != output_ref["sha256"]
            or runtime["action_version"] != output["action_version"]
            or job.action.version != output["action_version"]
        ):
            raise ValueError("RM Recovery source runtime/output contract differs")
        _check_shared(
            prepared,
            "recovery",
            job.as_run_record()["control"],
            nominal_timing(),
            runtime["bindings"]["USD_asset"]["sha256"],
            runtime["bindings"]["V4_contract"]["sha256"],
        )
        refs["recovery"] = dict(
            checkpoint=str(checkpoint),
            sha256=sha,
            logical_run_id=source["logical_run_id"],
            inference_spec=spec_for_job(job, output).record(),
        )
    return replace(prepared, assets={**prepared.assets, "relay_manual_models": refs})


def load_actors(refs):
    actors = {}
    for role, row in refs.items():
        if role == "stair":
            model = load_stair_actor(row["pinned"], row["logical_run_id"], row["inference_spec"])
        else:
            source = load_actor_source(Path(row["checkpoint"]))
            spec = InferenceSpec.from_record(row["inference_spec"])
            output = source.payload.get("output_contract", source.payload.get("contract"))
            if (
                source.sha256 != row["sha256"]
                or source.payload.get("logical_run_id") != row["logical_run_id"]
                or source.payload.get("interface_version") != spec.input_contract["version"]
                or source.payload.get("action_version") != spec.output_contract["action_version"]
                or output != spec.output_contract
            ):
                raise ValueError("Actual RM Recovery checkpoint identity/semantics differ")
            model = from_source(source, spec)
        actors[role] = model.actor
    return actors


def actor_input(role, observation, command):
    if role == "stair":
        return atomic.actor_input(observation, atomic.task_vector(observation))
    return torch.cat((observation[:, :FRAME_DIM], encode_task(command, skill="Recovery")), -1)
