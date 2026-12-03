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
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import CHANNELS, FRAME_DIM, encode_task
from native_stand.tasks.recovery.height_context import VERSION as RECOVERY_CRITIC
from native_stand.tasks.stair import atomic
from native_stand.tasks.stair.manual_playback import BASE_HEIGHT

from .recovery_isaac.execution import nominal_timing
from .stair_manual_playback import load_stair_actor, pinned_inputs

STATIONARY_HEIGHT_M = {"stair": BASE_HEIGHT, "recovery": HEIGHT}
MODEL_SET = "rm_mujoco_relay_models_v1"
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
        control != {**base, "height_command_m": STATIONARY_HEIGHT_M.get(role, HEIGHT)}
        or any(timing.get(k) != nominal[k] for k in _TIMING_FIELDS)
        or asset_sha
        != prepared.assets["relay_packet"]["execution"]["mechanical_stops"]["original_asset_sha256"]
        or v4_sha != prepared.assets["bindings"]["V4"]["sha256"]
    ):
        raise ValueError(f"{role} is not compatible with the RM relay control/asset/V4 contract")


def _explicit_models(prepared, path):
    path = Path(path).resolve()
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("version") != MODEL_SET:
        raise ValueError("RM --relay-models 需要版本化的本机 SHA 清单")
    if set(manifest) - {"version", "motion", "stair", "stair_c"} or not {
        "motion",
        "stair",
    } <= set(manifest):
        raise ValueError("RM 模型清单需要 Motion 和 Stair，可选 Stair C")
    rows = {}
    for role in ("motion", "stair"):
        ref = manifest[role]
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError(f"RM {role} 的 Actor SHA 不同")
        source = load_actor_source(ref["path"])
        record = _read_ref(ref["run"])
        config = record["config"]
        model = config["model"]
        if (
            source.sha256 != ref["sha256"]
            or config["task"] != role
            or not source.path.is_relative_to(Path(ref["run"]["path"]).resolve().parent)
            or source.payload.get("action_version") != config["action"]["version"]
            or source.payload.get("interface_version") != model["interface"]
        ):
            raise ValueError(f"RM {role} 的 checkpoint、来源或模型接口不同")
        assets = config["assets"]
        paths = RuntimePaths.from_assets(assets)
        template = _read_ref(
            paths.view(
                assets["runtime_template"]
                if role == "stair"
                else {
                    "path": assets["runtime_template"],
                    "sha256": assets["runtime_template_sha256"],
                }
            )
        )
        _check_shared(
            prepared,
            role,
            config["control"],
            assets["delayed_execution"],
            template["asset_sha256"],
            template["motion_identified_response"]["contract_sha256"],
        )
        spec = InferenceSpec.from_record(source.payload["inference_spec"])
        if spec.hidden_dims != tuple(
            model["actor_hidden_dims"]
        ) or spec.output_contract != source.payload.get("output_contract"):
            raise ValueError(f"RM {role} 的 Actor 权重合同与来源不同")
        if role == "motion":
            # Only inference is consumed: historical training router/Teacher setup is irrelevant.
            original = InferenceSpec.from_record(
                prepared.assets["relay_packet"]["motion"]["inference_spec"]
            )
            if (
                config["algorithm"] != "distillation"
                or InferenceSpec.from_record(config["supervision"]["student"]) != spec
                or (spec.kind, spec.input_dim, spec.output_dim, spec.input_contract)
                != (original.kind, original.input_dim, original.output_dim, original.input_contract)
                or ActionDecoder.from_contract(spec.output_contract)
                != ActionDecoder.from_contract(original.output_contract)
                or any(
                    spec.output_contract[k] != original.output_contract[k]
                    for k in (
                        "input_version",
                        "output_order_geometric",
                        "previous_source",
                        "input_leg_q_and_previous_scale_rad",
                        "input_wheel_previous_scale_rad_s",
                    )
                )
                or source.payload.get("execution_timing") != assets["delayed_execution"]
            ):
                raise ValueError("在线 Motion 必须保留来源配对的 31D、050 中心和 V4")
        elif (
            spec.kind != atomic.KIND
            or spec != InferenceSpec.from_record(assets["stair_atomic_policy"])
            or source.payload.get("logical_run_id") != record["logical_run_id"]
            or type(ref.get("update")) is not int
            or source.payload.get("update") != ref["update"]
        ):
            raise ValueError("RM Stair 需要绑定来源及 update 的 0.25 m 物理 Actor")
        rows[role] = dict(
            checkpoint=str(source.path), sha256=source.sha256, inference_spec=spec.record()
        )
        if role == "stair":
            rows[role]["update"] = ref["update"]
    if "stair_c" in manifest:
        from .stair_live_firmware import bind_host

        rows["stair_c"] = bind_host(manifest["stair_c"])
    return dict(manifest=str(path), **rows)


def bind(
    prepared, *, stair_pin=None, recovery_checkpoint=None, recovery_sha256=None, relay_models=None
):
    if prepared.assets["engine"] != "mujoco" or not prepared.assets.get("arena_scene"):
        raise ValueError("多模型手动切换需要 MuJoCo RMUC 2027 场景与 Jump/Motion 配对清单")
    refs = {}
    override = {}
    if relay_models is not None:
        try:
            selected = _explicit_models(prepared, relay_models)
        except (KeyError, TypeError) as error:
            raise ValueError("RM 模型清单或来源合同字段缺失") from error
        refs["stair"] = selected["stair"]
        override = dict(
            relay_live_motion=selected["motion"],
            relay_stair_c=selected.get("stair_c"),
            relay_models={
                "manifest": selected["manifest"],
                "stair_c": selected.get("stair_c"),
                "scope": "RM manual test with explicit inference-only Actor replacement",
            },
        )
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
    return replace(prepared, assets={**prepared.assets, "relay_manual_models": refs, **override})


def load_actors(refs):
    actors = {}
    for role, row in refs.items():
        if role == "stair" and "pinned" in row:
            model = load_stair_actor(row["pinned"], row["logical_run_id"], row["inference_spec"])
        elif role == "stair":
            from native_stand.learning.inference import load_model

            model = load_model(
                row["checkpoint"],
                InferenceSpec.from_record(row["inference_spec"]),
                sha256=row["sha256"],
            )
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
