"""唯一MuJoCo播放生命周期；GUI只提供输入/显示，dry-run只做计划。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from native_stand.artifacts.io import file_sha256, read_json
from native_stand.experiments.config import job_from_record

ASSET_BINDINGS = Path(__file__).with_name("playback_assets.json")


@dataclass(frozen=True)
class PlaybackPlan:
    run: Path
    checkpoint: Path
    job: object
    assets: dict
    output_contract: dict
    timing: dict

    def record(self):
        result = dict(
            run=str(self.run),
            checkpoint=str(self.checkpoint),
            task=self.job.task,
            action_version=self.job.action.version,
            control=self.job.as_run_record()["control"],
            timing=self.timing,
            asset_sha256=self.assets["asset_sha256"],
            C_core="relay_C_V4"
            if self.assets.get("relay_inputs")
            else ("jump_ABI4" if self.job.task == "jump" else "rl_policy_core_v1"),
            engine=self.assets.get("engine", "mujoco"),
            driver_caps_nm=list(self.job.control.effort_limits_nm),
            intermediate_wheel_PD_cap_nm=max(
                self.job.control.effort_limits_nm[2], self.job.control.effort_limits_nm[5]
            ),
            physics_steps=0,
            DR="nominal anchor",
            execution="one shared GUI/headless loop",
            terrain_map=bool(self.assets.get("terrain_map")),
            solver_profile=self.assets.get("solver_profile", "legacy_xml_v1"),
            scene=self.assets.get("arena_scene", {}).get(
                "version", "H1" if self.assets.get("terrain_map") else "source"
            ),
            backend_differences=self.assets.get("backend_differences", []),
            capability_accepted=False,
        )
        if scene := self.assets.get("arena_scene"):
            spawn = scene["default_spawn"]
            result["spawn"] = dict(name=spawn, xy_m=scene["spawns"][spawn])
            result["rm_collision"] = scene["collision"]
            if scene.get("border"):
                result["rm_border"] = scene["border"]
            if scene["collision"] == "static-cache":
                from .rmuc_scene import STATIC_CACHE_RUNTIMES

                result["mujoco_runtime_required"] = " 或 ".join(STATIC_CACHE_RUNTIMES)
        if manual := self.assets.get("stair_manual"):
            result.update(task="stair_manual", scene=manual["scene"])
            result["stair_manual"] = {
                k: v for k, v in manual.items() if k not in ("stair_spec", "logical_runs")
            }
        if downhill := self.assets.get("downhill_scene"):
            result.update(
                scene=downhill["scene"],
                spawn=downhill["spawn"],
                downhill=downhill,
                checkpoint_sha256=self.assets["checkpoint_sha256"],
                motion_vm1_contract=self.assets["motion_vm1_contract"],
            )
        if relay_inputs := self.assets.get("relay_inputs"):
            packet = self.assets["relay_packet"]
            result["relay_inputs"] = relay_inputs
            result["relay_pair"] = {
                role: dict(
                    path=packet[role]["path"],
                    sha256=packet[role]["sha256"],
                    input_dim=packet[role]["inference_spec"]["input_dim"],
                    output_dim=packet[role]["inference_spec"]["output_dim"],
                )
                for role in ("jump", "motion")
            }
        if models := self.assets.get("relay_manual_models"):
            result["relay_manual_models"] = {
                role: dict(checkpoint=row["checkpoint"], sha256=row["sha256"])
                for role, row in models.items()
            }
        if models := self.assets.get("relay_models"):
            live = self.assets["relay_live_motion"]
            result["relay_pair"]["motion_frozen_for_jump"] = result["relay_pair"]["motion"]
            result["relay_pair"]["motion"] = dict(
                path=live["checkpoint"], sha256=live["sha256"], input_dim=31, output_dim=6
            )
            result["relay_models"] = models
            if self.assets.get("relay_stair_c"):
                result["panel_default_model_selection"] = "Auto"
        if self.job.task == "jump":
            from native_stand.tasks.jump.outcome import controller_record, enabled

            if enabled(self.job):
                result["jump_controller"] = controller_record(self.job)
        return result


def resolve_model_run(checkpoint):
    """Resolve a real ancestor run or SHA-bound deployment provenance, never guess by width."""
    path = Path(checkpoint).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = read_json(path.parent / "manifest.json")
    provenance = path
    if manifest is not None and manifest.get("version") == "wheel_leg_deployment_v1":
        expected = manifest.get("files", {}).get(path.name)
        if not isinstance(expected, str) or file_sha256(path) != expected:
            raise ValueError("部署Actor SHA与manifest不一致")
        source = manifest["source"]
        provenance = Path(source["path"]).resolve()
        if not provenance.is_file() or file_sha256(provenance) != source["sha256"]:
            raise ValueError("部署来源缺失或SHA不一致；请显式指定--run")
    for parent in provenance.parents:
        if (parent / "run.json").is_file():
            return parent, path, manifest
    raise ValueError("模型没有可验证的run来源；请提供--run、完整部署manifest或Jump的--relay-inputs")


def plan(
    run,
    checkpoint,
    *,
    path_mapping=None,
    checkpoint_sha256=None,
    terrain_map=False,
    relay_inputs=None,
    relay_models=None,
    stair_pin=None,
    recovery_checkpoint=None,
    recovery_sha256=None,
    downhill=False,
    robot_visuals="collision",
    engine=None,
    arena_directory=None,
    arena=False,
    rm_collision="original",
    solver_profile=None,
):
    from .rmuc_scene import COLLISION_MODES

    if relay_models is not None and (relay_inputs is None or stair_pin is not None):
        raise ValueError("--relay-models 需要 --relay-inputs，且不与旧 --stair-pin 混用")
    manual_relay = relay_inputs is not None and (
        stair_pin is not None or recovery_checkpoint or relay_models is not None
    )
    if recovery_sha256 is not None and recovery_checkpoint is None:
        raise ValueError("--recovery-sha256 需要 --recovery-checkpoint")
    if recovery_checkpoint is not None and relay_inputs is None:
        raise ValueError("--recovery-checkpoint 用于带 --relay-inputs 的 RM 手动选模")
    if downhill and (
        stair_pin is not None
        or relay_inputs is not None
        or terrain_map
        or arena
        or arena_directory is not None
        or engine not in (None, "mujoco")
    ):
        raise ValueError("十级下阶仅支持独立的 MuJoCo Motion 播放场景")
    if stair_pin is not None and relay_inputs is None:
        if (
            run is not None
            or checkpoint is not None
            or checkpoint_sha256 is not None
            or relay_inputs is not None
            or terrain_map
            or arena
            or arena_directory is not None
            or engine not in (None, "mujoco")
            or rm_collision != "original"
            or robot_visuals != "collision"
        ):
            raise ValueError("Stair pin 使用固定模型、vM1 实体两级场景和 MuJoCo")
        from .stair_manual_playback import prepare

        return prepare(stair_pin, path_mapping=path_mapping, solver_profile=solver_profile)
    if rm_collision not in COLLISION_MODES:
        raise ValueError("未知RM碰撞模式")
    if rm_collision == "static-cache" and (not arena or terrain_map or engine == "isaac"):
        raise ValueError("RM static-cache仅可用于MuJoCo的--scene rmuc2027")
    if relay_inputs is not None:
        from .relay_playback import prepare

        if checkpoint_sha256 is not None and file_sha256(checkpoint) != checkpoint_sha256:
            raise ValueError("播放checkpoint SHA不同")
        if terrain_map:
            raise ValueError("115D relay reference requires native Plane, not H1")
        prepared = prepare(
            checkpoint,
            relay_inputs,
            arena=arena,
            engine=engine,
            arena_directory=arena_directory,
            rm_collision=rm_collision,
            solver_profile=solver_profile,
            robot_visuals=robot_visuals,
        )
        if manual_relay:
            from .relay_manual_models import bind

            return bind(
                prepared,
                stair_pin=stair_pin,
                recovery_checkpoint=recovery_checkpoint,
                recovery_sha256=recovery_sha256,
                relay_models=relay_models,
            )
        return prepared
    if engine not in (None, "mujoco"):
        raise ValueError("Isaac play currently requires explicit --relay-inputs")
    if downhill:
        from .motion_vm1_plant import SOLVER_PROFILE

        if solver_profile not in (None, SOLVER_PROFILE):
            raise ValueError("十级下阶须沿用 vM1 的 closure_contact_tight_v1")
        solver_profile = SOLVER_PROFILE
    solver_profile = solver_profile or "legacy_xml_v1"
    deployment = None
    if run is None:
        run, checkpoint, deployment = resolve_model_run(checkpoint)
    run = Path(run).resolve()
    record = read_json(run / "run.json")
    if record is None:
        raise ValueError("run.json不存在")
    from native_stand.artifacts.runtime_paths import execution_job

    config = dict(record["config"])
    if path_mapping is not None:
        config["assets"] = dict(
            config["assets"],
            path_mapping={
                "path": str(Path(path_mapping).resolve()),
                "sha256": file_sha256(path_mapping),
            },
        )
    job = execution_job(job_from_record(config))
    if downhill and job.task != "motion":
        raise ValueError("十级下阶需要 Motion checkpoint")
    path = Path(checkpoint)
    if not path.is_absolute():
        path = run / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    model_sha256 = file_sha256(path)
    if checkpoint_sha256 is not None and model_sha256 != checkpoint_sha256:
        raise ValueError("播放checkpoint SHA不同")
    if deployment is None:
        candidate = read_json(path.parent / "manifest.json")
        if candidate is not None and candidate.get("version") == "wheel_leg_deployment_v1":
            deployment = candidate
    model_assets = {"checkpoint_sha256": model_sha256}
    if deployment is not None:
        if deployment.get("files", {}).get(path.name) != model_sha256:
            raise ValueError("部署Actor SHA与manifest不一致")
        model_assets["deployment_manifest"] = deployment
    if arena and terrain_map:
        raise ValueError("RM地图与H1地图不能同时选择")
    if arena:
        from .rmuc_scene import scene_config

        model_assets["arena_scene"] = scene_config(
            arena_directory, collision=rm_collision, playback_border=True
        )
    if terrain_map:
        if job.task != "motion":
            raise ValueError("H1交互地图只支持Motion")
        from .playback_terrain import load_atlas

        load_atlas(job.assets["terrain_scene"])
    if job.model.interface == "jump_motion22_history5_time115_v1":
        raise ValueError("115D Jump relay requires --relay-inputs; not ABI4 JumpPlayer")
    if job.task == "jump":
        from .jump_backend import validate_job

        if job.assets.get("jump_contact_feedback") is not None:
            raise ValueError("此Jump模型依赖Isaac轮接触反馈；MuJoCo播放器不支持该控制合同")
        validate_job(job)
        return PlaybackPlan(
            run,
            path,
            job,
            dict(
                **model_assets,
                bindings=job.assets["jump_bindings"],
                asset_sha256=job.assets["jump_bindings"]["asset"]["sha256"],
            ),
            job.assets["jump_contract_data"],
            dict(
                physics_ms=1,
                PD_ms=5,
                Actor_ms=10,
                target_ms=5,
                wheel_ms=[7, 11],
                wheel_tau_ms=[0, 0],
            ),
        )
    if any(job.control.effort_limits_nm[i] != 4.8 for i in (2, 5)):
        raise ValueError("播放器只接受轮限矩4.8 N·m合同；旧限矩用法已退役")
    if job.task == "motion":
        from native_stand.artifacts.runtime_paths import execution_json

        template = execution_json(job.assets["runtime_template"], job.assets)
        if file_sha256(job.assets["runtime_template"]) != job.assets["runtime_template_sha256"]:
            raise ValueError("播放器环境模板SHA不同")
        contract_ref = {
            "path": job.assets["output_contract"],
            "sha256": job.assets["output_contract_sha256"],
        }
        runtime = None
    elif job.task == "recovery":
        ref = job.assets["recovery_isaac_runtime"]
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Recovery执行来源SHA不同")
        runtime = read_json(ref["path"])
        if runtime["version"] != "recovery_standalone_Isaac_runtime_v1":
            raise ValueError("只接入Recovery全程控制的高度版本")
        ref = runtime["bindings"]["scene_spec"]
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Recovery场景来源SHA不同")
        template = read_json(ref["path"])
        contract_ref = job.assets["recovery_training_contract"]
    else:
        raise ValueError("该任务需要显式播放执行适配")
    from native_stand.artifacts.runtime_paths import RuntimePaths

    assets = RuntimePaths.from_assets(job.assets).view(read_json(ASSET_BINDINGS))
    if assets["asset_sha256"] != template["asset_sha256"]:
        raise ValueError("该USD尚无绑定的MuJoCo机械描述")
    for name, item in assets["bindings"].items():
        if file_sha256(item["path"]) != item["sha256"]:
            raise ValueError("播放器资产身份不同: " + name)
    if file_sha256(template["asset_path"]) != assets["asset_sha256"]:
        raise ValueError("原始USD身份不同")
    output = read_json(contract_ref["path"])
    if file_sha256(contract_ref["path"]) != contract_ref["sha256"]:
        raise ValueError("播放器输出合同SHA不同")
    if output["action_version"] != job.action.version:
        raise ValueError("模型与动作版本不同")
    if job.task == "motion":
        from native_stand.tasks.motion.action_contract import ActionDecoder
        from native_stand.tasks.motion.spec import build_task

        decoder = ActionDecoder.from_contract(output)
        if decoder.center != build_task(job).center:
            raise ValueError("播放器冻结中心不同")
        from native_stand.tasks.motion.delayed_execution import validate_configuration

        timing = dict(validate_configuration(job.assets["delayed_execution"]))
    else:
        from native_stand.tasks.recovery.height_context import VERSION

        if job.model.critic_privileged_version != VERSION:
            raise ValueError("独立Recovery高度版本必须绑定909D因果合同")
        if runtime["bindings"]["V4_contract"]["sha256"] != assets["bindings"]["V4"]["sha256"]:
            raise ValueError("Recovery V4与绑定机械模型不同")
        assets["bindings"]["initial_states"] = runtime["bindings"]["initial_states"]
        from native_stand.simulation.recovery_isaac.execution import nominal_timing

        timing = nominal_timing()
    if (job.control.physics_dt_s, job.control.pd_dt_s, job.control.policy_dt_s) != (
        0.001,
        0.005,
        0.01,
    ):
        raise ValueError("该执行版本要求显式1/5/10ms时钟")
    from native_stand.students.mujoco_solver import PROFILES

    if solver_profile not in PROFILES:
        raise ValueError("未知MuJoCo求解器profile")
    assets["solver_profile"] = solver_profile
    assets["terrain_map"] = terrain_map
    if arena:
        assets.pop("stair_scene", None)
    assets.update(model_assets)
    reference = job.assets.get("motion_vm1_contract")
    if downhill:
        import os

        from native_stand.tasks.motion.downhill import SCENE_KEY

        from .motion_downhill_playback import scene_binding
        from .motion_vm1_plant import data_reference

        source_v4 = template.get("motion_identified_response", {}).get("contract_sha256")
        if source_v4 != assets["bindings"]["V4"]["sha256"]:
            raise ValueError("十级下阶的执行 V4 与来源 Motion 合同不一致")
        assets["downhill_scene"] = scene_binding(job.assets.get(SCENE_KEY))
        assets["backend_differences"] = [
            "使用冻结下阶几何，MuJoCo vM1 接触求解与原 Isaac PhysX 不等价"
        ]
        if reference is None:
            root = os.environ.get(
                "WHEEL_LEG_DATA_ROOT", str(Path.home() / "wheel_leg_training_data")
            )
            reference = RuntimePaths.from_assets(job.assets).view(data_reference(root))
    if reference:
        from .motion_vm1_plant import load_contract

        contract = load_contract(reference)
        if solver_profile != contract["solver_profile"]:
            raise ValueError("vM1 playback solver must match frozen contract")
        if downhill and contract["V4_sha256"] != assets["bindings"]["V4"]["sha256"]:
            raise ValueError("十级下阶的 vM1 与模型的冻结 V4 不一致")
        assets["motion_vm1_contract"] = reference
    return PlaybackPlan(run, path, job, assets, output, timing)


@dataclass
class Controls:
    paused: bool = False
    reset_requested: bool = False
    teacher: bool = False
    jump_requested: bool = False
    raise_requested: bool = False
    vx: float = 0.0
    yaw: float = 0.0
    height: float | None = None
    quit_requested: bool = False
    model_selection: str | None = None
    teacher_supported: bool = True

    def clear_motion(self, *, height=None, selected_model=None):
        self.vx = self.yaw = 0.0
        if height is not None:
            self.height = height
        if selected_model is not None:
            self.model_selection = None

    def key(self, keycode):
        if keycode == 32:
            self.paused = not self.paused
        elif keycode in (ord("R"), ord("r")):
            self.reset_requested = True
        elif keycode in (ord("J"), ord("j")):
            self.jump_requested = True
        elif self.teacher_supported and keycode in (ord("T"), ord("t")):
            self.teacher = not self.teacher
        elif keycode == 265:
            self.vx += 0.25
        elif keycode == 264:
            self.vx -= 0.25
        elif keycode == 263:
            self.yaw += 0.25
        elif keycode == 262:
            self.yaw -= 0.25


def run_loop(plant, controls, *, steps, viewer=None, viewer_state_only=False, viewer_fps=None):
    """暂停不推进任何时钟；切模保持现场；只有显式reset重建物理初态。"""
    import time

    completed = 0
    model_overlay = None
    controller = getattr(plant, "playback_controller", None)
    discard_jump_input = getattr(plant, "discard_jump_input", None)
    started_at = next_tick_at = render_at = time.monotonic()
    frame_interval = 1 / (viewer_fps or (30 if viewer_state_only else 60))
    max_lag_s = 0.030
    was_paused = controls.paused
    while steps is None or completed < steps:
        if viewer is not None and not viewer.is_running():
            break
        if hasattr(controls, "sync"):
            controls.sync(plant)
        if controls.quit_requested:
            break
        reset = controls.reset_requested
        if reset:
            plant.reset()
            controls.reset_requested = False
        if viewer is not None and (reset or (was_paused and not controls.paused)):
            next_tick_at = render_at = time.monotonic()
        if controls.paused:
            if discard_jump_input is not None:
                discard_jump_input(controls)
        else:
            try:
                plant.step(controls)
                completed += 1
            except (ValueError, FloatingPointError) as error:
                if not hasattr(controls, "fault"):
                    raise
                controls.fault(str(error))
        if viewer is not None:
            now = time.monotonic()
            if now >= render_at:
                if (
                    getattr(plant, "web_owner", False) or getattr(plant, "follow_camera", False)
                ) and hasattr(plant, "data"):
                    viewer.cam.lookat[:] = plant.data.qpos[:3]
                if controller is not None and hasattr(viewer, "set_texts"):
                    label = controller.active_model or "Waiting for first policy packet"
                    if label != model_overlay:
                        viewer.set_texts((None, None, "Active model", label))
                        model_overlay = label
                if viewer_state_only:
                    viewer.sync(state_only=True)
                else:
                    viewer.sync()
                render_at = now + frame_interval
            if controls.paused:
                time.sleep(1 / 60)  # Input poll cadence is independent of rendering.
            else:
                # Recover short render stalls without replaying an unbounded wall-time backlog.
                now = time.monotonic()
                next_tick_at = max(next_tick_at + plant.physics_dt, now - max_lag_s)
                remaining = next_tick_at - now
                if remaining > 0:
                    time.sleep(remaining)
        elif controls.paused:
            if getattr(controls, "external_input", False):
                time.sleep(0.02)
            else:
                raise ValueError("headless暂停需要外部输入源，拒绝无界空转")
        was_paused = controls.paused
    return dict(
        physics_steps=completed,
        control_tick=plant.execution.tick,
        loop_wall_s=time.monotonic() - started_at,
        capability_accepted=False,
    )


def create_player(prepared, *, directory=None, diagnostic_target_transform=None):
    import tempfile

    from native_stand.artifacts.checkpoint import load_actor_source

    from .control_core import ControlCore, build
    from .mujoco_playback import MotionPlayer

    source = load_actor_source(prepared.checkpoint)
    expected_sha = prepared.assets.get("checkpoint_sha256")
    if expected_sha is not None and source.sha256 != expected_sha:
        raise ValueError("打开的实际模型SHA不同")
    if prepared.assets.get("relay_inputs"):
        from .relay_playback import create

        return create(prepared, source, directory=directory)
    output = source.payload.get("output_contract", source.payload.get("contract"))
    deployment = prepared.assets.get("deployment_manifest")
    if deployment is not None:
        from native_stand.artifacts.io import json_digest
        from native_stand.learning.inference import spec_for_job

        expected_spec = spec_for_job(prepared.job, prepared.output_contract).record()
        if json_digest(deployment["inference_spec"]) != json_digest(expected_spec):
            raise ValueError("部署推理合同与来源run不同")
        execution = deployment["execution"]
        if (
            execution["control"] != prepared.job.as_run_record()["control"]
            or execution["timing"] != prepared.timing
        ):
            raise ValueError("部署执行合同与来源run不同")
        # A read-only inference view, never rewrite/crop the original checkpoint.
        source.payload.setdefault(
            "interface_version", deployment["inference_spec"]["input_contract"]["version"]
        )
        source.payload.setdefault("execution_timing", execution["timing"])
    if (
        source.payload.get(
            "action_version", (output or {}).get("action_version", (output or {}).get("version"))
        )
        != prepared.job.action.version
    ):
        raise ValueError("实际模型缺少匹配的明确动作版本")
    if output is None:
        raise ValueError("实际模型缺少输出合同")
    if prepared.job.task == "jump":
        from .jump_player import JumpPlayer

        folder = Path(directory or tempfile.mkdtemp(prefix="wheel-leg-play-"))
        plant = JumpPlayer(prepared, source.payload, folder)
        binding = dict(ABI=4, path=plant.execution.c.library, sha256=plant.execution.c.library_sha)
        return source, plant, binding, folder
    if prepared.job.task == "motion":
        from native_stand.tasks.motion.encoding import INPUT_VERSION

        if source.payload.get("interface_version") != INPUT_VERSION:
            raise ValueError("Motion checkpoint缺少明确的31D语义版本")
        if source.payload.get("execution_timing") != prepared.timing:
            raise ValueError("Motion checkpoint时序与执行合同不同")
        for field, value in (
            ("input_leg_q_and_previous_scale_rad", 1.5),
            ("input_wheel_previous_scale_rad_s", 100.0),
        ):
            if output.get(field) != value:
                raise ValueError("Motion checkpoint输入尺度不同")
    from .control_core import decoder_configuration

    if bytes(decoder_configuration(output)) != bytes(
        decoder_configuration(prepared.output_contract)
    ):
        raise ValueError("实际模型与播放执行合同不同")
    folder = Path(directory or tempfile.mkdtemp(prefix="wheel-leg-play-"))
    binding = build(folder / "control.so")
    core = ControlCore(binding, output)
    from native_stand.learning.inference import from_source, spec_for_job

    inference = from_source(source, spec_for_job(prepared.job, prepared.output_contract))
    controller = None
    if prepared.assets.get("stair_manual"):
        from .stair_manual_playback import build_controller

        controller = build_controller(prepared, source)
    plant = MotionPlayer(
        prepared,
        source.payload,
        core,
        actor=inference.actor,
        diagnostic_target_transform=diagnostic_target_transform,
        playback_controller=controller,
    )
    return source, plant, binding, folder


def run(
    prepared,
    *,
    headless=False,
    steps=None,
    panel_port=None,
    panel_host="127.0.0.1",
    no_save=False,
    vx=0.0,
    yaw=0.0,
    jump_at_ms=None,
    capture_dir=None,
    telemetry_dir=None,
    viewer_fps=None,
):
    import shutil
    import tempfile

    manual = prepared.assets.get("stair_manual")
    if manual and (panel_port is None or vx or yaw or jump_at_ms is not None):
        raise ValueError("Stair 手动播放须用网页控杆且从零杆暂停启动")
    fixed_rm_run = (
        prepared.assets.get("relay_models")
        and headless
        and panel_port is None
        and steps is not None
        and steps > 0
    )
    if (
        prepared.assets.get("relay_manual_models")
        and not fixed_rm_run
        and (panel_port is None or vx or yaw or jump_at_ms is not None or capture_dir is not None)
    ):
        raise ValueError("RM 手动选模须用网页并从零杆暂停启动")
    if telemetry_dir is not None:
        if not manual or no_save:
            raise ValueError("操控遥测只为显式保存的 Stair 会话启用")
        telemetry_dir = Path(telemetry_dir).resolve()
        inputs = (
            Path(manual["pin"]).parent.parent,
            prepared.run,
            Path(manual["models"]["stair"]["run_spec"]).resolve().parent,
        )
        if telemetry_dir.exists() or any(telemetry_dir.is_relative_to(p) for p in inputs):
            raise ValueError("操控遥测需要在冻结输入之外的新目录")
    if capture_dir is not None:
        if not prepared.assets.get("relay_inputs"):
            raise ValueError("Live pose capture currently requires the explicit relay adapter")
        capture_dir = Path(capture_dir).resolve()
        if capture_dir.exists() or capture_dir.is_relative_to(prepared.run):
            raise ValueError("Capture must be a new path outside the source handoff/run")
    if capture_dir is not None and panel_port is not None:
        raise ValueError("Interactive web sessions do not save captures")
    if prepared.assets.get("relay_inputs"):
        prepared.assets.update(
            gui=not headless, capture_dir=str(capture_dir) if capture_dir else None
        )
    # Web sessions do not save play traces; explicit Stair telemetry has its own output.
    no_save = no_save or panel_port is not None
    # Build products are ephemeral; no-save never writes trajectory/result/log files.
    folder = Path(tempfile.mkdtemp(prefix="wheel-leg-play-", dir="/dev/shm" if no_save else None))
    try:
        source, plant, binding, _ = create_player(prepared, directory=folder)
        plant.recording = not no_save
        if telemetry_dir is not None:
            from native_stand.artifacts.playback_telemetry import PlaybackJournal

            try:
                plant.playback_controller.attach_journal(
                    plant, PlaybackJournal(telemetry_dir, prepared.record())
                )
            except Exception:
                plant.close()
                raise
        return _run_player(
            prepared,
            source,
            plant,
            binding,
            folder,
            headless=headless,
            steps=steps,
            panel_port=panel_port,
            panel_host=panel_host,
            no_save=no_save,
            vx=vx,
            yaw=yaw,
            jump_at_ms=jump_at_ms,
            capture_dir=capture_dir,
            viewer_fps=viewer_fps,
        )
    finally:
        if no_save:
            shutil.rmtree(folder)


def _run_player(
    prepared,
    source,
    plant,
    binding,
    folder,
    *,
    headless,
    steps,
    panel_port=None,
    panel_host="127.0.0.1",
    no_save=False,
    vx=0.0,
    yaw=0.0,
    jump_at_ms=None,
    capture_dir=None,
    viewer_fps=None,
):
    server = None
    try:
        arena = prepared.assets.get("arena_scene")
        downhill = prepared.assets.get("downhill_scene")
        controls = Controls(vx=vx, yaw=yaw, teacher_supported=not downhill)
        if (
            not headless
            and prepared.assets.get("relay_inputs")
            and prepared.assets.get("engine") == "mujoco"
            and panel_port is None
        ):
            from .mujoco_relay import NativeControls

            controls = NativeControls(vx=vx, yaw=yaw)
        if jump_at_ms is not None:
            from .relay_playback import ScheduledControls

            controls = ScheduledControls(vx=vx, yaw=yaw, jump_at_ms=jump_at_ms)
        flat = prepared.assets.get("flat_relay_capture")
        if flat is not None:
            from time import monotonic

            from .jump_relay_sim2sim import FlatControls

            controls = FlatControls(
                flat["speed"],
                plant.execution.tick,
                plant.env.scene,
                trigger_ms=flat["trigger_ms"],
                ramp_ms=flat["ramp_ms"],
                deadline=monotonic() + flat["wall_s"],
            )
        if panel_port is not None:
            if prepared.job.task != "motion" and not prepared.assets.get("relay_inputs"):
                raise ValueError("网页交互目前只支持Motion")
            from .playback_panel import WebControls, start

            controls = WebControls(plant)
            controls.plan.apply(dict(vx=vx, yaw=yaw))
            server, _ = start(controls.plan, panel_port, host=panel_host)
            label = (
                "Jump relay"
                if prepared.assets.get("relay_inputs")
                else ("Stair" if prepared.assets.get("stair_manual") else "Motion")
            )
            print(f"{label} panel http://{panel_host}:{server.server_port}", flush=True)
        if hasattr(plant, "bind_controls"):
            plant.bind_controls(controls)
        if not headless and prepared.assets.get("engine") == "isaac":
            from .relay_playback import IsaacViewer

            result = run_loop(plant, controls, steps=steps, viewer=IsaacViewer(plant))
        elif headless:
            if steps is None or steps < 1:
                raise ValueError("headless必须给出正整数--steps")
            result = run_loop(plant, controls, steps=steps)
        else:
            import mujoco.viewer

            viewer = mujoco.viewer.launch_passive(
                plant.model, plant.data, key_callback=controls.key
            )
            try:
                with viewer.lock():
                    if prepared.assets.get("relay_inputs"):
                        cad = prepared.assets.get("robot_visuals") == "cad"
                        viewer.opt.geomgroup[3] = not cad
                        viewer.opt.geomgroup[2] = cad
                        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
                    if downhill or (arena and plant.model.nflex == 1):
                        # The static display mesh already renders the collision surface.
                        for flag in (
                            mujoco.mjtVisFlag.mjVIS_FLEXVERT,
                            mujoco.mjtVisFlag.mjVIS_FLEXEDGE,
                            mujoco.mjtVisFlag.mjVIS_FLEXFACE,
                            mujoco.mjtVisFlag.mjVIS_FLEXSKIN,
                        ):
                            viewer.opt.flags[flag] = False
                    if downhill:
                        viewer.cam.distance = 4.7
                        viewer.cam.azimuth = 140
                    else:
                        viewer.cam.distance = 4.7 if prepared.assets.get("stair_manual") else 2.5
                    viewer.cam.elevation = -20
                    viewer.cam.lookat[:] = plant.data.qpos[:3]
                result = run_loop(
                    plant,
                    controls,
                    steps=steps,
                    viewer=viewer,
                    viewer_state_only=bool(arena and arena["collision"] == "static-cache"),
                    viewer_fps=viewer_fps,
                )
            finally:
                # Ctrl+C must take the same render teardown path as normal exit.
                viewer.close()
                import time

                deadline = time.monotonic() + 5.0
                while viewer.m is not None and time.monotonic() < deadline:
                    time.sleep(0.01)
        result.update(
            checkpoint=str(source.path), sha256=source.sha256, C_core=binding, saved=not no_save
        )
        elapsed = result["loop_wall_s"]
        simulated = result["physics_steps"] * plant.physics_dt
        result.update(
            simulated_s=simulated,
            real_time_factor=simulated / elapsed if elapsed > 0 else None,
        )
        if arena:
            result["rm_collision"] = plant.terrain.collision_record
        if capture_dir is not None:
            result["capture"] = plant.save_capture(capture_dir)
            result["saved"] = True
        if prepared.assets.get("stair_manual"):
            journal = plant.playback_controller.journal
            if journal is not None:
                result.update(saved=True, telemetry_dir=str(journal.path))
        if hasattr(plant, "summary"):
            result["relay"] = plant.summary()
        if not no_save:
            from native_stand.artifacts.io import write_json, write_npz

            write_npz(folder / "trace.npz", plant.trace())
            result["trace_output"] = str(folder / "trace.npz")
            write_json(folder / "result.json", result)
        return result
    except Exception as error:
        if capture_dir is not None and (
            getattr(plant, "rows", None) or getattr(plant, "diagnostic", None) is not None
        ):
            from native_stand.artifacts.io import write_json

            plant.save_capture(capture_dir)
            write_json(
                Path(capture_dir) / "failure.json",
                dict(
                    error=type(error).__name__, message=str(error), actual_tick=plant.execution.tick
                ),
            )
        raise
    finally:
        if server is not None:
            from native_stand.students.motion_panel import stop

            stop(server)
        if hasattr(controls, "close"):
            controls.close()
        plant.close()
