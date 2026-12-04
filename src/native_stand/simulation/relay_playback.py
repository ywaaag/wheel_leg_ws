"""Shared live relay policy, input and capture for Isaac and MuJoCo physical I/O."""

from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from native_stand.artifacts.io import file_sha256, read_json, write_json, write_npz
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.experiments.config import job_from_record
from native_stand.learning.inference import InferenceSpec, from_source, load_model, spec_for_job
from native_stand.tasks.jump import relay, relay_history
from native_stand.tasks.jump.relay_playback import Handover
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import ACTOR_DIM as MOTION_ACTOR_DIM
from native_stand.tasks.motion.encoding import INPUT_VERSION as MOTION_INPUT

from .playback import Controls, PlaybackPlan
from .relay_diagnostic import FLAT_RELAY_SOLVERS, READBACK, RelayTrace, check_wheel_clearance


def _verified(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
        raise ValueError("Relay handoff requires an explicit local file path")
    if not isinstance(ref.get("sha256"), str):
        raise ValueError("Relay handoff lacks a SHA256 for " + ref["path"])
    if file_sha256(ref["path"]) != ref["sha256"]:
        raise ValueError("Relay input SHA differs: " + ref["path"])
    return Path(ref["path"])


def _jump_inference_job(job, packet, spec):
    if (spec.kind, spec.input_dim, spec.output_dim) != ("tanh", 115, 6):
        raise ValueError("Unsupported declared relay network")
    teacher_spec = spec_for_job(job, relay.contract(job))
    if "student_run" not in packet:
        if spec != teacher_spec:
            raise ValueError("Jump inference contract differs from the frozen run")
        return job

    from native_stand.artifacts.io import identified_digest
    from native_stand.tasks.jump.relay_supervision import HISTORY_LABELS

    record = read_json(_verified(packet["student_run"]))
    student_job = job_from_record(record["config"])
    recipe = student_job.supervision
    if (
        (student_job.task, student_job.algorithm, student_job.backend)
        != ("jump", "distillation", "cpu")
        or recipe is None
        or recipe.dataset.get("kind") != HISTORY_LABELS
        or spec.hidden_dims not in relay_history.MCU_HIDDEN_DIMS
        or spec != InferenceSpec.from_record(recipe.student)
        or spec != replace(teacher_spec, hidden_dims=spec.hidden_dims)
        or identified_digest(relay.contract(student_job))
        != identified_digest(teacher_spec.output_contract)
    ):
        raise ValueError("Relay student may change only the declared MCU Actor widths")
    return replace(job, model=replace(job.model, actor_hidden_dims=spec.hidden_dims))


def prepare(
    checkpoint,
    inputs,
    *,
    arena=False,
    engine=None,
    arena_directory=None,
    rm_collision="original",
    solver_profile=None,
    robot_visuals="collision",
):
    if robot_visuals not in ("collision", "cad"):
        raise ValueError("Unknown robot visual mode")
    engine = engine or "mujoco"
    if engine not in ("isaac", "mujoco") or (engine == "isaac" and arena):
        raise ValueError(
            "Isaac relay reference needs --scene source; MuJoCo supports source or RM arena"
        )
    if solver_profile in FLAT_RELAY_SOLVERS and (engine != "mujoco" or arena):
        raise ValueError("The relay flat contact profile requires --engine mujoco --scene source")
    inputs = Path(inputs).resolve()
    packet = read_json(inputs)
    if packet is None:
        raise FileNotFoundError(f"Relay handoff missing: {inputs}")
    for name in ("run_record", "source_release", "runtime_paths", "jump", "motion"):
        if not isinstance(packet, dict) or name not in packet:
            raise ValueError(f"Relay handoff lacks {name}: {inputs}")
        _verified(packet[name])
    for name in ("jump", "motion"):
        if "inference_spec" not in packet[name]:
            raise ValueError(f"Relay handoff lacks the {name} inference contract: {inputs}")
    if Path(checkpoint).resolve() != Path(packet["jump"]["path"]).resolve():
        raise ValueError("Relay checkpoint differs from explicit handoff")
    from native_stand.artifacts.source_release import verify

    release = packet["source_release"]
    verify(Path(release["path"]).parent, expected=release["content_sha256"])
    mapping = RuntimePaths.from_assets({"path_mapping": packet["runtime_paths"]})
    original = read_json(packet["run_record"]["path"])["config"]
    mapped = mapping.view(original)

    # References and source_root are derived read-only; original remote run stays untouched.
    def refs(value):
        if isinstance(value, dict):
            return {
                k: mapping.resolve(v) if k == "path" and isinstance(v, str) else refs(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [refs(v) for v in value]
        return value

    mapped = refs(mapped)
    mapped["source_root"] = str(Path(release["path"]).parent / "src")
    mapped["assets"]["source_release"] = release
    job = job_from_record(mapped)
    spec = InferenceSpec.from_record(packet["jump"]["inference_spec"])
    motion = InferenceSpec.from_record(packet["motion"]["inference_spec"])
    output = spec.output_contract
    if (
        job.model.interface,
        job.action.version,
        spec.input_contract["version"],
        output["action_version"],
    ) != (
        relay_history.INTERFACE,
        relay_history.ACTION,
        relay_history.INTERFACE,
        relay_history.ACTION,
    ):
        raise ValueError("Relay explicit input/action contract differs")
    job = _jump_inference_job(job, packet, spec)
    if (motion.kind, motion.input_dim, motion.output_dim) != ("tanh", MOTION_ACTOR_DIM, 6) or (
        motion.input_contract.get("version"),
        motion.output_contract.get("input_version"),
        motion.output_contract.get("input_leg_q_and_previous_scale_rad"),
        motion.output_contract.get("input_wheel_previous_scale_rad_s"),
    ) != (MOTION_INPUT, MOTION_INPUT, 1.5, 100.0):
        raise ValueError("Relay Motion requires the explicit 31D observation and mean contract")
    ActionDecoder.from_contract(motion.output_contract)
    if (job.control.physics_dt_s, job.control.pd_dt_s, job.control.policy_dt_s) != (
        0.001,
        0.005,
        0.01,
    ) or tuple(job.control.effort_limits_nm) != (40.0, 40.0, 4.8, 40.0, 40.0, 4.8):
        raise ValueError("Relay control timing/effort differs")
    if (
        packet["execution"]["ground"] != "native_plane_v1"
        or packet["execution"]["solver"] != "native_plane_tgs128_v2"
    ):
        raise ValueError("Relay requires the native Plane TGS128/8 reference")
    rule = job.assets["jump_relay"]
    jump_ms = output["schedule"]["jump_ms"]
    if (
        type(jump_ms) is not int
        or jump_ms not in (700, 800, 850)
        or rule["version"] != relay.EXECUTION
        or packet["execution"].get("relay") != rule
        or packet["execution"].get("control") != job.as_run_record()["control"]
    ):
        raise ValueError("Relay timed handoff differs")
    if output["motion_actor_sha256"] != packet["motion"]["sha256"] or output[
        "motion_export_sha256"
    ] != packet["motion"].get("manifest", {}).get("sha256"):
        raise ValueError("Relay frozen Motion identity differs")
    _verified(packet["motion"]["manifest"])
    export = read_json(packet["motion"]["manifest"]["path"])
    if (
        InferenceSpec.from_record(export["inference_spec"]) != motion
        or export["files"]["actor.pt"] != packet["motion"]["sha256"]
    ):
        raise ValueError("Motion manifest semantics differ")
    for key, ref in packet["playback_dependencies"].items():
        _verified(ref)
        if (
            job.assets["jump_bindings"][key]["sha256"] != ref["sha256"]
            or Path(job.assets["jump_bindings"][key]["path"]).resolve()
            != Path(ref["path"]).resolve()
        ):
            raise ValueError("RuntimePaths dependency differs: " + key)
    # Check current execution consumers against frozen bytes, not merely tensor width.
    source = Path(__file__).parent
    frozen = Path(release["path"]).parent / "src/native_stand/simulation"
    for name in ("jump_response.py", "recovery_isaac/execution.py"):
        if file_sha256(source / name) != file_sha256(frozen / name):
            raise ValueError("Unverified relay execution implementation: " + name)
    if (
        file_sha256(source / "jump_control_source/manifest.json")
        != packet["playback_dependencies"]["execution_manifest"]["sha256"]
    ):
        raise ValueError("Local relay firmware source manifest differs from frozen execution")
    assets = dict(
        engine=engine,
        robot_visuals=robot_visuals,
        execution_adapter=dict(
            version="relay_host_or_cuda_v1", sha256=file_sha256(source / "jump_relay_execution.py")
        ),
        relay_inputs=str(inputs),
        relay_packet=packet,
        checkpoint_sha256=packet["jump"]["sha256"],
        bindings=packet["playback_dependencies"],
        asset_sha256=packet["playback_dependencies"]["asset"]["sha256"],
        solver_profile="native_plane_tgs128_v2"
        if engine == "isaac"
        else (solver_profile or "closure_contact_tight_v1"),
    )
    if engine == "mujoco":
        from native_stand.students.mujoco_solver import PROFILES

        if assets["solver_profile"] not in (
            *PROFILES,
            "relay_contact_stop_guard_v1",
            *FLAT_RELAY_SOLVERS,
        ):
            raise ValueError("Unknown MuJoCo relay solver profile")
        assets["backend_differences"] = [
            "MuJoCo Newton closure/contact constraints are not PhysX TGS128/8",
            "USD primitives, limits, inertia and nominal V4 retained; collision solver differs",
            "Generalized NET/equivalent joint torques replace equal-and-opposite body wrenches",
            "Source reference uses plane; RM arena is a separate explicit collision scene",
        ]
        if arena:
            from .rmuc_scene import scene_config

            assets["arena_scene"] = scene_config(
                arena_directory, collision=rm_collision, relay=True, playback_border=True
            )
    if not arena:
        assets["relay_diagnostic_readback"] = READBACK
    return PlaybackPlan(
        inputs.parent,
        Path(checkpoint).resolve(),
        job,
        assets,
        output,
        dict(
            physics_ms=1,
            PD_ms=5,
            Actor_ms=10,
            jump_ms=jump_ms,
            blend_ms=relay.BLEND_MS,
            previous="actual adopted target",
            observation_history="five real 10ms frames, oldest first",
        ),
    )


class ScheduledControls(Controls):
    def __init__(self, *, vx, yaw, jump_at_ms):
        super().__init__(vx=vx, yaw=yaw)
        if type(jump_at_ms) is not int or jump_at_ms < 40 or jump_at_ms % 10:
            raise ValueError("Jump time must be >=40ms on a 10ms boundary")
        self.at = jump_at_ms

    def sync(self, plant):
        self.jump_key = plant.execution.tick == self.at


def create(prepared, source, *, directory=None):
    import tempfile

    packet = prepared.assets["relay_packet"]
    jump = from_source(source, InferenceSpec.from_record(packet["jump"]["inference_spec"]))
    live = prepared.assets.get("relay_live_motion")
    motion_ref = packet["motion"] if live is None else live
    motion = load_model(
        motion_ref["path"] if live is None else live["checkpoint"],
        InferenceSpec.from_record(motion_ref["inference_spec"]),
        sha256=motion_ref["sha256"],
    )
    # No Critic, optimizer, curriculum restore, resource allocation, owner or training worker.
    folder = Path(directory or tempfile.mkdtemp(prefix="relay-player-"))
    if prepared.assets["engine"] == "mujoco":
        from .mujoco_relay import MujocoPlayer

        if refs := prepared.assets.get("relay_manual_models"):
            from .relay_manual_models import load_actors

            plant = MujocoPlayer(prepared, jump, motion, folder, manual_models=load_actors(refs))
        else:
            plant = MujocoPlayer(prepared, jump, motion, folder)
    else:
        plant = IsaacPlayer(prepared, jump, motion, folder)
    plant.motion_source_sha256 = motion.source.sha256
    return source, plant, plant.env.board, folder


class RelayPlayer:
    physics_dt = 0.001

    def __init__(self, prepared, jump, motion, folder):
        from native_stand.learning.ppo.performance import Measurement

        from .jump_isaac import open_process_app
        from .jump_relay_isaac import IsaacRelay

        packet = prepared.assets["relay_packet"]
        job = prepared.job
        job = replace(
            job,
            runtime=replace(
                job.runtime, envs=1, headless=not prepared.assets.get("gui", False), device="cuda:0"
            ),
        )
        decoder = ActionDecoder.from_contract(packet["motion"]["inference_spec"]["output_contract"])
        gui = prepared.assets.get("gui", False)

        class ReferenceWorld(IsaacRelay):
            def _build(self, resources):
                self.tuck_enabled = True
                self.app = open_process_app(self.device, self._exit_kit, headless=not gui)
                import warp as wp

                wp.init()
                self._torch_stream = torch.cuda.current_stream(self.device)
                self._tensor_stream = wp.stream_from_torch(self._torch_stream)
                self._build_scene(resources)

        self.plan = prepared
        self.env = ReferenceWorld(
            job,
            {"purpose": "bounded inference playback, no PPO"},
            motion.actor,
            decoder,
            folder,
            Measurement(False, "cuda:0"),
        )
        self._initialize(prepared, jump, self.env)
        self.env.scene.sim.set_camera_view(eye=(2.0, -2.0, 1.2), target=(0.0, 0.5, 0.3))

    def _initialize(self, prepared, jump, world, *, manual_models=None, stair_c=None):
        self.plan = prepared
        self.env = world
        self.execution = world.drive
        self.jump = jump
        self.manual_models = manual_models or {}
        self.stair_c = stair_c
        self.normal_target_delay = self.execution.target_delay.clone() if stair_c else None
        jump.actor.to(world.device)
        self.recording = False
        self.terrain = getattr(world, "terrain", None)
        self.motion_height_bounds = getattr(world, "motion_height_bounds", None)
        self.spawn = self.terrain.default_spawn if self.terrain is not None else "flat"
        self.resets = 0
        self.pose_rows = []
        self.capture_enabled = bool(prepared.assets.get("capture_dir"))
        self.diagnostic_enabled = bool(prepared.assets.get("relay_diagnostic"))
        self.rows = deque(maxlen=None if self.capture_enabled else 10000)
        self.reset()

    def bind_controls(self, controls):
        if not self.plan.assets.get("gui") or getattr(self, "web_owner", False):
            return
        import carb.input
        import omni.appwindow

        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self.input_interface = carb.input.acquire_input_interface()

        def event(row, *_):
            pressed = row.type == carb.input.KeyboardEventType.KEY_PRESS
            released = row.type == carb.input.KeyboardEventType.KEY_RELEASE
            if row.input == carb.input.KeyboardInput.J and (pressed or released):
                controls.jump_key = pressed
            if pressed:
                codes = {
                    carb.input.KeyboardInput.SPACE: 32,
                    carb.input.KeyboardInput.R: ord("r"),
                    carb.input.KeyboardInput.UP: 265,
                    carb.input.KeyboardInput.DOWN: 264,
                    carb.input.KeyboardInput.LEFT: 263,
                    carb.input.KeyboardInput.RIGHT: 262,
                }
                if row.input in codes:
                    controls.key(codes[row.input])
            return True

        self.keyboard_subscription = self.input_interface.subscribe_to_keyboard_events(
            keyboard, event
        )

    def reset(self):
        e = self.env
        diagnostic = getattr(self, "diagnostic_enabled", False)
        if diagnostic:
            e.drive.tick = e.drive.leg.tick = 0
        if self.terrain is None:
            e._begin(nominal=True)
        else:
            e._begin(nominal=True, spawn=self.spawn)
        e.drive.command = e.command
        if self.motion_height_bounds is not None:
            # op5 validates a legacy 0.30–0.40 m command snapshot. Its PD and
            # spring math use measured state and physical targets, not height.
            # Keep nominal metadata there; the 050 Actor and decoder use its
            # own height (including 0.20–0.29 m) and the same V4 execution.
            e.command[:] = e.command.new_tensor((0.0, 0.0, relay.HEIGHT))
            e.drive.command = e.command.clone()
            self._submitted_commands = deque()
            self._adopted_command = None
        e.drive.jump_owned = False
        self.stair_auto = False
        self.stair_exit = self.motion_handoff = None
        if self.stair_c is not None:
            e.drive.target_delay.copy_(self.normal_target_delay)
        self.handover = Handover(e.drive.adopted, e.jump_ms)
        self.pending_jump = False
        self.submitted_owner = self.active_owner = self.model_submission_tick = None
        self.model_events = deque(maxlen=12)
        self.rows.clear()
        self.pose_rows.clear()
        if diagnostic:
            e.command[:, :2].zero_()
            self.diagnostic = RelayTrace(self)
        self.resets += 1

    def jump_block(self):
        if self.stair_auto:
            return "stair_auto"
        return self.handover.trigger_block(self.execution.tick) or (
            "pending" if self.pending_jump else None
        )

    def model_switch_block(self, selection=None):
        if self.stair_auto and selection != "Motion":
            a = self.stair_c.frame
            if a is not None:
                if self.stair_c.faulted:
                    return "stair_c_fault"
                if self.stair_c.engaged or a.blend_remaining:
                    return "stair_c_busy"
        return self.handover.switch_block(self.execution.tick)

    def selectable_models(self):
        if self.stair_c is None:
            return None
        if block := self.model_switch_block():
            return ("Motion",) if block in ("stair_c_busy", "stair_c_fault") else ()
        roles = ["Motion", *(role.capitalize() for role in self.manual_models)]
        if self.stair_auto or (
            self.handover.owner == "motion" and self.active_owner in (None, "motion")
        ):
            roles.append("Auto")
        return tuple(roles)

    def discard_jump_input(self, controls):
        """While paused, consume input state without advancing history or clocks."""
        self.pending_jump = controls.jump_requested = False
        self.handover.key_edge(bool(getattr(controls, "jump_key", False)))

    def _select_model(self, controls, t, selection, *, protected_exit=False):
        role = selection.lower()
        height = None
        if role == "auto":
            if "Auto" not in (self.selectable_models() or ()):
                return
            if not self.stair_auto:
                v = self.execution
                seed_height = (
                    self._adopted_command[2]
                    if self.motion_height_bounds is not None and self._adopted_command is not None
                    else float(self.env.command[0, 2])
                )
                self.stair_c.reset(t, v.adopted[0].numpy(), seed_height)
                if self.motion_height_bounds is not None:
                    self._submitted_commands.clear()
                # The host publishes t+5 itself; the separate V4 motor/sensor queues stay live.
                v.target_delay.zero_()
                self.stair_auto = True
                self.stair_exit = None
        else:
            if role != "motion" and role not in self.manual_models:
                raise ValueError("RM 播放没有绑定该模型")
            if self.stair_auto:
                self.stair_auto = False
                v = self.execution
                v.target_delay.copy_(self.normal_target_delay)
                # At this policy boundary, the preceding PD slot already holds
                # the last adopted C target. Keep that slot and all V4 history.
                self.submitted_owner = self.model_submission_tick = None
                self.handover.history.clear()
                self.handover.count = 0
            self.handover.select_manual(role, t)
            if role == "motion" and self.motion_height_bounds is not None:
                measured = self._measured_height()
                if not np.isfinite(measured):
                    raise ValueError("无法读取切回 Motion 时的机体离地高度")
                low, high = self.motion_height_bounds
                height = min(high, max(low, measured))
                self.motion_handoff = dict(
                    tick=t, measured_height_m=measured, commanded_height_m=height
                )
            elif self.motion_height_bounds is not None or self.stair_c is not None:
                height = relay.HEIGHT
        controls.clear_motion(height=height, selected_model=selection if protected_exit else None)

    def _measured_height(self):
        sample = self.env.sample
        root = sample["root"][0, 2]
        return float(root - sample["ground_z"][0]) if "ground_z" in sample else float(root)

    def _set_command(self, command):
        e = self.env
        e.command[:] = e.command.new_tensor(command)
        if self.motion_height_bounds is not None:
            self.execution.command[:, :2].copy_(e.command[:, :2])

    def _step_stair_c(self, t, controls):
        from .stair_live_firmware import HOLD_COMMAND, StairProtectionExit

        if t % 5:
            return None
        firmware, v, e = self.stair_c, self.execution, self.env
        hold = firmware.engaged or (firmware.frame is not None and firmware.frame.blend_remaining)
        height = relay.HEIGHT if controls.height is None else controls.height
        command = HOLD_COMMAND if hold else (controls.vx, controls.yaw, height)
        if not np.isfinite(command).all() or not 0.20 <= height <= 0.40:
            raise ValueError("Stair C 命令必须有限，高度范围为 0.20–0.40 m")
        try:
            frame, target = firmware.pd(e, command)
        except StairProtectionExit as protection:
            # The firmware's LQR/stop output is not a simulation Actor. Keep
            # the last adopted physical target until Motion's next V4 packet.
            self.stair_exit = dict(protection.readback, tick=t)
            self._select_model(controls, t, "Motion", protected_exit=True)
            return None
        if not hold and firmware.engaged:
            controls.clear_motion(height=HOLD_COMMAND[2])
        # This PD helper consumes physical targets; its .34 m metadata is kept.
        # Live commands and input height for the Actor come from the Stair C host.
        self._set_command((0.0, 0.0, relay.HEIGHT))
        e.sensor = None
        v.submit(target, fault_mask=e.control_fault)
        if bool(e.control_fault.any()) or not torch.equal(v.requested, target):
            raise ValueError("Stair C 采用目标超出共用执行包络")
        if t % relay.POLICY_MS == 0:
            observation, _ = e._motion_obs()
            firmware.publish(observation, e.motion, self.manual_models["stair"])
        if frame.adopted_now:
            _, owner, _ = firmware.packet
            if self.motion_height_bounds is not None:
                self._adopted_command = firmware.packet[2]
            if owner != self.active_owner:
                self.active_owner = owner
                self.model_events.append(dict(tick=t, owner=owner))
                if owner == "motion" and frame.return_tick == t:
                    controls.clear_motion(height=HOLD_COMMAND[2])
        return target

    @torch.inference_mode()
    def step(self, controls):
        e, v = self.env, self.execution
        t = v.tick
        diagnostic = getattr(self, "diagnostic", None)
        key = bool(getattr(controls, "jump_key", False))
        requested = controls.jump_requested
        controls.jump_requested = False
        policy_tick = t % relay.POLICY_MS == 0
        if self.manual_models and (selection := controls.model_selection) is not None:
            if self.model_switch_block(selection) is not None:
                controls.model_selection = None
            elif policy_tick:
                controls.model_selection = None
                self._select_model(controls, t, selection)
                self.pending_jump = requested = False
        # Observe native key edges between policy ticks so a busy press cannot
        # survive until the next eligible policy tick. Scheduled edges on the
        # policy boundary can use the frame captured on that boundary.
        if not policy_tick and not self.stair_auto:
            requested |= self.handover.key_edge(key)
        if requested and not self.stair_auto and self.handover.trigger_block(t) is None:
            self.pending_jump = True
        c_target = None
        if self.stair_auto:
            self.handover.key_edge(key)
            c_target = self._step_stair_c(t, controls)
        if not self.stair_auto and policy_tick:
            if not np.isfinite([controls.vx, controls.yaw]).all():
                raise ValueError("Nonfinite relay command")
            height = relay.HEIGHT if controls.height is None else controls.height
            if self.motion_height_bounds is None:
                if height != relay.HEIGHT:
                    raise ValueError("Relay only supports the frozen .34m command")
            elif not self.motion_height_bounds[0] <= height <= self.motion_height_bounds[1]:
                raise ValueError("RM Motion 高度超出模型合同")
            command = (controls.vx, controls.yaw, height)
            if self.handover.owner in self.manual_models:
                # C op5 validates Motion command metadata. Its PD uses the
                # adopted physical target, not this height. Stair's own 0.25 m
                # command is encoded by its Actor adapter below.
                command = (0.0, 0.0, relay.HEIGHT)
            self._set_command(command)
            e.sensor = None
            observation, _ = e._motion_obs()
            switched = self.handover.observe(
                observation[:, :22], t, key, v.adopted, requested=self.pending_jump
            )
            self.pending_jump = False
            if switched:
                self.handover.events[-1]["actual_forward_m_s"] = float(e.sample["COMv"][0, 1])
            owner = self.handover.owner
            if owner == "jump":
                # The frozen Jump input/reference stays nominal. This does
                # not gate the trigger or change Motion's live height target.
                jump_command = e.command
                if height != relay.HEIGHT:
                    command = (controls.vx, controls.yaw, relay.HEIGHT)
                    jump_command = e.command.new_tensor([command])
                observation = self.handover.jump_observation(jump_command, t)
                raw = self.jump.mean(observation)
                reference = relay.jump_reference(e.leg_center, jump_command[:, 0])
                target = relay.jump_target(raw, reference, e.action_scale, e.action_cap)
            elif owner in self.manual_models:
                from .relay_manual_models import actor_input

                observation = actor_input(owner, observation, e.command)
                target = self.manual_models[owner]({"student_actor": observation})
            elif diagnostic is not None:
                target, raw = e._motion_target(return_mean=True)
            else:
                target = e._motion_target()
            v.jump_owned = owner == "jump"
            v.submit(self.handover.target(target, t), fault_mask=e.control_fault)
            if self.motion_height_bounds is not None:
                if owner in self.manual_models:
                    from .relay_manual_models import STATIONARY_HEIGHT_M

                    command = (0.0, 0.0, STATIONARY_HEIGHT_M[owner])
                self._submitted_commands.append((t, command))
            if self.manual_models:
                if bool(e.control_fault.any()):
                    raise FloatingPointError("RM model did not produce a finite physical target")
                if owner != self.submitted_owner:
                    self.submitted_owner, self.model_submission_tick = owner, t
            if diagnostic is not None:
                diagnostic.policy(observation, raw)
        q, dq = e._binding_packet()
        sample = e.sample
        if "gravity" not in sample:
            sample = {**sample, "gravity": e.scene.inverse(sample["root"][:, 3:7], e.gravity)}
        motor, net, extra = v.step_relay(q, dq, sample)
        if self.motion_height_bounds is not None and self._submitted_commands and t % 5 == 0:
            origin = int(v.adopted_origin[0])
            while self._submitted_commands and self._submitted_commands[0][0] <= origin:
                tick, command = self._submitted_commands.popleft()
                if tick == origin:
                    self._adopted_command = command
        if c_target is not None and not torch.equal(c_target, v.adopted):
            raise ValueError("Stair C 采用与 V4 实际目标不同")
        if not bool(torch.isfinite(motor).all()) or bool(v.fault.any()) or not bool(v.pd_ok.all()):
            raise FloatingPointError("Relay execution fault; refusing fabricated output")
        before = e.scene.actual_ticks if diagnostic is not None else None
        try:
            e.scene.apply_effort(motor, net + extra)
        except (ValueError, RuntimeError, FloatingPointError):
            if before is not None and e.scene.actual_ticks > before:
                e.sample = e.scene.measured()
                diagnostic.record()
            raise
        e.sample = e.scene.measured()
        if (
            self.manual_models
            and not self.stair_auto
            and self.submitted_owner is not None
            and self.active_owner != self.submitted_owner
            and t - self.model_submission_tick >= int(v.target_delay[0])
            and int(v.adopted_origin[0]) >= self.model_submission_tick
        ):
            self.active_owner = self.submitted_owner
            self.model_events.append(dict(tick=t, owner=self.active_owner))
        if diagnostic is None:
            self._record()
            if self.plan.assets["solver_profile"] in FLAT_RELAY_SOLVERS:
                check_wheel_clearance(self.rows[-1]["clearance"])
        else:
            diagnostic.check(diagnostic.record())

    def _record(self):
        e = self.env
        m = e.sample
        ground = m.get("ground_z")
        row = dict(
            tick=self.execution.tick,
            owner=self.active_owner if self.stair_auto else self.handover.owner,
            forward=float(m["COMv"][0, 1]),
            vertical=float(m["COMv"][0, 2]),
            normal=m["normal"][0].detach().cpu().numpy().copy(),
            clearance=m["clearance"][0].detach().cpu().numpy().copy(),
            root=m["root"][0].detach().cpu().numpy().copy(),
            height=float(m["root"][0, 2]) if ground is None else float(m["root"][0, 2] - ground[0]),
            adopted=self.execution.adopted[0].detach().cpu().numpy().copy(),
        )
        self.rows.append(row)
        if self.capture_enabled and self.execution.tick % 10 == 0:
            positions, quaternions = self.pose_sample()
            self.pose_rows.append((self.execution.tick, positions, quaternions))

    def pose_sample(self):
        return tuple(t.cpu().numpy().copy() for t in self.pose_packet())

    def pose_packet(self):
        from .jump_isaac_scene import tensor

        data = self.env.scene.robot.data
        return tensor(data.body_link_pos_w)[0], tensor(data.body_link_quat_w)[0]

    def model_identities(self):
        assets = self.plan.assets
        if not assets.get("relay_models"):
            return {}
        return {
            "motion": assets["relay_live_motion"]["sha256"],
            "jump": assets["checkpoint_sha256"],
            **{role: ref["sha256"] for role, ref in assets["relay_manual_models"].items()},
        }

    def telemetry(self):
        m = self.env.sample
        r = m["root"][0]
        v, handover = self.execution, self.handover
        block = self.jump_block()
        elapsed = v.tick - handover.phase_tick
        command = self.env.command[0].cpu().tolist()
        if handover.owner in self.manual_models:
            from .relay_manual_models import STATIONARY_HEIGHT_M

            command = [0.0, 0.0, STATIONARY_HEIGHT_M[handover.owner]]
        if self.motion_height_bounds is not None:
            command = list(self._adopted_command) if self._adopted_command is not None else None
        result = dict(
            simulation_time_s=self.execution.tick * 0.001,
            steps=self.execution.tick,
            resets=self.resets,
            adopted_command=command,
            vx_world=float(m["COMv"][0, 0]),
            vy_world=float(m["COMv"][0, 1]),
            vx=float(m["COMv"][0, 1]),
            yaw=float(r[12]),
            yaw_rate_world=float(r[12]),
            height=self._measured_height(),
            root_z=float(r[2]),
            ground_z=float(m.get("ground_z", torch.zeros(1))[0]),
            roll=float(m["tilt"][0, 0]),
            pitch=float(m["tilt"][0, 1]),
            contact_geometric_left=bool(m["normal"][0, 1] > 2),
            contact_geometric_right=bool(m["normal"][0, 0] > 2),
            terrain=self.terrain.region(r[:2].cpu().numpy())
            if self.terrain is not None
            else "flat",
            spawn=self.spawn,
            owner="jump" if v.jump_owned else "motion",
            jump_ready=block is None,
            jump_block=block,
            jump_history_frames=handover.count,
            jump_remaining_ms=max(0, handover.jump_ms - elapsed) if v.jump_owned else 0,
            return_blend_remaining_ms=max(0, relay.BLEND_MS - elapsed)
            if block == "return_blend"
            else 0,
            events=handover.events[-2:],
            actual_target=self.execution.adopted[0].cpu().tolist(),
            adopted=self.execution.adopted[0].cpu().tolist(),
            requested=self.execution.requested[0].cpu().tolist(),
            motor=self.execution.native[0].cpu().tolist(),
            NET=(self.execution.NET[0] + self.execution.extra[0]).cpu().tolist(),
            normal_force_geometric_left_N=float(m["normal"][0, 1]),
            normal_force_geometric_right_N=float(m["normal"][0, 0]),
            position_xy=r[:2].cpu().tolist(),
            solver_profile=self.plan.assets["solver_profile"],
            recording=self.recording,
        )
        if self.manual_models:
            result.update(
                owner=self.active_owner,
                policy_owner=handover.owner,
                model_events=list(self.model_events),
                model_switch_block=self.model_switch_block(),
            )
        if self.stair_c is not None:
            result.update(stair_c_auto=self.stair_auto, stair_c_exit=self.stair_exit)
        if self.motion_handoff is not None:
            result["motion_handoff"] = self.motion_handoff
        if self.stair_auto:
            fw = self.stair_c
            a = fw.frame
            if a is not None:
                result.update(
                    adopted_command=None if fw.packet is None else fw.packet[2],
                    stair_c=dict(
                        variant=fw.binding["variant"],
                        phase=int(a.phase),
                        fault=int(a.fault),
                        control_fault=int(a.control_fault),
                        can_enter=bool(a.can_enter),
                        loaded_ms=int(a.loaded_ms),
                        support_suspended=bool(a.support_suspended),
                        impact_ms=int(a.impact_tick) or None,
                        stair_adopted_ms=int(a.stair_tick) or None,
                        motion_adopted_ms=int(a.return_tick) or None,
                    ),
                )
                if fw.faulted:
                    result["owner"] = None
        if identities := self.model_identities():
            result["active_actor_sha256"] = identities.get(result["owner"])
        return result

    def summary(self):
        events = self.handover.events
        result = dict(
            events=events,
            backend=self.plan.assets["engine"],
            PPO_updates=0,
            capability_accepted=False,
        )
        if identities := self.model_identities():
            result["bound_actor_sha256"] = identities
        if not self.rows:
            return result
        jump = next((x["tick"] for x in events if x["owner"] == "jump"), None)
        ret = next((x["tick"] for x in events if x["owner"] == "motion"), None)
        air = [
            x
            for x in self.rows
            if jump is not None
            and x["tick"] >= jump
            and float(np.min(x["clearance"])) > 0.02
            and not np.any(x["normal"] > 2)
        ]
        result["takeoff"] = (
            None
            if not air
            else dict(
                tick=air[0]["tick"], forward_m_s=air[0]["forward"], vertical_m_s=air[0]["vertical"]
            )
        )
        landed = (
            []
            if not air
            else [x for x in self.rows if x["tick"] > air[0]["tick"] and np.all(x["normal"] > 2)]
        )
        result["landing"] = (
            None if not landed else dict(tick=landed[0]["tick"], forward_m_s=landed[0]["forward"])
        )
        post = [] if ret is None else [x for x in self.rows if x["tick"] >= ret + 1200]
        result["motion_after_1200ms"] = (
            None
            if not post
            else dict(
                tick=post[0]["tick"],
                forward_m_s=post[0]["forward"],
                height_m=float(post[0].get("height", post[0]["root"][2])),
            )
        )
        return result

    def trace(self):
        if getattr(self, "diagnostic", None) is not None:
            return self.diagnostic.arrays()
        return {
            k: np.asarray([r[k] for r in self.rows])
            for k in (
                "tick",
                "owner",
                "forward",
                "vertical",
                "normal",
                "clearance",
                "root",
                "adopted",
            )
        }

    def save_capture(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        write_npz(directory / "signals.npz", self.trace())
        diagnostic = getattr(self, "diagnostic", None)
        rows = diagnostic.poses if diagnostic is not None else self.pose_rows
        ticks, pos, quat = zip(*rows, strict=True)
        # Same Isaac SDK tensor convention as existing jump_video_capture: xyzw.
        quat = np.asarray(quat)
        write_npz(
            directory / "trace.npz",
            dict(
                ticks=np.asarray(ticks),
                body_names=np.asarray(self.env.scene.robot.body_names),
                body_position_m=np.asarray(pos),
                body_quaternion_xyzw=quat,
            ),
        )
        trace = directory / "trace.npz"
        flat = self.plan.assets.get("flat_relay_capture")
        write_json(
            directory / "capture.json",
            dict(
                version="wheel_leg_pose_capture_v1",
                task="jump",
                trace_sha256=file_sha256(trace),
                physics_dt_s=0.001,
                pose_quaternion_order="xyzw",
                original_usd=self.plan.assets["bindings"]["asset"],
                ground_z_m=0.0,
                root_body="robot",
                **(
                    {
                        "flat_replay": flat,
                        "actual_physics_ticks": int(ticks[-1] - ticks[0]),
                        "engine": self.plan.assets["engine"],
                        "models": {
                            "jump": self.jump.source.sha256,
                            "motion": self.motion_source_sha256,
                        },
                    }
                    if flat is not None
                    else {}
                ),
                relay=self.summary(),
            ),
        )
        write_json(directory / "relay.json", self.summary())
        write_json(
            directory / "physical.json",
            dict(
                physical=self.env.scene.physical_contract,
                readback=self.env.scene.collision_readback,
            ),
        )
        return str(directory)

    def close(self):
        self.env.close()


class IsaacPlayer(RelayPlayer):
    """Isaac keeps its existing constructor and native input adapter."""


class IsaacViewer:
    def __init__(self, plant):
        self.plant = plant
        self.cam = SimpleNamespace(lookat=np.zeros(3))

    def is_running(self):
        return self.plant.env.app.is_running()

    def sync(self):
        self.plant.env.scene.sim.render()
