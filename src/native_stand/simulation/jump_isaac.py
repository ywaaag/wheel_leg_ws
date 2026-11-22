"""ABI4 PhysX consumer with the common owner/driver/PPO and existing task math.

The declared compute contract selects CPU reference or CUDA firmware/Warp
inverse feedback. First-terminal-tick Critic rows stay on the tensor device;
episode metadata, curriculum objects and durable serialization use the host.
"""

from __future__ import annotations

import atexit
import contextlib
import copy
import ctypes as C
import sys
import tempfile
import traceback
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from native_stand.artifacts.io import json_digest, read_json, write_json
from native_stand.learning.ppo.performance import Measurement
from native_stand.simulation.jump_build import build
from native_stand.simulation.jump_isaac_bridge import InverseFeedback, critic_execution
from native_stand.simulation.jump_isaac_critic import BatchCritic, RowCritic, TerminalBatch
from native_stand.simulation.jump_isaac_scene import ORDERED_TENSOR_IO
from native_stand.simulation.jump_response import Response
from native_stand.simulation.jump_unified import UnifiedV4Execution
from native_stand.tasks.jump import launch_shape, skill_course
from native_stand.tasks.jump.adaptive_course import AdaptiveCourse
from native_stand.tasks.jump.dense_reward import (
    TaskSpec,
    motion_limit_violation,
    policy_substep_reward,
)
from native_stand.tasks.jump.geometry import CHANNELS
from native_stand.tasks.jump.isaac_contract import TRAINING
from native_stand.tasks.jump.outcome import motor_request_mode
from native_stand.tasks.jump.unified import BALANCE
from native_stand.tasks.jump.unified_reward import VERSION as REWARD_VERSION
from native_stand.tasks.jump.unified_reward import LaunchShapePacket, UnifiedPacket, UnifiedReward

_PROCESS_APP = None

TRAINING_SEMANTICS = dict(
    reward=REWARD_VERSION,
    request="single_request_first_BALANCE_at_or_after_1500ms",
)


def _on_tensor_stream(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        stream = getattr(self, "_tensor_stream", None)
        if stream is None:
            return method(self, *args, **kwargs)
        import warp as wp

        if torch.cuda.current_stream(self.device) != self._torch_stream:
            raise RuntimeError("Jump PhysX tensor I/O must stay on the worker's Torch stream")
        if wp.get_stream(self.device) is stream:
            return method(self, *args, **kwargs)
        with wp.ScopedStream(stream, sync_exit=True):
            return method(self, *args, **kwargs)

    return run


def execution_readback(execution, inverse):
    """Describe constructed consumers rather than infer them from device=cuda."""
    device_control = hasattr(execution, "gpu")
    device_inverse = getattr(inverse, "version", None) == "jump_PhysX_Warp_inverse_float32_v1"
    return dict(
        C_execution="CUDA firmware C consumer" if device_control else "batched CPU C bridge",
        support=(
            "PhysX state->Warp device inverse model; simulation hypothesis, no contact observation"
            if device_inverse
            else "PhysX state->CPU inverse model; simulation hypothesis, no contact observation"
        ),
        control_implementation=type(execution).__module__ + "." + type(execution).__qualname__,
        C_v4_motor_request_field=getattr(execution, "motor_request_field", "final_model_nm"),
        inverse_implementation=type(inverse).__module__ + "." + type(inverse).__qualname__,
        contact_generation_device="See collision_readback; independent from C/inverse placement",
    )


def scheduled_request(request, elapsed_ms, state):
    """Delay a single episode request while busy; C retains all entry gates.

    RLJumpInit on physical reset clears request_id. Once C consumes the
    rising edge, its request_id prevents retries, including rejected requests.
    """
    return (
        request["kind"] == "ground_active_jump"
        and elapsed_ms >= 1500
        and state.phase == BALANCE
        and state.request_id == 0
    )


def validate_job(job):
    from native_stand.simulation.jump_mechanical_stops import stop_record
    from native_stand.tasks.jump.outcome import isaac_contact
    from native_stand.tasks.jump.spec import build_task

    build_task(job)
    isaac_contact(job)
    from native_stand.simulation.jump_isaac_scene import physical_contract

    physical_contract(
        job.runtime.envs,
        job.assets.get("jump_wheel_collision"),
        job.assets.get("jump_ground"),
        mechanical_stops=stop_record(job.assets),
        solver_profile=job.assets.get("jump_isaac", {}).get("solver_profile"),
    )
    if job.assets.get("jump_balance_collection") is not None:
        from native_stand.simulation.jump_teaching import collection_commands

        collection_commands(job)
    if job.assets.get("jump_compute") not in (None, "cuda_firmware_warp_inverse_v1"):
        raise ValueError("Explicit supported Jump compute contract required")
    if job.assets.get("jump_statistics") not in (None, "cohort_sufficient_statistics_v1"):
        raise ValueError("Unknown explicit Jump statistics version")
    from native_stand.tasks.jump import skill_course
    from native_stand.tasks.jump.outcome import REWARD, enabled

    expected_reward = (
        skill_course.reward_version(job)
        if skill_course.enabled(job)
        else REWARD
        if enabled(job)
        else REWARD_VERSION
    )
    if job.reward.version != expected_reward:
        raise ValueError("Explicit current Jump reward version required")
    if enabled(job) and abs(job.ppo.gamma - np.exp(-0.2 * job.control.policy_dt_s)) > 1e-12:
        raise ValueError("Jump outcome potential must use the PPO physical discount")
    if job.backend != "isaac" or job.action.version != TRAINING or job.runtime.device != "cuda:0":
        raise ValueError("Explicit Jump Isaac ABI4/CUDA0 contract required")
    if (job.control.physics_dt_s, job.control.pd_dt_s, job.control.policy_dt_s) != (
        0.001,
        0.005,
        0.01,
    ):
        raise ValueError("Jump1/5/10ms")
    if job.model.critic_privileged_version != skill_course.critic_version(job):
        raise ValueError("Jump Isaac Critic identity")
    if launch_shape.enabled(job) and job.assets.get("jump_physics_transition") is not None:
        raise ValueError(
            "Jump launch shape uses a new Critic; old runs are not full recovery sources"
        )
    if job.assets.get("jump_restore_mode") != "fresh_reset":
        raise ValueError(
            "PhysX full hidden solver restoration is unavailable; fresh_reset required"
        )
    resources = job.assets.get("jump_isaac", {})
    if not resources.get("gpu_uuid"):
        raise ValueError("Explicit physical GPU UUID required")
    if resources.get("tensor_io") not in (None, ORDERED_TENSOR_IO):
        raise ValueError("Unknown explicit Jump PhysX tensor I/O contract")
    if job.limits.smoke_updates:
        raise ValueError(
            "Jump Isaac uses one formal stage; bound initial updates with --max-updates"
        )
    policy = resources.get("resource_policy", {})
    if policy.get("bounded_physical_io_only") is True and (
        job.runtime.envs > 2 or job.limits.formal_updates or job.limits.sample_limit is not None
    ):
        raise ValueError("Bounded shared-GPU diagnosis cannot carry PPO work")


class IsaacJump:
    supported_attempt = False
    stationary_motion = False
    device = "cuda:0"
    infinite_horizon = False

    def __init__(self, job, *, measurement=None, output=None):
        validate_job(job)
        self.job = job
        self.num_envs = job.runtime.envs
        self.measurement = measurement or Measurement(False, "cpu")
        if output is None:
            durable = Path(job.assets["jump_isaac"]["execution_root"])
            durable.mkdir(parents=True, exist_ok=True)
            output = tempfile.mkdtemp(prefix=job.name + "-", dir=durable)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.scene = self.app = None
        self._tensor_stream = None
        self._app_exit_code = 0
        self._obs = None
        self.completed = []
        self.serial = 0
        from native_stand.simulation.jump_isaac_scene import physical_contract
        from native_stand.simulation.jump_mechanical_stops import stop_record

        self.physical_contract = physical_contract(
            self.num_envs,
            job.assets.get("jump_wheel_collision"),
            job.assets.get("jump_ground"),
            mechanical_stops=stop_record(job.assets),
            solver_profile=job.assets.get("jump_isaac", {}).get("solver_profile"),
        )
        self.teaching_commands = None
        if job.assets.get("jump_balance_collection") is not None:
            from native_stand.simulation.jump_teaching import collection_commands

            self.teaching_commands = torch.tensor(collection_commands(job), device=self.device)
        from native_stand.tasks.jump.dense_reward import RewardConfig
        from native_stand.tasks.jump.outcome import (
            attempt_entry,
            controller_record,
            enabled,
            isaac_contact,
            reward_config,
        )

        self.outcome_objective = enabled(job)
        self.measured_contact = isaac_contact(job)
        self.stationary_motion = skill_course.stationary(job)
        self.supported_attempt = attempt_entry(job)
        controller = controller_record(job) if self.outcome_objective else None
        self.request_after_ms = controller["request_after_ms"] if controller else 1500
        self.reward_config = reward_config(job) if self.outcome_objective else RewardConfig()
        self.training_semantics = dict(TRAINING_SEMANTICS)
        if self.outcome_objective:
            self.training_semantics.update(
                reward=job.reward.version,
                request="pending_request_after_300ms_until_acceptance",
                controller=controller,
            )
        if self.supported_attempt:
            self.training_semantics["request"] = controller["request"]
        if self.job.assets.get("jump_compute") == "cuda_firmware_warp_inverse_v1":
            self.training_semantics["compute"] = "cuda_firmware_warp_inverse_v1"
        self.identity = json_digest(
            dict(
                contract=job.assets["jump_contract_data"],
                schema=job.assets["jump_critic_schema"],
                course=job.assets["jump_course"],
                backend=TRAINING,
                physics=self.physical_contract,
                training=self.training_semantics,
                envs=self.num_envs,
            )
        )
        try:
            self._build()
        except BaseException as exc:
            self._app_exit_code = 1
            write_json(
                self.output / "construction_failure.json",
                dict(error=repr(exc), traceback=traceback.format_exc()),
            )
            try:
                self.close()
            except BaseException as cleanup:
                exc.add_note("Jump construction cleanup: " + repr(cleanup))
            raise

    def _build(self):
        from native_stand.simulation.recovery_isaac.backend import require_idle_gpu
        from native_stand.simulation.recovery_isaac.runtime_safety import preserve_worker_signals

        resources = self.job.assets["jump_isaac"]
        readback = require_idle_gpu(
            resources["gpu_uuid"],
            resources["resource_policy"],
            allow_bounded_diagnostic_owner=True,
            shared_training_task=resources["resource_policy"].get("shared_training_task"),
        )
        # Runtime imports below occur only after the existing AppLauncher.
        from isaaclab.app import AppLauncher

        global _PROCESS_APP
        if _PROCESS_APP is None:
            with preserve_worker_signals():
                self.app = AppLauncher(
                    {
                        "headless": True,
                        "device": self.device,
                        "multi_gpu": False,
                        "fast_shutdown": True,
                    }
                ).app
            _PROCESS_APP = self.app
            # Kit fast shutdown must happen after the common worker settles.
            atexit.register(self._exit_app)
        else:
            # Sequential public supervision collect phases share the one Kit
            # process, while scenes/worlds always start fresh after close().
            self.app = _PROCESS_APP
            import isaaclab.sim as sim_utils

            sim_utils.create_new_stage()
        if resources.get("tensor_io") == ORDERED_TENSOR_IO:
            import warp as wp

            wp.init()
            self._torch_stream = torch.cuda.current_stream(self.device)
            if self._torch_stream != torch.cuda.default_stream(self.device):
                raise RuntimeError("Jump ordered PhysX I/O requires the Torch default stream")
            self._tensor_stream = wp.stream_from_torch(self._torch_stream)
        self._build_scene(readback)

    @_on_tensor_stream
    def _build_scene(self, readback):
        from native_stand.simulation.jump_isaac_scene import IsaacScene

        refs = self.job.assets["jump_bindings"]
        inputs = {
            name: read_json(refs[name]["path"])
            for name in ("description", "spring_geometry", "mechanics", "V4")
        }
        self.description = inputs["description"]
        self.springs = inputs["spring_geometry"]["springs"]
        self.mechanics = inputs["mechanics"]["mechanics"]
        V4 = inputs["V4"]
        with self.measurement.section("jump_C_build", synchronize=False):
            self.binding = build(self.output / "jump_abi4.so", measurement=self.measurement)
        self.inverse = InverseFeedback(self.description, self.springs, self.mechanics, V4)
        self.scene = IsaacScene(
            self.job, self.description, self.springs, self.mechanics, V4, self.inverse.initial
        )
        self._root_mass_COM = (
            torch.cat(
                (
                    self.scene.physics.mass[:, self.scene.root : self.scene.root + 1],
                    self.scene.physics.com[:, self.scene.root, :3],
                ),
                -1,
            )
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        material = self.scene.physics.material.detach().cpu().numpy()
        self._material_bounds = np.stack((material.min(1), material.max(1)), 1)
        # Mass is set once when this scene is constructed. Reset never changes
        # it; use a single batched read instead of one CUDA scalar per episode.
        self._total_mass_kg = self.scene.physics.mass.sum(-1).detach().cpu().numpy()
        execution_factory = UnifiedV4Execution
        execution_kwargs = {}
        if self.job.assets.get("jump_compute") == "cuda_firmware_warp_inverse_v1":
            from native_stand.simulation.jump_cuda_execution import CudaExecution
            from native_stand.simulation.jump_device_inverse import DeviceInverse

            execution_factory = CudaExecution
            execution_kwargs["cuda_output"] = self.output / "cuda_firmware"
            execution_kwargs["motor_request"] = motor_request_mode(self.job)
            self.device_inverse = DeviceInverse(self.inverse, self.num_envs, self.device)
        if self.outcome_objective:
            from native_stand.simulation.jump_unified import job_controller_config

            execution_kwargs["config"] = job_controller_config(self.job)
        self.execution = execution_factory(
            self.binding["path"],
            V4,
            Response,
            self.num_envs,
            device=self.device,
            library_sha=self.binding["sha256"],
            row_faults=True,
            **execution_kwargs,
        )
        self.execution.c.measurement = self.measurement
        cfg = self.execution.c.config
        cfg.enabled = cfg.model_available = 1
        cfg.model_id = 0x53494D34
        cfg.model_input_id = self.execution.c.INPUT_CONTRACT
        cfg.model_output_id = self.execution.c.OUTPUT_CONTRACT
        if hasattr(self.execution, "gpu"):
            self.execution.gpu.config.copy_(self.execution.gpu.words(cfg))
        self.courses = [
            AdaptiveCourse(seed=self.job.runtime.seed + i, **self.job.assets["jump_course"])
            for i in range(self.num_envs)
        ]
        self.envs = [
            SimpleNamespace(plant=SimpleNamespace(binding=self.binding), course=c)
            for c in self.courses
        ]
        self.requests = [None] * self.num_envs
        self.rewards = [None] * self.num_envs
        self.critics = [
            RowCritic(
                len(self.mechanics["joint_names"]), version=self.job.model.critic_privileged_version
            )
            for _ in self.courses
        ]
        self.starts = np.zeros(self.num_envs, dtype=np.int64)
        self.balance_s = np.zeros(self.num_envs)
        self.balance_good = np.zeros(self.num_envs)
        self.motor = torch.zeros(self.num_envs, 6, device=self.device)
        self.NET = torch.zeros_like(self.motor)
        self.passive = torch.zeros_like(self.motor)
        self.prepared_tick = -1
        self.reset()
        write_json(
            self.output / "construction.json",
            dict(
                version="jump_construction_readback_v2",
                status="CONSTRUCTED",
                resource_readback=readback,
                nominal_model_properties=getattr(self.scene.physics, "last_readback", {}),
                backend=self.scene.collision_readback["physics_execution"]["backend_label"],
                physics_execution=self.scene.collision_readback["physics_execution"],
                **execution_readback(self.execution, getattr(self, "device_inverse", self.inverse)),
                collision_readback=self.scene.collision_readback,
                initial_geometric_gaps={
                    name: self.scene.measured()[name].detach().cpu().tolist()
                    for name in ("clearance", "collision_clearance", "guide_clearance")
                    if name in self.scene.measured()
                },
                actual_runtime_schema=self.critics[0].schema.contract(),
                physics_restore="fresh_reset",
                tensor_io=self.job.assets["jump_isaac"].get("tensor_io"),
                startup_engine_ticks=self.scene.actual_ticks,
                physical_contract=self.physical_contract,
                minimum_spawn_floor_margin_m=self.scene.minimum_floor_margin_m,
            ),
        )

    def set_measurement(self, measurement):
        self.measurement = measurement
        if hasattr(self, "execution"):
            self.execution.c.measurement = measurement

    @_on_tensor_stream
    def host(self):
        key = (self.scene.actual_ticks, self.scene.reset_epoch)
        if getattr(self, "_host_key", None) == key:
            return self._host_cache
        with self.measurement.section("jump_PhysX_readback", synchronize=False):
            measured = self.scene.measured()
            measured = {**measured, "motor": self.motor, "NET": self.NET, "passive": self.passive}
            widths = [v[0].numel() for v in measured.values()]
            packed = (
                torch.cat([v.reshape(self.num_envs, -1).float() for v in measured.values()], -1)
                .detach()
                .cpu()
                .numpy()
            )
            self.measurement.count("jump_host_batch_transfers")
            host = {}
            start = 0
            for (name, value), width in zip(measured.items(), widths, strict=True):
                row = packed[:, start : start + width].reshape(tuple(value.shape))
                host[name] = row.astype(bool) if value.dtype == torch.bool else row
                start += width
        from native_stand.simulation.jump_collision_readback import guarded_clearance
        from native_stand.simulation.jump_isaac_scene import (
            PhysicalReadbackError,
            validate_physical_measurement,
        )

        try:
            validate_physical_measurement(host)
        except PhysicalReadbackError as exc:
            # Keep the actual rejected packet: the optimizer checkpoint cannot
            # reconstruct PhysX's hidden contact state after a fresh reset.
            row, *component = exc.index
            gap = guarded_clearance(host)
            prior = getattr(self, "_physical_guard_done", None)
            detail = dict(
                rejected_row=row,
                rejected_field=exc.field,
                rejected_component=component,
                already_terminal=None if prior is None else bool(prior[row]),
                minimum_clearance_row=int(np.argmin(gap) // gap.shape[1]),
            )
            if exc.field == "closure" and hasattr(self.scene, "geometry"):
                detail["closure_loop"] = self.scene.geometry["loops"][component[0]]["name"]
            execution = getattr(self, "execution", None)
            if execution is not None:
                gpu = getattr(execution, "gpu", None)
                if gpu is not None:
                    with contextlib.suppress(Exception):
                        detail["C_phase"] = int(gpu.field("phase")[row].item())
                        detail["C_fault_code"] = int(gpu.field("fault")[row].item())
            try:
                write_json(
                    self.output / "physical_failure.json",
                    dict(
                        error=str(exc),
                        actual_engine_tick=self.scene.actual_ticks,
                        reset_epoch=self.scene.reset_epoch,
                        **detail,
                        measured={
                            name: (
                                value[row].tolist()
                                if np.isfinite(value[row]).all()
                                else value[row].astype(str).tolist()
                            )
                            for name, value in host.items()
                        },
                    ),
                )
            except OSError as evidence_error:
                exc.add_note(f"Physical failure evidence write failed: {evidence_error}")
            raise
        self._host_key, self._host_cache = key, host
        return host

    def prepare(self, host, *, reset_ids=None):
        from native_stand.tasks.jump.outcome import request_phase

        e = self.execution
        if hasattr(e, "gpu"):
            if self.prepared_tick == e.tick and reset_ids is None:
                return
            if reset_ids is None and e.tick % 5:
                self.prepared_tick = e.tick
                return
            section = "jump_GPU_inverse_C" if reset_ids is None else "jump_reset_GPU_inverse_C"
            with self.measurement.section(section, synchronize=False):
                measured = self.scene.measured()
                feedback = self.device_inverse.evaluate(measured, self.motor, self.NET)
                request = (
                    self._active_requests
                    & ((e.tick - self._device_starts) >= self.request_after_ms)
                    & request_phase(e.gpu.field("phase"), supported_attempt=self.supported_attempt)
                    & (e.gpu.field("epoch" if self.outcome_objective else "request_id") == 0)
                )
                if self.teaching_commands is not None:
                    request = torch.zeros_like(request)
                options = {}
                if self.measured_contact:
                    from native_stand.simulation.jump_mechanical_stops import contact_mask

                    options["support_mask"] = contact_mask(measured)
                e.prepare_device(
                    feedback,
                    request,
                    reset_ids=reset_ids,
                    command=self.teaching_commands,
                    **options,
                )
            self.prepared_tick = e.tick
            return
        if self.prepared_tick == e.tick and reset_ids is None:
            return
        if reset_ids is None and e.tick % 5:
            self.prepared_tick = e.tick
            return
        indices = range(self.num_envs) if reset_ids is None else reset_ids
        with self.measurement.section("jump_inverse_C_feedback", synchronize=False):
            rows = []
            for i in indices:
                request = self.requests[i]
                elapsed = e.tick - self.starts[i]
                key = (
                    (
                        request["kind"] == "ground_active_jump"
                        and elapsed >= self.request_after_ms
                        and request_phase(
                            e.c.states[i].phase, supported_attempt=self.supported_attempt
                        )
                        and e.c.states[i].epoch == 0
                    )
                    if self.outcome_objective
                    else scheduled_request(request, elapsed, e.c.states[i])
                )
                rows.append(
                    self.inverse.input(
                        tick=e.tick,
                        state=e.c.states[i],
                        root=host["root"][i],
                        joint=host["joint"][i],
                        acceleration=host["acceleration"][i],
                        motor=host["motor"][i],
                        NET=host["NET"][i],
                        command=[0.0, 0.0, 0.34],
                        request=key,
                    )
                )
            if reset_ids is None:
                e.update(rows)
            else:
                for i, row in zip(indices, rows, strict=True):
                    e.input_rows[i] = row
                    e.c.inputs[i] = row
                    if e.tick % 5 == 0:
                        e.c.lib.RLJumpStep(
                            C.byref(e.c.states[i]), C.byref(e.c.inputs[i]), C.byref(e.c.config)
                        )
                        self.measurement.count("jump_C_FSM_calls", reason="partial_reset_row")
        self.prepared_tick = e.tick

    def packet(self, i, h, dt, *, fault=False):
        state = self.execution.c.states[i]
        cls = LaunchShapePacket if "guide_clearance" in h else UnifiedPacket
        return cls(
            dt_s=dt,
            phase=int(state.phase),
            owner=int(state.owner),
            COM_height_m=float(h["COM"][i, 2]),
            COM_velocity_m_s=tuple(h["COMv"][i]),
            root_height_m=float(h["root"][i, 2]),
            tilt_rad=tuple(h["tilt"][i]),
            omega_rad_s=tuple(h["omega"][i]),
            leg_length_m=tuple(h["length"][i]),
            leg_swing_rad=tuple(h["swing"][i]),
            spring_length_m=tuple(h["spring"][i]),
            contact=tuple(h["contact"][i]),
            tire_clearance_m=tuple(h["clearance"][i]),
            wheel_normal_force_N=tuple(h["normal"][i]),
            contact_slip_m_s=tuple(h["slip"][i]),
            actual_motor_Nm=tuple(h["motor"][i]),
            actual_dq_rad_s=tuple(
                h["joint"][i, 1, [self.mechanics["joint_names"].index(n) for n in CHANNELS]]
            ),
            adopted_target=tuple(state.adopted),
            force_valid=True,
            motion_confirmed=bool(state.phase == BALANCE and state.success),
            fault=bool(fault or state.fault or h["restricted"][i] or h["closure"][i].max() > 0.005),
            **(
                dict(
                    guide_clearance_m=float(h["guide_clearance"][i]),
                    guide_contact=bool(h["guide_contact"][i]),
                )
                if cls is LaunchShapePacket
                else {}
            ),
        )

    def _device_guard_summary(self):
        from native_stand.simulation.jump_collision_readback import guarded_clearance

        measured = self.scene.measured()
        packed = torch.cat([v.reshape(self.num_envs, -1).float() for v in measured.values()], -1)
        return torch.stack(
            (
                torch.isfinite(packed).all().float(),
                guarded_clearance(measured).amin(),
                measured["closure"].amax(),
                torch.isfinite(torch.stack((self.motor, self.NET, self.passive))).all().float(),
            )
        )

    def _check_device_guard(self, scalars):
        from native_stand.simulation.jump_isaac_scene import PHYSICAL_CONTRACT

        if (
            scalars[0] == 0
            or scalars[3] == 0
            or -float(scalars[1]) > PHYSICAL_CONTRACT["maximum_wheel_penetration_m"]
            or float(scalars[2]) > PHYSICAL_CONTRACT["maximum_closure_residual_m"]
        ):
            self.host()  # retains the same rejection and original packet receipt
            raise RuntimeError("Device/host physical validation disagrees")

    def validate_device_measurement(self):
        """Same physical gate, reducing on device instead of copying all rows."""
        self._check_device_guard(self._device_guard_summary().cpu().numpy())

    def _reset_packets(self, ids):
        """Transfer the selected birth packets and all-row safety result together."""
        from native_stand.tasks.jump.device_reward import packet_from_columns

        values = self.device_packet(ids=ids, dt_s=0.0)
        columns = [value.reshape(len(ids), -1).float() for value in values.values()]
        summary = self._device_guard_summary()
        packed = torch.cat((summary, torch.cat(columns, -1).flatten()))
        with self.measurement.section("jump_reset_packet_transfer", synchronize=False):
            host = packed.cpu().numpy()
        self.measurement.count("jump_reset_packet_transfer_bytes", host.nbytes)
        self._check_device_guard(host[: len(summary)])
        born = host[len(summary) :].reshape(len(ids), -1)
        decoded = {}
        start = 0
        for name, col in zip(values, columns, strict=True):
            width = col.shape[-1]
            decoded[name] = born[:, start : start + width].reshape(values[name].shape)
            start += width
        return [packet_from_columns(decoded, j) for j in range(len(ids))]

    def device_packet(self, *, ids=None, dt_s=0.001):
        """Actual physical tensors plus C decisions; no per-row reward packets."""
        e = self.execution

        def select(rows):
            return rows if ids is None else rows.index_select(0, ids)

        # C adoption only changes at the 5ms controller/PD boundary. The
        # snapshot after that PD includes its actually adopted target.
        if hasattr(e, "gpu"):
            g = e.gpu
            field = g.field
            if ids is not None:
                from native_stand.simulation.jump_device_c import abi_field
                from native_stand.simulation.jump_shared_c import State

                state = select(g.states)

                def field(name):
                    return abi_field(state, State, name)

            c = torch.cat(
                (
                    torch.stack(
                        (field("phase"), field("owner"), field("fault"), field("success")),
                        -1,
                    ).double(),
                    field("adopted"),
                ),
                -1,
            )
        else:
            c = None
        key = (e.tick + 4) // 5
        if c is None and getattr(self, "_device_controller_key", None) != key:
            data = np.asarray(
                [[s.phase, s.owner, s.fault, s.success, *s.adopted] for s in e.c.states],
                dtype=np.float64,
            )
            self._device_controller = torch.as_tensor(data, device=self.device)
            self._device_controller_key = key
        if c is None:
            c = select(self._device_controller)
        m = self.scene.measured()
        if ids is not None:
            m = {name: select(value) for name, value in m.items()}
        leg_ids = getattr(self, "_reward_joint_ids", None)
        if leg_ids is None:
            leg_ids = self._reward_joint_ids = [
                self.mechanics["joint_names"].index(n) for n in CHANNELS
            ]
        n = len(c)
        return dict(
            dt_s=c.new_full((n,), dt_s),
            phase=c[:, 0],
            owner=c[:, 1],
            COM_height_m=m["COM"][:, 2],
            COM_velocity_m_s=m["COMv"],
            root_height_m=m["root"][:, 2],
            tilt_rad=m["tilt"],
            omega_rad_s=m["omega"],
            leg_length_m=m["length"],
            leg_swing_rad=m["swing"],
            spring_length_m=m["spring"],
            contact=m["contact"],
            tire_clearance_m=m["clearance"],
            wheel_normal_force_N=m["normal"],
            contact_slip_m_s=m["slip"],
            actual_motor_Nm=select(self.motor),
            actual_dq_rad_s=m["joint"][:, 1, leg_ids],
            adopted_target=c[:, 4:10],
            force_valid=torch.ones(n, dtype=torch.bool, device=self.device),
            motion_confirmed=(c[:, 0] == BALANCE) & c[:, 3].bool(),
            fault=c[:, 2].bool() | m["restricted"] | (m["closure"].amax(-1) > 0.005),
            external_takeoff_assist=torch.zeros(n, dtype=torch.bool, device=self.device),
            **(
                dict(guide_clearance_m=m["guide_clearance"], guide_contact=m["guide_contact"])
                if "guide_clearance" in m
                else {}
            ),
        )

    def physical(self, i, h):
        r = self.requests[i]
        mass_COM = self._root_mass_COM[i]
        elapsed = (self.execution.tick - self.starts[i]) * 0.001
        return dict(
            root_relative_state=h["root"][i],
            all_joint_q_dq_ddq=h["joint"][i],
            COM_height_velocity=np.r_[h["COM"][i, 2], h["COMv"][i]],
            leg_length_swing_spring=np.r_[h["length"][i], h["swing"][i], h["spring"][i]],
            closure_residuals=h["closure"][i],
            wheel_normal_slip_clearance=np.r_[h["normal"][i], h["slip"][i], h["clearance"][i]],
            motor_NET_passive=np.stack((h["motor"][i], h["NET"][i], h["passive"][i])),
            root_mass_COM=mass_COM,
            material_min_max=self._material_bounds[i],
            elapsed_request=np.array(
                [
                    elapsed,
                    self.request_after_ms * 0.001 if r["kind"] == "ground_active_jump" else 0.0,
                    r["kind"] == "ground_active_jump",
                ]
            ),
        )

    def row_observation(self, i, h, actor, *, execution=None):
        if hasattr(self.execution, "gpu"):
            self.execution.gpu.sync_to_host()
        if hasattr(self, "device_reward"):
            self.device_reward.export([i], self.rewards)
        return self.critics[i].pack(
            self.execution if execution is None else execution,
            i,
            actor,
            self.physical(i, h),
            self.rewards[i],
            self.requests[i],
        )

    def critic_snapshot(self):
        with self.measurement.section("jump_critic_readback", synchronize=False):
            result = critic_execution(self.execution)
            self.measurement.count("jump_critic_batch_transfers", result.transfer_batches)
            return result

    @_on_tensor_stream
    def observations(self):
        if self._obs is not None:
            return self._obs
        with self.measurement.section("jump_observation_pack", synchronize=False):
            h = (
                self.host()
                if not hasattr(self, "batch_critic") or not hasattr(self.execution, "gpu")
                else None
            )
            self.prepare(h)
            if hasattr(self.execution, "gpu"):
                actor, valid = self.execution.observe_device()
            else:
                actor, valid = self.execution.observe()
            if not hasattr(self, "batch_critic"):
                self.batch_critic = BatchCritic(
                    self, actor.detach().cpu().numpy() if torch.is_tensor(actor) else actor, h
                )
            critic = self.batch_critic.pack(self, actor)
            if hasattr(self.execution, "gpu"):
                phase = self.execution.gpu.field("phase")[:, None]
                owner = self.execution.gpu.field("owner")[:, None]
            else:
                phase = torch.tensor(
                    [[s.phase] for s in self.execution.c.states], device=self.device
                )
                owner = torch.tensor(
                    [[s.owner] for s in self.execution.c.states], device=self.device
                )
            if not getattr(self, "_critic_schema_checked", False):
                schema = self.critics[0].schema.contract()
                if json_digest(schema) != json_digest(self.job.assets["jump_critic_schema"]):
                    raise ValueError("Actual Isaac Critic schema differs from frozen job")
                self._critic_schema_checked = True
            self._obs = TensorDict(
                dict(
                    student_actor=torch.as_tensor(actor, device=self.device),
                    student_critic=critic,
                    recovery_actor_valid=torch.as_tensor(valid[:, None], device=self.device),
                    jump_C_phase=phase,
                    jump_C_owner=owner,
                ),
                batch_size=[self.num_envs],
            )
            return self._obs

    @_on_tensor_stream
    def reset(self, ids=None):
        from native_stand.tasks.jump.device_reward import DeviceReward
        from native_stand.tasks.jump.skill_course import SkillTaskSpec

        previous = self._obs
        partial = ids is not None and len(ids) < self.num_envs
        prepared = self.prepared_tick == self.execution.tick
        ids = list(range(self.num_envs)) if ids is None else [int(i) for i in ids]
        if not ids:
            return self.observations()
        gpu = hasattr(self.execution, "gpu")
        with self.measurement.section("jump_reset", synchronize=False):
            self.measurement.count("jump_reset_batches")
            self.measurement.count("jump_reset_pool_rows", self.num_envs)
            self.measurement.count("jump_environment_resets", len(ids))
            with self.measurement.section("jump_reset_course_requests", synchronize=False):
                for i in ids:
                    if self.teaching_commands is not None:
                        from native_stand.simulation.jump_teaching import teaching_request

                        self.requests[i] = teaching_request(self.requests[i])
                    else:
                        if self.requests[i] is not None:
                            self.courses[i].pending.pop(self.requests[i]["request_id"], None)
                        self.requests[i] = self.courses[i].next_episode()
            indices = torch.tensor(ids, device=self.device)
            with self.measurement.section("jump_reset_PhysX_pose_forward", synchronize=False):
                self.scene.reset(indices, [self.requests[i] for i in ids], self.inverse.initial)
            with self.measurement.section("jump_reset_C_V4", synchronize=False):
                q = self.scene.robot.data.joint_pos.torch.index_select(0, indices)[
                    :, self.scene.ids
                ]
                dq = self.scene.robot.data.joint_vel.torch.index_select(0, indices)[
                    :, self.scene.ids
                ]
                self.execution.reset(indices, q, dq)
                if not gpu:
                    adopted = self.execution.v4.adopted[indices].detach().cpu().numpy()
                    for row, i in enumerate(ids):
                        state = self.execution.c.states[i]
                        state.adopted_valid = 1
                        state.adopted_sequence = 1
                        state.adopted_tick = state.phase_tick = self.execution.tick
                        state.adopted[:] = adopted[row]
                        state.first_hold = 1
                for value in (self.motor, self.NET, self.passive):
                    value.index_fill_(0, indices, 0)
            for i in ids:
                self.starts[i] = self.execution.tick
                self.balance_s[i] = self.balance_good[i] = 0
            if gpu:
                if not hasattr(self, "_active_requests"):
                    self._active_requests = torch.empty(
                        self.num_envs, dtype=torch.bool, device=self.device
                    )
                    self._device_starts = torch.empty(
                        self.num_envs, dtype=torch.int64, device=self.device
                    )
                self._active_requests[indices] = torch.tensor(
                    [self.requests[i]["kind"] == "ground_active_jump" for i in ids],
                    device=self.device,
                )
                self._device_starts.index_fill_(0, indices, self.execution.tick)
            self.prepared_tick = -1
            self._obs = None
            # The prior CUDA reward birth packet used the pre-prepare C state
            # paired with real post-forward measurements, even for mid-batch reset.
            h = None if gpu else self.host()
            born = self._reset_packets(indices) if gpu else None
            if partial and prepared:
                self.prepare(h, reset_ids=indices if gpu else ids)
            for j, i in enumerate(ids):
                r = self.requests[i]
                spec = (SkillTaskSpec if "objective" in r else TaskSpec)(
                    kind=r["kind"],
                    horizon_s=r["seconds"],
                    mass_kg=float(self._total_mass_kg[i]),
                    target_rise_m=r["target_rise_m"],
                    target_clearance_m=r["target_clearance_m"],
                    air_leg_m=r["air_leg_m"],
                    entry_height_m=r["entry_height_m"],
                    **({"objective": r["objective"]} if "objective" in r else {}),
                )
                self.rewards[i] = UnifiedReward.start(
                    spec, born[j] if gpu else self.packet(i, h, 0.0), self.reward_config
                )

            if not hasattr(self, "device_reward"):
                self.device_reward = DeviceReward(self.rewards, self.device)
                self.device_balance_s = torch.zeros(
                    self.num_envs, dtype=torch.float64, device=self.device
                )
                self.device_balance_good = torch.zeros_like(self.device_balance_s)
                self.device_phase_seconds = torch.zeros(
                    self.num_envs, 10, dtype=torch.float64, device=self.device
                )
            else:
                with self.measurement.section("jump_reset_reward_upload", synchronize=False):
                    transferred = self.device_reward.reset(ids, self.rewards, index=indices)
                    self.measurement.count("jump_reset_reward_upload_bytes", transferred)
                    self.device_balance_s.index_fill_(0, indices, 0)
                    self.device_balance_good.index_fill_(0, indices, 0)
        self._device_controller_key = None
        result = self.observations()
        if partial and previous is not None:
            keep = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            keep.index_fill_(0, indices, False)
            for name, dest in result.items():
                mask = keep.reshape(self.num_envs, *([1] * (dest.ndim - 1)))
                torch.where(mask, previous[name], dest, out=dest)
        return result

    def step(self, raw):
        try:
            return self._step(raw)
        except Exception as exc:
            with contextlib.suppress(Exception):
                write_json(
                    self.output / "runtime_failure.json",
                    dict(
                        error=repr(exc),
                        traceback=traceback.format_exc(),
                        last_completed_engine_tick=self.scene.actual_ticks,
                        reset_epoch=self.scene.reset_epoch,
                        tensor_io=self.job.assets["jump_isaac"].get("tensor_io"),
                    ),
                )
            raise

    @_on_tensor_stream
    def _step(self, raw):
        start = self.observations()
        gpu = hasattr(self.execution, "gpu")
        valid = start["recovery_actor_valid"][:, 0]
        if not gpu:
            valid = valid.detach().cpu().numpy()
        if (self.execution.publish_raw(raw, valid) < 0).any():
            raise RuntimeError("Actual C rejected raw publication")
        done = (
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if gpu
            else np.zeros(self.num_envs, dtype=bool)
        )
        valid_steps = (
            torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
            if gpu
            else np.zeros(self.num_envs, dtype=np.int32)
        )
        reward = torch.zeros(self.num_envs, dtype=torch.float64, device=self.device)
        terminal = {}
        terminal_batch = None
        if gpu:
            if not hasattr(self, "_terminal_batch"):
                self._terminal_batch = TerminalBatch(
                    self.num_envs, start["student_critic"].shape[-1], self.device
                )
            terminal_batch = self._terminal_batch
        outcomes = [None] * self.num_envs
        for substep in range(10):
            if self.execution.tick % 5 == 0:
                self.prepare(None if hasattr(self.execution, "gpu") else self.host())
            q = self.scene.robot.data.joint_pos.torch[:, self.scene.ids]
            dq = self.scene.robot.data.joint_vel.torch[:, self.scene.ids]
            motor, net = self.execution.step(q, dq)
            self.motor.copy_(motor)
            self.NET.copy_(net)
            with self.measurement.section("jump_PhysX_step", synchronize=False):
                self.passive.copy_(self.scene.apply_effort(motor, net))
            self.measurement.count("jump_actual_engine_ticks", self.num_envs)
            self._physical_guard_done = done
            self.validate_device_measurement()
            self._physical_guard_done = None
            values = self.device_packet()
            enabled = torch.as_tensor(~done, device=self.device)
            self.device_phase_seconds.scatter_add_(
                1, values["phase"].long()[:, None], enabled.double()[:, None] * 0.001
            )
            result = self.device_reward.run(values, enabled)
            new_done = result["terminated"] if gpu else result["terminated"].cpu().numpy()
            if self.outcome_objective:
                reward += policy_substep_reward(
                    result["total"],
                    result["shaping"],
                    index=substep,
                    dt_s=0.001,
                    discount_rate_s=self.reward_config.discount_rate_s,
                )
            else:
                reward += result["total"]
            valid_steps += ~done
            if not gpu:
                self.measurement.count("jump_reward_packets", int((~done).sum()))
            balance = enabled & (values["phase"] == BALANCE) & (values["owner"] == 2)
            cfg = self.device_reward.c
            good = (
                values["contact"].all(-1)
                & ((values["root_height_m"] - 0.34).abs() <= cfg.stable_height_error_m)
                & (values["tilt_rad"].abs().amax(-1) <= cfg.stable_tilt_rad)
                & (
                    torch.linalg.vector_norm(values["COM_velocity_m_s"][:, :2], dim=-1)
                    <= cfg.stable_vxy_m_s
                )
                & (
                    torch.linalg.vector_norm(values["omega_rad_s"], dim=-1)
                    <= cfg.stable_omega_rad_s
                )
            )
            self.device_balance_s += balance.double() * 0.001
            self.device_balance_good += (balance & good).double() * 0.001
            if gpu:
                # Only selected rows need a first-tick snapshot. The dynamic
                # index-size boundary remains; no full C/V4 readback occurs.
                ids = new_done.nonzero().flatten()
                if len(ids):
                    with self.measurement.section("jump_terminal_device_pack", synchronize=False):
                        terminal_batch.capture(self, ids, result)
                done |= new_done
                continue
            ended = np.flatnonzero(new_done).tolist()
            if ended:
                self.device_reward.export(ended, self.rewards)
                balance_stats = (
                    torch.stack((self.device_balance_s, self.device_balance_good), -1)[ended]
                    .cpu()
                    .numpy()
                )
                for j, i in enumerate(ended):
                    outcomes[i] = {k: bool(v[i]) for k, v in result.items() if k != "total"}
                    self.balance_s[i], self.balance_good[i] = balance_stats[j]
                done |= new_done
            if ended:
                h = self.host()
                if hasattr(self.execution, "gpu"):
                    self.execution.gpu.sync_to_host()
                actor, _ = self.execution.c.observe()
                execution = self.critic_snapshot()
                for i in ended:
                    terminal[i] = dict(
                        critic=self.row_observation(i, h, actor[i], execution=execution).copy(),
                        actor=actor[i].copy(),
                        phase=int(self.execution.c.states[i].phase),
                        owner=int(self.execution.c.states[i].owner),
                        fault=int(self.execution.c.states[i].fault),
                        physical=dict(
                            root_height_m=float(h["root"][i, 2]),
                            spring_m=h["spring"][i].tolist(),
                            leg_m=h["length"][i].tolist(),
                            closure_m=h["closure"][i].tolist(),
                            restricted=bool(h["restricted"][i]),
                            wheel_normal_N=h["normal"][i].tolist(),
                        ),
                    )
        if gpu:
            ids = done.nonzero().flatten()
            settled = torch.stack((done, valid_steps), dim=-1).cpu().numpy()
            done, valid_steps = settled[:, 0].astype(bool), settled[:, 1]
            self.measurement.count("jump_reward_packets", int(valid_steps.sum()))
            ended = np.flatnonzero(done).tolist()
            if ended:
                with self.measurement.section("jump_terminal_metadata", synchronize=False):
                    self.device_reward.export(ended, self.rewards)
                    self.measurement.count("jump_reward_export_batches")
                    terminal = terminal_batch.metadata(self, ids, ended)
                for i in ended:
                    outcomes[i] = terminal[i]["outcome"]
                    self.balance_s[i] = terminal[i]["balance_s"]
                    self.balance_good[i] = terminal[i]["balance_good"]
        self._obs = None
        terminal_next = self.observations()
        phases = terminal_next["jump_C_phase"].clone()
        owners = terminal_next["jump_C_owner"].clone()
        term_actor = terminal_next["student_actor"].clone()
        term_critic = terminal_next["student_critic"].clone()
        transition_valid = valid_steps == 10
        for i in np.flatnonzero(done):
            result = outcomes[i]
            r = self.requests[i]
            rew = self.rewards[i]
            motion_failure = motion_limit_violation(
                rew.previous, self.reward_config, has_taken_off=rew.has_taken_off
            )
            success = bool(
                result["active_jump_success"]
                if r["kind"] == "ground_active_jump"
                else result["landing_only_success"]
            )
            # A skill objective can complete on any physical substep. Its
            # finite terminal transition has no future bootstrap and remains
            # a valid on-policy sample for the action that caused the event.
            if "objective" in r and result["course_success"]:
                transition_valid[i] = True
            # The sampled action caused a finite task boundary at this exact
            # substep. Learn its failure return with no bootstrap, rather than
            # masking every early speed violation out of Actor optimization.
            task_end = self.reward_config.landing_recovery_credit and (
                rew.failure_paid or rew.timeout_paid
            )
            if (
                (motion_failure or task_end)
                and not terminal[i]["fault"]
                and terminal[i]["phase"] != 8
            ):
                transition_valid[i] = True
            if self.teaching_commands is None:
                self.courses[i].record(
                    r,
                    jump_control_s=rew.jump_control_s,
                    success=result.get("course_success", success),
                    fault=rew.failure_paid,
                )
            self.serial += 1
            self.completed.append(
                dict(
                    id=self.serial,
                    request=copy.deepcopy(r),
                    success=success,
                    course_success=result.get("course_success", success),
                    objective=r.get("objective", 2),
                    fault=bool(rew.failure_paid),
                    jump_control_s=rew.jump_control_s,
                    reason="task_failure"
                    if rew.failure_paid
                    else "task_timeout"
                    if rew.timeout_paid
                    else "task_end",
                    failure=(
                        "C_fault="
                        + str(terminal[i]["fault"])
                        + "; physical="
                        + repr(terminal[i]["physical"])
                    )
                    if rew.failure_paid
                    else None,
                    balance_seconds=float(self.balance_s[i]),
                    balance_good_seconds=float(self.balance_good[i]),
                    C_requests=terminal[i]["requests"]
                    if gpu
                    else int(self.execution.c.states[i].request_id),
                    C_accepted_jumps=terminal[i]["accepted"]
                    if gpu
                    else int(self.execution.c.states[i].epoch),
                    C_final_phase=int(terminal[i]["phase"]),
                    actual_takeoff=bool(rew.has_taken_off),
                    push_seen=bool(rew.push_seen),
                    apex_seen=bool(rew.apex_paid),
                    landing_stable=bool(rew.landing_paid),
                    COM_rise_m=float(rew.rise_m),
                    peak_tire_clearance_m=float(rew.peak_tire_clearance_m),
                )
            )
            if self.stationary_motion:
                self.completed[-1].update(
                    C_fault_code=terminal[i]["fault"],
                    failure_kind=motion_failure
                    or (
                        "C_fault"
                        if terminal[i]["fault"]
                        else "physical_task_failure"
                        if rew.failure_paid
                        else None
                    ),
                    terminal_motion=dict(
                        horizontal_speed_m_s=float(
                            np.linalg.norm(rew.previous.COM_velocity_m_s[:2])
                        ),
                        body_omega_rad_s=float(np.linalg.norm(rew.previous.omega_rad_s)),
                        vertical_speed_m_s=float(rew.previous.COM_velocity_m_s[2]),
                        wheel_rad_s=[float(rew.previous.actual_dq_rad_s[k]) for k in (2, 5)],
                    ),
                )
            if self.reward_config.launch_shape:
                best = rew.best
                self.completed[-1].update(
                    bilateral_launch_effort_fraction=best["push"] if rew.has_taken_off else None,
                    compressed_before_takeoff=bool(best["compressed"]),
                    closest_main_guide_gap_m=best["best_guide_gap_m"]
                    if best["best_guide_gap_m"] < 0.5
                    else None,
                    peak_leg_length_difference_m=best["length_asymmetry_peak_m"],
                    peak_leg_swing_difference_rad=best["swing_asymmetry_peak_rad"],
                )
            if self.reward_config.landing_recovery_credit:
                row = self.completed[-1]
                row["landing_training"] = dict(
                    touched=rew.has_landed,
                    best_settle_score=rew.best["settle"],
                    actor_transition_valid=bool(transition_valid[i]),
                )
                if row.get("failure_kind") == "physical_task_failure":
                    row["failure_kind"] = (
                        "nonwheel_contact"
                        if terminal[i]["physical"]["restricted"]
                        else "mechanical_range"
                    )
            if not gpu:
                phases[i] = terminal[i]["phase"]
                owners[i] = terminal[i]["owner"]
                term_actor[i] = torch.from_numpy(terminal[i]["actor"]).to(self.device)
                term_critic[i] = torch.from_numpy(terminal[i]["critic"]).to(self.device)
        if gpu and len(ids):
            phases[ids] = terminal_batch.status[ids, 0:1]
            owners[ids] = terminal_batch.status[ids, 1:2]
            term_actor[ids] = terminal_batch.actor[ids]
            term_critic[ids] = terminal_batch.critic[ids]
        terminal_obs = TensorDict(
            dict(
                student_actor=term_actor,
                student_critic=term_critic,
                jump_C_phase=phases,
                jump_C_owner=owners,
                recovery_actor_valid=terminal_next["recovery_actor_valid"].clone(),
            ),
            batch_size=[self.num_envs],
        )
        if done.any():
            self.reset(np.flatnonzero(done))
        return dict(
            observations=self.observations(),
            rewards=reward.float(),
            dones=torch.tensor(done, device=self.device),
            terminated=torch.tensor(done, device=self.device),
            truncated=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            terminal_observations=terminal_obs,
            extras=dict(
                actual_physics_steps=[10] * self.num_envs,
                episode_physics_steps=valid_steps.tolist(),
                transition_valid=torch.tensor(transition_valid, device=self.device),
                control_owner=torch.where(start["recovery_actor_valid"][:, 0], 0, 2),
                actual_C_owner=owners[:, 0],
                collection_conditions={},
            ),
        )

    def runtime_state(self):
        return dict(
            version=TRAINING,
            identity=self.identity,
            physical_contract=self.physical_contract,
            training_semantics=copy.deepcopy(self.training_semantics),
            restore="fresh_reset",
            execution=self.execution.state_dict(),
            courses=[c.state_dict() for c in self.courses],
            completed=copy.deepcopy(self.completed),
            serial=self.serial,
            visible_physics={k: v.copy() for k, v in self.host().items()},
            actual_engine_ticks=self.scene.actual_ticks,
            physical_hidden_solver_restored=False,
        )

    def load_runtime_state(self, value):
        if value["version"] != TRAINING or value["identity"] != self.identity:
            raise ValueError("Jump Isaac restore identity")
        self.courses = [AdaptiveCourse.restore(v) for v in value["courses"]]
        for c in self.courses:
            c.pending.clear()
        for i, c in enumerate(self.courses):
            self.envs[i].course = c
        self.requests = [None] * self.num_envs
        self.completed = copy.deepcopy(value["completed"])
        self.serial = value["serial"]
        self.reset()

    def initialize_from_training_state(self, value):
        transition = self.job.assets.get("jump_physics_transition", {})
        if value["identity"] != self.identity or transition.get("force_new_cohort") is True:
            if self.supported_attempt and (
                transition.get("source_training_semantics") != value["training_semantics"]
                or transition.get("target_training_semantics") != self.training_semantics
            ):
                raise ValueError("Explicit source and target Jump entry semantics required")
            source_envs = len(value["courses"])
            expansion = transition.get("environment_expansion")
            contraction = transition.get("environment_contraction")
            selected_courses = value["courses"]
            count_matches = source_envs == self.num_envs
            if not count_matches:
                count_matches = (
                    0 < source_envs < self.num_envs
                    and isinstance(expansion, dict)
                    and expansion
                    == dict(
                        source_envs=source_envs,
                        target_envs=self.num_envs,
                        existing_rows="preserve_course_rng_and_counters",
                        added_rows="job_seed_plus_row_index",
                        seed=self.job.runtime.seed,
                    )
                )
                if source_envs > self.num_envs > 0:
                    count_matches = contraction == dict(
                        source_envs=source_envs,
                        target_envs=self.num_envs,
                        retained_rows="first_target_rows_preserve_course_rng_and_counters",
                        other_rows="retained_in_source_checkpoint_not_simulated",
                    )
                    selected_courses = value["courses"][: self.num_envs]
            restart_course = (
                transition.get("course_restart") == "fresh_takeoff_to_touchdown"
                and self.physical_contract.get("mechanical_stops") is not None
                and self.num_envs == source_envs
            )
            old_physics = value.get("physical_contract") or {}
            from .jump_isaac_scene import solver_only_transition

            keep_stage = (
                transition.get("course_restart") == "preserve_stage_new_solver"
                and solver_only_transition(
                    old_physics,
                    self.physical_contract,
                    self.job.assets.get("jump_isaac", {}).get("solver_profile"),
                )
                and value.get("training_semantics") == self.training_semantics
                and self.num_envs == source_envs
            )
            landing_restart = transition.get("course_restart") == skill_course.LANDING_RESTART
            keep_landing_stage = (
                landing_restart
                and self.training_semantics.get("reward") == skill_course.LANDING_RECOVERY_REWARD
                and value.get("training_semantics")
                == dict(self.training_semantics, reward=skill_course.MECHANICAL_STOPS_REWARD)
                and old_physics == self.physical_contract
                and self.num_envs == source_envs
            )
            complete_restart = (
                transition.get("course_restart") == skill_course.COMPLETE_PRACTICE_RESTART
            )
            keep_complete_stage = (
                complete_restart
                and transition.get("force_new_cohort") is True
                and self.training_semantics.get("reward") == skill_course.LANDING_RECOVERY_REWARD
                and value.get("training_semantics") == self.training_semantics
                and old_physics == self.physical_contract
                and self.num_envs == source_envs
            )
            if (
                self.job.initialization.mode != "full"
                or transition.get("source_checkpoint_sha256") != self.job.initialization.sha256
                or not self.job.initialization.sha256
                or transition.get("source_execution_identity") != value["identity"]
                or transition.get("source_physical_contract") != value.get("physical_contract")
                or transition.get("target_physical_contract") != self.physical_contract
                or transition.get("course_evidence")
                != "fresh_physics_cohort_preserve_rng_and_counters"
                or value["version"] != TRAINING
                or value["restore"] != "fresh_reset"
                or not count_matches
                or (
                    transition.get("course_restart") == "preserve_stage_new_solver"
                    and not keep_stage
                )
                or (landing_restart and not keep_landing_stage)
                or (complete_restart and not keep_complete_stage)
                or (
                    any(c["level"] != 0 for c in value["courses"])
                    and not (
                        restart_course or keep_stage or keep_landing_stage or keep_complete_stage
                    )
                )
            ):
                raise ValueError("Explicit full-state Jump physics transition required")
            # A new run may preserve ALL learning state while changing the plant.
            # The old physical world and incomplete episodes are never resumed.
            # Do not pass a forged target identity into same-run restoration.
            write_json(
                self.output / "physics_transition.json",
                dict(**transition, target_execution_identity=self.identity, restore="fresh_reset"),
            )
            for course, prior in zip(self.courses[:source_envs], selected_courses, strict=True):
                # Preserve scheduling RNG and episode identity. Previous
                # physics never contributes to the new promotion windows.
                if keep_stage or keep_complete_stage:
                    old_course = AdaptiveCourse.restore(prior)
                    plant_changed = course.plant_id != old_course.plant_id
                    expected_config = (
                        replace(course.config, landing_complete_every=0)
                        if keep_complete_stage
                        else course.config
                    )
                    if (
                        expected_config != old_course.config
                        or course.levels != old_course.levels
                        or course.DR_id != old_course.DR_id
                        or plant_changed != keep_stage
                        or (keep_complete_stage and course.config.landing_complete_every < 2)
                        or not 0 <= old_course.level < len(course.levels)
                    ):
                        raise ValueError("Jump stage transfer cannot change course criteria")
                    course.level = old_course.level
                if keep_landing_stage:
                    cfg = asdict(course.config)
                    old_cfg = asdict(AdaptiveCourse.restore(prior).config)
                    if (
                        old_cfg.pop("takeoff_landing_every") != 0
                        or cfg.pop("takeoff_landing_every") != 2
                        or cfg != old_cfg
                        or course.plant_id != prior["plant_id"]
                        or course.DR_id != prior["DR_id"]
                        or [asdict(row) for row in course.levels] != prior["levels"]
                        or not 0 <= prior["level"] < len(course.levels)
                    ):
                        raise ValueError("Jump landing migration may only add the practice quota")
                    course.level = prior["level"]
                course.rng.bit_generator.state = copy.deepcopy(prior["rng"])
                course.serial = prior["serial"]
                course.episodes = prior["episodes"]
                course.generation = prior["generation"] + 1
                course.pending.clear()
            for course in self.courses[source_envs:]:
                # Constructor seeded these independent rows with job.seed+i.
                # They have no invented source episode history or success.
                course.generation = max(c["generation"] for c in value["courses"]) + 1
            self.requests = [None] * self.num_envs
            self.reset()
        else:
            self.load_runtime_state(value)
        self.completed = []
        self.serial = 0

    def close(self):
        if sys.exc_info()[0] is not None:
            self._app_exit_code = 1
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _exit_app(self):
        if self.app is not None:
            self.app.close(exit_code=self._app_exit_code)
            self.app = None


def make_env(job, *, measurement=None):
    return IsaacJump(job, measurement=measurement)
