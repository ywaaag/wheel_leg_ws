"""Internal capture helper. The record CLI executes it with the run's frozen imports."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import native_stand
from native_stand.artifacts.io import file_sha256, read_json, write_json_new, write_npz
from native_stand.artifacts.runtime_paths import RuntimePaths, execution_job
from native_stand.experiments.config import job_from_record
from native_stand.learning.inference import load_model, spec_for_job
from native_stand.learning.ppo.performance import Measurement
from native_stand.simulation.jump_backend import make_env, preflight
from native_stand.simulation.jump_isaac_scene import tensor
from native_stand.simulation.recovery_isaac.backend import require_idle_gpu


class PoseMeasurement(Measurement):
    """Observe the production physics substep before any terminal row is reset."""

    def __init__(self):
        super().__init__(False, "cuda:0")
        self.observe = None

    @contextmanager
    def section(self, name, **kwargs):
        with super().section(name, **kwargs):
            yield
        if name == "jump_PhysX_step" and self.observe is not None:
            self.observe()


def _sample_links(env):
    robot = env.scene.robot.data
    measured = env.scene.measured()
    return dict(
        body_position_m=tensor(robot.body_link_pos_w)[0],
        body_quaternion_xyzw=tensor(robot.body_link_quat_w)[0],
        clearance_m=measured["clearance"][0],
        normal_N=measured["normal"][0],
        C_phase=env.execution.gpu.field("phase")[0],
        **(
            dict(
                guide_clearance_m=measured["guide_clearance"][0],
                guide_contact=measured["guide_contact"][0],
                leg_length_m=measured["length"][0],
                leg_swing_rad=measured["swing"][0],
                actual_motor_Nm=env.motor[0],
            )
            if "guide_clearance" in measured
            else {}
        ),
    )


def _rollout(env, actor, measurement, rule):
    env.courses[0].level = rule["course_level"]
    observation = env.reset()
    request = dict(env.requests[0])
    if request["level"] != rule["course_level"] or request["kind"] != "ground_active_jump":
        raise ValueError("Playback lesson differs from the specified course level")
    origin = env.scene.scene.env_origins[0].cpu().numpy()
    tick_start = env.scene.actual_ticks
    bound = rule["physics_ticks_max"]
    pose = {
        name: value.new_empty((bound + 1, *value.shape))
        for name, value in _sample_links(env).items()
    }
    seen = -1

    def observe():
        nonlocal seen
        tick = env.scene.actual_ticks - tick_start
        if tick != seen + 1 or tick > bound:
            raise ValueError("Actual replay physics ticks exceeded or skipped the capture bound")
        for name, value in _sample_links(env).items():
            pose[name][tick].copy_(value)
        seen = tick

    observe()
    actor.to(observation["student_actor"].device)
    seed = rule["sample_seed"]
    generator = None if seed is None else torch.Generator(device=env.device).manual_seed(seed)
    terminal_tick, terminal = None, None
    measurement.observe = observe
    try:
        for _ in range(rule["policy_steps_max"]):
            raw = actor.mean(observation["student_actor"])
            if generator is not None:
                raw = raw + actor.log_std.exp() * torch.randn(
                    raw.shape, device=raw.device, dtype=raw.dtype, generator=generator
                )
            before = seen
            result = env.step(raw)
            if bool(result["dones"][0]):
                terminal = env.completed[-1]
                terminal_tick = before + result["extras"]["episode_physics_steps"][0]
                if terminal["request"] != request or not before < terminal_tick <= seen:
                    raise ValueError("The terminal episode does not match the physical replay")
                break
            observation = result["observations"]
    finally:
        measurement.observe = None
    end = seen if terminal_tick is None else terminal_tick
    if end < 1:
        raise ValueError("No completed physical frame to record")
    ticks = np.arange(0, end + 1, 10)
    if ticks[-1] != end:
        ticks = np.append(ticks, end)
    arrays = {key: values[: end + 1].cpu().numpy()[ticks] for key, values in pose.items()}
    arrays["body_position_m"] -= origin
    arrays.update(ticks=ticks, body_names=np.asarray(env.scene.robot.body_names, dtype=str))
    return arrays, dict(
        request=request,
        terminal=terminal,
        terminal_tick=terminal_tick,
        last_pose_tick=end,
        actual_physics_ticks=seen,
        recorded_frames=len(ticks),
    )


def capture(req):
    rule = read_json(req)
    directory = req.parent
    spec = rule["run_record"]
    if file_sha256(spec["path"]) != spec["sha256"]:
        raise ValueError("Playback source run changed before capture")
    config = read_json(spec["path"])["config"]
    release = config["assets"]["source_release"]
    if (
        release != rule["source_release"]
        or file_sha256(release["path"]) != release["sha256"]
        or not Path(native_stand.__file__).resolve().is_relative_to(Path(release["path"]).parent)
        or not 1 <= rule["policy_steps_max"] <= 600
        or rule["physics_ticks_max"] != 10 * rule["policy_steps_max"]
    ):
        raise ValueError("Invalid published-source or bounded playback identity")
    config["assets"] = dict(config["assets"])
    if rule["path_mapping"] is not None:
        config["assets"]["path_mapping"] = rule["path_mapping"]
    base = execution_job(job_from_record(config))
    resources = base.assets["jump_isaac"]
    policy = dict(
        mode="shared_authorized",
        authorization=dict(path=str(req), sha256=file_sha256(req)),
        storage_path=str(directory),
        minimum_disk_free_bytes=4 * 1024**3,
        minimum_free_MiB=10240,
        bounded_physical_io_only=True,
    )
    job = replace(
        base,
        runtime=replace(base.runtime, envs=1),
        limits=replace(base.limits, formal_updates=0, smoke_updates=0, sample_limit=None),
        assets=dict(base.assets, jump_isaac=dict(resources, resource_policy=policy)),
    )
    preflight(job)
    checkpoint = rule["checkpoint"]
    loaded = load_model(
        checkpoint["path"],
        spec_for_job(job, job.assets["jump_contract_data"]),
        sha256=checkpoint["sha256"],
    )
    payload = loaded.source.payload
    paths = RuntimePaths.from_assets(job.assets)
    source_run = payload.get("run_identity")
    if not source_run or Path(paths.resolve(source_run)).resolve() != Path(rule["run"]).resolve():
        raise ValueError("Playback checkpoint does not belong to the specified run")
    if (
        not payload.get("optimizer")
        or not payload.get("execution_state")
        or not torch.allclose(
            loaded.actor.log_std.detach().exp(), payload["std"], rtol=2e-6, atol=0
        )
    ):
        raise ValueError("Playback needs the full Jump state with the original exploration units")
    if not 0 <= rule["course_level"] < len(job.assets["jump_course"]["levels"]):
        raise ValueError("Playback level is outside the checkpoint curriculum")
    resource = require_idle_gpu(resources["gpu_uuid"], policy, allow_bounded_diagnostic_owner=True)
    model_update = payload["counters"]["updates"]
    actor = loaded.actor
    del loaded, payload
    measurement = PoseMeasurement()
    env = make_env(job, output=directory / "execution", measurement=measurement)
    try:
        with torch.inference_mode():
            arrays, evidence = _rollout(env, actor, measurement, rule)
        traces = write_npz(directory / "trace.npz", arrays)
        write_json_new(
            directory / "capture.json",
            dict(
                **evidence,
                version="wheel_leg_pose_capture_v1",
                task="jump",
                original_usd=job.assets["jump_bindings"]["asset"],
                trace_sha256=file_sha256(traces),
                pose_quaternion_order="xyzw",
                physics_dt_s=job.control.physics_dt_s,
                policy_dt_s=job.control.policy_dt_s,
                source_run=rule["run"],
                source_release=release,
                checkpoint=checkpoint,
                checkpoint_update=model_update,
                actor_mode=rule["actor_mode"],
                sample_seed=rule["sample_seed"],
                gpu=resource,
                backend=env.scene.collision_readback["physics_execution"],
                envs=1,
                PPO_updates=0,
                physical_solver=env.scene.collision_readback["closed_chain_solver"],
            ),
        )
    finally:
        env.close()
