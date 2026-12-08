"""Explicit recorded or sequential live cross-engine diagnostics; never a trainer."""

import copy
import math
from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json, write_npz

REQUIRED = (
    "model",
    "input_contract",
    "output_contract",
    "scene",
    "command",
    "initial_state",
    "timing",
    "V4",
    "motor_caps",
    "scoring_window_s",
)


def _scoring_window(config):
    window = config.get("scoring_window_s", ())
    if (
        len(window) != 2
        or any(not isinstance(v, int | float) or not math.isfinite(v) for v in window)
        or not 0 <= window[0] < window[1]
    ):
        raise ValueError("Explicit finite increasing scoring_window_s required")
    return window


def plan(config):
    if config.get("version") == "jump_relay_flat_sim2sim_v1":
        from .jump_relay_sim2sim import plan as relay_plan

        return relay_plan(config)
    if config.get("version") == "stair_atomic_mujoco_handoff_v1":
        from .stair_mujoco_handoff import plan as stair_plan

        return stair_plan(config)
    if config.get("version") == "stair_mujoco_capability_probe_v2":
        from .stair_matrix_probe import plan as matrix_plan

        return matrix_plan(config)
    if config.get("version") == "recovery_motion_handoff_v1":
        from .recovery_motion_handoff import plan as handoff_plan

        return handoff_plan(config)
    if config.get("version") == "sim2sim_live_protocol_v1":
        return live_plan(config)
    if config.get("version") != "sim2sim_recorded_protocol_v1":
        raise ValueError("Unknown sim2sim protocol")
    missing = [key for key in REQUIRED if key not in config]
    if missing or len(config.get("traces", ())) != 2:
        raise ValueError("Incomplete explicit sim2sim protocol: " + str(missing))
    if not isinstance(config["model"], dict) or not config["model"].get("sha256"):
        raise ValueError("Recorded protocol requires a declared model identity")
    for trace in config["traces"]:
        if not {"path", "sha256", "engine", "integration", "contact_sampling"} <= trace.keys():
            raise ValueError("Trace requires engine/integration/contact semantics")
    _scoring_window(config)
    return dict(
        operation="sim2sim",
        mode="recorded",
        protocol=config,
        writes=False,
        starts_engine=False,
        extra_simulation_steps=0,
        capability_accepted=False,
    )


def diagnose(config, output, *, model=None):
    import numpy as np

    plan(config)
    if model is None and "path" in config["model"]:
        from native_stand.learning.inference import InferenceSpec, load_model

        model = load_model(
            config["model"]["path"],
            InferenceSpec.from_record(config["model"]["inference_spec"]),
            sha256=config["model"]["sha256"],
        )
    if model is not None:
        if model.source.sha256 != config["model"]["sha256"]:
            raise ValueError("Loaded diagnostic Actor identity differs")
        model.actor.cpu()
    rows = []
    low, high = _scoring_window(config)
    for ref in config["traces"]:
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Diagnostic trace identity differs")
        with np.load(ref["path"], allow_pickle=False) as data:
            time = data["time"]
            if time.ndim != 1 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
                raise ValueError("Trace time is not finite/strictly increasing")
            mask = (time >= low) & (time < high)
            complete = bool(len(time) and time[0] <= low and time[-1] >= high)
            student_time = None
            active_time = None
            if "control_owner" in data:
                owners = data["control_owner"]
                if owners.shape != time.shape or not np.isin(owners, (0, 1, 2)).all():
                    raise ValueError("Invalid recorded control owner")
                starts, valid = data["interval_start_s"], data["transition_valid"]
                if (
                    starts.shape != time.shape
                    or valid.shape != time.shape
                    or valid.dtype != np.bool_
                    or not np.isfinite(starts).all()
                    or np.any(starts > time)
                    or np.any(starts[1:] < time[:-1] - 1e-9)
                ):
                    raise ValueError("Invalid actual diagnostic intervals")
                overlap = np.maximum(0, np.minimum(time, high) - np.maximum(starts, low))
                mask = (overlap > 0) & (owners == 0) & valid
                student_time = float(overlap[mask].sum())
                active_time = float((time - starts).sum())
                complete = math.isclose(student_time, high - low, rel_tol=0, abs_tol=1e-9)
            metrics = {}
            names = ("q", "dq", "motor", "NET", "state") + tuple(
                name for name in ("raw_action", "requested", "adopted", "command") if name in data
            )
            for name in names:
                if name not in data:
                    raise ValueError("Missing raw diagnostic signal: " + name)
                width = 13 if name == "state" else 3 if name == "command" else 6
                if data[name].shape != (len(time), width):
                    raise ValueError("Diagnostic signals require one explicit environment: " + name)
                values = data[name][mask].astype(np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite diagnostic signal")
                metrics[name] = (
                    dict(
                        mean=values.mean(0).tolist(),
                        rms=np.sqrt(np.mean(values * values, axis=0)).tolist(),
                    )
                    if len(values)
                    else None
                )
            if model is not None:
                import torch

                if "observation" not in data or "policy_mean" not in data:
                    raise ValueError(
                        "Model-bound sim2sim traces require observation and policy_mean"
                    )
                if data["observation"].shape != (len(time), model.spec.input_dim) or data[
                    "policy_mean"
                ].shape != (len(time), model.spec.output_dim):
                    raise ValueError("Model-bound trace shape differs from inference contract")
                predicted = model.mean(
                    torch.from_numpy(data["observation"][mask].astype("float32"))
                ).numpy()
                actual = data["policy_mean"][mask]
                metrics["policy_mean_replay_max_abs_error"] = (
                    float(np.max(np.abs(predicted - actual))) if len(predicted) else None
                )
            rows.append(
                dict(
                    engine=ref["engine"],
                    integration=ref["integration"],
                    contact_sampling=ref["contact_sampling"],
                    condition_index=0,
                    environment_id=0,
                    fixed_window_complete=complete,
                    actual_active_time_s=active_time,
                    observed_time_span_s=float(time[-1] - time[0]) if len(time) else 0.0,
                    student_scoring_time_s=student_time,
                    scoring_owner="Student" if student_time is not None else "UNKNOWN",
                    samples=int(mask.sum()),
                    metrics=metrics,
                    actual_conditions=ref.get("actual_conditions", "UNKNOWN"),
                    actual_physics_steps=ref.get("actual_physics_steps", "UNKNOWN"),
                    missing_signals=ref.get("missing_signals", []),
                    termination_reason=ref.get("termination_reason", "UNKNOWN"),
                    outcome=ref.get("outcome", "UNKNOWN"),
                    task_outcome=ref.get("task_outcome", "UNKNOWN"),
                )
            )
    result = dict(
        version="sim2sim_recorded_diagnostics_v1",
        protocol=config,
        protocol_sha256=json_digest(config),
        loaded_model=(
            dict(
                path=str(model.source.path),
                sha256=model.source.sha256,
                inference_spec=model.spec.record(),
            )
            if model is not None
            else dict(sha256=config["model"]["sha256"], inference_replay="UNKNOWN")
        ),
        engines=rows,
        status=(
            "COMPLETE"
            if all(
                r["fixed_window_complete"]
                and r["scoring_owner"] == "Student"
                and r["outcome"] != "ENGINEERING_ERROR"
                for r in rows
            )
            else "UNKNOWN"
        ),
        physical_equivalence_claimed=False,
        capability_accepted=False,
        extra_simulation_steps=0,
    )
    write_json(output, result)
    return result


def from_file(path, output=None, *, dry_run=False):
    config = read_json(Path(path))
    if dry_run:
        return plan(config)
    if config.get("version") == "jump_relay_flat_sim2sim_v1":
        from .jump_relay_sim2sim import run as relay_run

        return relay_run(config, output)
    if config.get("version") == "stair_atomic_mujoco_handoff_v1":
        from .stair_mujoco_handoff import run as stair_run

        return stair_run(config, output)
    if config.get("version") == "stair_mujoco_capability_probe_v2":
        from .stair_matrix_probe import run as matrix_run

        return matrix_run(config, output)
    if config.get("version") == "recovery_motion_handoff_v1":
        from .recovery_motion_handoff import run

        return run(config, output)
    return (
        run_live(config, output)
        if config.get("version") == "sim2sim_live_protocol_v1"
        else diagnose(config, output)
    )


def live_plan(config):
    if any(key not in config for key in REQUIRED) or len(config.get("backends", ())) != 2:
        raise ValueError("Live sim2sim requires complete explicit protocol and two backends")
    if type(config.get("steps")) is not int or config["steps"] < 1:
        raise ValueError("Live sim2sim requires a positive bounded policy-step budget")
    if not {"path", "sha256", "inference_spec"} <= config["model"].keys():
        raise ValueError("Live diagnostic requires a content-identified inference model")
    from native_stand.learning.inference import InferenceSpec

    spec = InferenceSpec.from_record(config["model"]["inference_spec"])
    if json_digest(spec.input_contract) != json_digest(config["input_contract"]) or json_digest(
        spec.output_contract
    ) != json_digest(config["output_contract"]):
        raise ValueError("Model inference contracts differ from diagnostic protocol")
    timing = config["timing"]
    for value in (
        timing.get("physics_ms", 0),
        timing.get("policy_ms", 0),
        config.get("max_output_bytes", 256 * 1024 * 1024),
        config.get("wall_s", 3600),
    ):
        if not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Live periods/resource bounds must be finite and positive")
    ratio = timing["policy_ms"] / timing["physics_ms"]
    if not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-9) or ratio < 1:
        raise ValueError("Policy period must contain an integer number of physical substeps")
    _scoring_window(config)
    for endpoint in config["backends"]:
        if endpoint.get("adapter") not in ("collection", "mujoco_playback"):
            raise ValueError("Unsupported diagnostic execution adapter")
        required = ("engine", "integration", "contact_sampling")
        if any(key not in endpoint for key in required):
            raise ValueError("Backend must declare integration/contact sampling")
        if endpoint["adapter"] == "collection":
            from native_stand.experiments.config import load_job_config

            from .dispatch import execution_service

            job = load_job_config(endpoint["config"])
            if job.assets.get("application_lifecycle", {}).get("owner") == "worker_atexit":
                raise ValueError(
                    "Sequential sim2sim requires synchronous engine close; worker_atexit is unsupported"
                )
            if job.runtime.envs != 1:
                raise ValueError(
                    "Explicit cross-engine protocol currently requires one environment per sequential backend"
                )
            service = execution_service(job)
            if service["service"] == "unsupported":
                raise ValueError(service["reason"])
            if service["service"] != "production_motion":
                raise ValueError(
                    "Collection diagnostic readback is implemented only for production Motion; "
                    "Recovery/Jump and generic backends are unsupported"
                )
            from .isaac.collection_diagnostic import validate_job

            validate_job(job)
        elif not {"run", "checkpoint"} <= endpoint.keys():
            raise ValueError("Playback endpoint requires explicit run/checkpoint")
        else:
            prepared = _playback_plan(endpoint, config)
            if prepared.job.task != "motion":
                raise ValueError(
                    "Recovery/Jump playback has no sim2sim diagnostic state/termination adapter"
                )
            if endpoint.get("terrain_map") or prepared.job.assets.get("terrain_scene"):
                raise ValueError("MuJoCo sim2sim supports only an explicitly bound flat scene")
    return dict(
        operation="sim2sim",
        mode="live",
        protocol=config,
        sequential_engines=True,
        requested_policy_steps_per_backend=config["steps"],
        writes=False,
        starts_engine=False,
        capability_accepted=False,
    )


def _playback_plan(endpoint, protocol):
    from .playback import plan as playback_plan

    return playback_plan(
        endpoint["run"],
        endpoint["checkpoint"],
        checkpoint_sha256=protocol["model"]["sha256"],
        path_mapping=endpoint.get("path_mapping"),
        solver_profile=endpoint.get("solver_profile", "legacy_xml_v1"),
        terrain_map=endpoint.get("terrain_map", False),
    )


class CollectionDiagnostic:
    def __init__(self, endpoint, protocol, directory):
        from native_stand.experiments.config import load_job_config

        from .collection import make_environment

        self.env = None
        try:
            job = load_job_config(endpoint["config"])
            self.env = make_environment(job)
            if not hasattr(self.env, "configure_diagnostic"):
                raise ValueError(
                    "Collection backend lacks explicit diagnostic condition/readback interface"
                )
            self.actual = self.env.configure_diagnostic(protocol)
            self.actual["asset_identity"] = dict(
                runtime_template=dict(
                    path=job.assets["runtime_template"],
                    sha256=job.assets["runtime_template_sha256"],
                ),
                output_contract_sha256=json_digest(self.env.output_contract),
                template_sha256=json_digest(self.env.template),
            )
            self.actual["signal_semantics"] = dict(
                state="native Isaac root_state_w; pre-reset snapshot, native quaternion/velocity layout",
                motor_NET="last actual motor and external NET at policy end; no extra compensation",
                sampling="policy-end samples, not 1kHz contact or oscillation certification",
            )
            initial = getattr(self.env, "_snapshot", None)
            if initial is not None:
                self.actual["actual_initial_state"] = {
                    key: value.detach().cpu().tolist() if hasattr(value, "detach") else value
                    for key, value in initial.items()
                }
            self.physics_dt = job.control.physics_dt_s
        except BaseException:
            self.close()
            raise

    def observations(self):
        return self.env.observations()["student_actor"]

    def step(self, mean):
        return self.env.step(mean)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class PlaybackDiagnostic:
    def __init__(self, endpoint, protocol, directory):
        import numpy as np

        from native_stand.learning.inference import spec_for_job

        from .playback import Controls, create_player

        self.plant = None
        self.prepared = _playback_plan(endpoint, protocol)
        prepared = self.prepared
        source, self.plant, _, _ = create_player(prepared, directory=directory)
        try:
            if prepared.job.assets.get("terrain_scene"):
                raise ValueError("MuJoCo playback has no declared rough-terrain diagnostic adapter")
            if prepared.job.task == "jump":
                raise ValueError(
                    "Jump playback trace protocol needs its own state schema; use collection adapter"
                )
            if source.sha256 != protocol["model"]["sha256"]:
                raise ValueError("Playback Actor identity differs")
            self.source = source
            self.controls = Controls(vx=protocol["command"][0], yaw=protocol["command"][1])
            self.physics_dt = prepared.job.control.physics_dt_s
            self.policy_substeps = round(prepared.job.control.policy_dt_s / self.physics_dt)
            self.actual = dict(
                input_contract=spec_for_job(prepared.job, prepared.output_contract).input_contract,
                output_contract=prepared.output_contract,
                command=[
                    self.controls.vx,
                    self.controls.yaw,
                    prepared.job.control.height_command_m,
                ],
                scene=_scene_readback(self.plant, protocol["scene"]),
                initial_state={"kind": "model_bound_reset", "seed": prepared.job.runtime.seed},
                actual_initial_state=dict(
                    root_pose_xyzw=np.concatenate(
                        (self.plant.data.qpos[:3], self.plant.data.qpos[[4, 5, 6, 3]])
                    ).tolist(),
                    root_velocity=self.plant.data.qvel[:6].tolist(),
                    q=self.plant.data.qpos[self.plant.qids].tolist(),
                    dq=self.plant.data.qvel[self.plant.vids].tolist(),
                    time_s=float(self.plant.data.time),
                ),
                asset_identity=copy.deepcopy(prepared.assets),
                actual_solver=copy.deepcopy(self.plant.solver_readback),
                actual_model=copy.deepcopy(self.plant.model_metadata),
                task_termination="UNKNOWN; playback has no task success/failure adapter",
                signal_semantics=dict(
                    state="MuJoCo root xyz, quaternion xyzw, qvel[:6] in native velocity layout",
                    motor_NET="last actual motor and NET at policy end; no extra compensation",
                    sampling="policy-end samples, not 1kHz contact or oscillation certification",
                ),
                timing=dict(
                    physics_ms=self.physics_dt * 1000,
                    PD_ms=self.plant.execution.control.pd_dt_s * 1000,
                    policy_ms=self.plant.execution.control.policy_dt_s * 1000,
                    actor_packet_ms=self.plant.execution.timing["actor_packet_nominal_ms"],
                    actor_leg_packet_ms=self.plant.execution.timing["actor_leg_packet_nominal_ms"],
                    target_ms=self.plant.execution.timing["target_nominal_ms"],
                    wheel_transport_ms=self.plant.execution.timing["wheel_transport_nominal_ms"],
                    wheel_tau_ms=self.plant.execution.timing["wheel_tau_ms"],
                ),
                V4=dict(protocol["V4"]),
                motor_caps=list(self.plant.execution.control.effort_limits_nm),
            )
            self.actual.update(
                engine="MuJoCo",
                integration=dict(
                    dt_s=float(self.plant.model.opt.timestep),
                    integrator=int(self.plant.model.opt.integrator),
                    iterations=int(self.plant.model.opt.iterations),
                    tolerance=float(self.plant.model.opt.tolerance),
                ),
                contact_sampling={
                    "kind": "policy_end_state_last_applied_motor_NET; solver contact semantics retained"
                },
            )
            if protocol["V4"].get("sha256") != prepared.assets["bindings"]["V4"]["sha256"]:
                raise ValueError("Playback V4 identity differs")
            self.np = np
        except BaseException:
            self.close()
            raise

    def observations(self):
        # Player owns its exact delayed Actor encoding and deterministic factory.
        return None

    def step(self, mean):
        p = self.plant
        before = float(p.data.time)
        failure = None
        try:
            for _ in range(self.policy_substeps):
                p.step(self.controls)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            failure = repr(exc)
        executed = round((float(p.data.time) - before) / self.physics_dt)
        record = p.records[-1] if p.records else p.last_record
        if record is None:
            error = RuntimeError("Playback failed before any diagnostic observation")
            error.actual_physics_steps = [executed]
            raise error
        state = self.np.concatenate((p.data.qpos[:3], p.data.qpos[[4, 5, 6, 3]], p.data.qvel[:6]))
        return dict(
            terminated=[False],
            truncated=[False],
            extras=dict(
                actual_physics_steps=[executed],
                failure=failure,
                control_owner=[0 if record["owner"] == "Student" else 1],
                diagnostic=dict(
                    q=p.data.qpos[p.qids][None],
                    dq=p.data.qvel[p.vids][None],
                    motor=p.execution.motor[None].copy(),
                    NET=p.execution.NET[None].copy(),
                    state=state[None],
                    command=record["command"][None].copy(),
                    requested=p.execution.requested[None].copy(),
                    adopted=p.execution.core.adopted[None].copy(),
                    previous=record["previous"][None].copy(),
                    raw_PD=p.execution.raw_PD[None].copy(),
                ),
                observation=record["observation"][None],
                policy_mean=record["raw"][None],
            ),
        )

    def close(self):
        if self.plant is not None:
            self.plant.close()
            self.plant = None


def _scene_readback(plant, declared):
    """Translate explicit flat-scene units only; never copy an unverified surface."""
    from dataclasses import asdict

    actual = asdict(plant.scene_config)
    if declared.get("version") == "flat_scene_v1":
        return actual
    frozen_plane = {
        "collider",
        "height_m",
        "normal_axis",
        "width_m",
        "length_m",
        "static_friction",
        "dynamic_friction",
        "restitution",
        "material_path",
    }
    if set(declared) == frozen_plane and (
        declared["collider"] == "plane"
        and declared["normal_axis"] == "Z"
        and declared["height_m"] == actual["ground_z_m"]
        and declared["static_friction"] == declared["dynamic_friction"] == actual["friction"]
        and declared["restitution"] == 0
    ):
        return dict(declared)
    # Frozen Isaac templates describe a plane by height and friction rather
    # than SceneConfig. Only that exact subset can share the same declaration.
    if set(declared) == {"height_m", "friction"} and declared == {
        "height_m": actual["ground_z_m"],
        "friction": actual["friction"],
    }:
        return dict(declared)
    raise ValueError("Playback actual flat scene differs from diagnostic protocol")


def make_diagnostic_session(endpoint, protocol, directory):
    cls = CollectionDiagnostic if endpoint["adapter"] == "collection" else PlaybackDiagnostic
    return cls(endpoint, protocol, directory)


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    import numpy as np

    return np.asarray(value)


def run_live(config, output):
    import numpy as np

    from native_stand.learning.inference import InferenceSpec, load_model

    config = copy.deepcopy(config)
    live_plan(config)
    import time

    output = Path(output)
    directory = output.parent / (output.stem + "_traces")
    model = load_model(
        config["model"]["path"],
        InferenceSpec.from_record(config["model"]["inference_spec"]),
        sha256=config["model"]["sha256"],
    )
    from native_stand.artifacts import source_identity

    identity = dict(
        model=dict(
            path=str(model.source.path),
            sha256=model.source.sha256,
            inference_spec=model.spec.record(),
        ),
        protocol_sha256=json_digest(config),
        source=source_identity.record(Path(__file__).resolve().parents[1]),
    )
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "identity.json", identity)
    traces = []
    for index, endpoint in enumerate(config["backends"]):
        session = None
        rows = []
        physical_steps = 0
        reason = "bounded_steps"
        outcome = "BOUNDED"
        task_outcome = "UNKNOWN"
        started = time.monotonic()
        bytes_retained = 0
        inference_device = None
        actual_conditions = None
        try:
            session = make_diagnostic_session(endpoint, config, directory / str(index))
            actual_conditions = copy.deepcopy(session.actual)
            if not math.isclose(
                session.physics_dt * 1000, config["timing"]["physics_ms"], rel_tol=0, abs_tol=1e-9
            ):
                raise ValueError("Actual physical clock differs from protocol")
            for key in ("engine", "integration", "contact_sampling"):
                if key not in session.actual or json_digest(session.actual[key]) != json_digest(
                    endpoint[key]
                ):
                    raise ValueError("Actual backend implementation differs: " + key)
            for key in REQUIRED[1:-1]:
                if key not in session.actual or json_digest(session.actual[key]) != json_digest(
                    config[key]
                ):
                    raise ValueError("Actual backend diagnostic condition differs: " + key)
            for _ in range(config["steps"]):
                obs = session.observations()
                if obs is not None:
                    if inference_device != obs.device:
                        model.actor.to(obs.device)
                        inference_device = obs.device
                    obs = obs.detach().clone()
                    mean = model.mean(obs)
                else:
                    mean = None
                result = session.step(mean)
                extra = result["extras"]
                task_outcome = extra.get("task_outcome", "UNKNOWN")
                durations = _array(extra["actual_physics_steps"])
                if (
                    durations.shape != (1,)
                    or not np.isfinite(durations).all()
                    or durations[0] < 0
                    or durations[0] != int(durations[0])
                ):
                    raise ValueError("Diagnostic requires one real environment and actual substeps")
                interval_start = physical_steps * session.physics_dt
                physical_steps += int(durations[0])
                if not durations[0]:
                    raise ValueError("Diagnostic backend returned no physical interval")
                owner = _array(extra.get("control_owner"))
                if owner.shape != (1,) or not np.isin(owner, (0, 1, 2)).all():
                    raise ValueError("Diagnostic backend omitted/invalid actual control owner")
                expected_substeps = round(
                    config["timing"]["policy_ms"] / config["timing"]["physics_ms"]
                )
                short = durations[0] != expected_substeps
                ended = _array(result["terminated"])
                timeout = _array(result["truncated"])
                if (
                    ended.shape != (1,)
                    or timeout.shape != (1,)
                    or not np.isin(ended, (False, True)).all()
                    or not np.isin(timeout, (False, True)).all()
                ):
                    raise ValueError("Diagnostic done flags require one actual environment")
                ended, timeout = bool(ended[0]), bool(timeout[0])
                diagnostic = extra["diagnostic"]
                row = dict(
                    time=physical_steps * session.physics_dt,
                    interval_start_s=interval_start,
                    actual_physics_steps=int(durations[0]),
                    control_owner=int(owner[0]),
                    transition_valid=bool(not short and not extra.get("failure")),
                    terminated=ended,
                    truncated=timeout,
                )
                for key in ("q", "dq", "motor", "NET", "state", "adopted", "command"):
                    value = _array(diagnostic[key])
                    width = 13 if key == "state" else 3 if key == "command" else 6
                    if value.shape != (1, width) or not np.isfinite(value).all():
                        raise ValueError("Invalid actual diagnostic signal: " + key)
                    row[key] = value[0].copy()
                for key in ("requested", "previous", "PD_q_dq", "raw_PD"):
                    if key in diagnostic:
                        value = _array(diagnostic[key])
                        if value.ndim != 2 or value.shape[0] != 1 or not np.isfinite(value).all():
                            raise ValueError("Invalid actual diagnostic signal: " + key)
                        row[key] = value[0].copy()
                actual_obs = extra.get("observation", obs)
                actual_mean = extra.get("policy_mean", mean)
                for key, value in (("observation", actual_obs), ("policy_mean", actual_mean)):
                    value = _array(value)
                    width = model.spec.input_dim if key == "observation" else model.spec.output_dim
                    if value.shape != (1, width) or not np.isfinite(value).all():
                        raise ValueError("Invalid actual inference signal: " + key)
                    row[key] = value[0].copy()
                row["raw_action"] = (
                    row["policy_mean"].copy()
                    if owner[0] == 0
                    else np.full(model.spec.output_dim, np.nan, dtype=np.float32)
                )
                rows.append(row)
                bytes_retained += sum(
                    value.nbytes for value in row.values() if hasattr(value, "nbytes")
                )
                if extra.get("failure") or ended or timeout or short:
                    reason = (
                        extra.get("failure")
                        or extra.get("termination_reason")
                        or (
                            "terminated"
                            if ended
                            else "truncated"
                            if timeout
                            else "short_step_fault"
                        )
                    )
                    outcome = "ENGINEERING_ERROR" if extra.get("failure") or short else "TASK_ENDED"
                    break
                if bytes_retained >= config.get("max_output_bytes", 256 * 1024 * 1024):
                    reason, outcome = "output_limit", "RESOURCE_LIMIT"
                    break
                if time.monotonic() - started >= config.get("wall_s", 3600):
                    reason, outcome = "wall_limit", "RESOURCE_LIMIT"
                    break
            closing, session = session, None
            closing.close()
        except BaseException as failure:
            receipt = getattr(failure, "actual_physics_steps", None)
            if receipt is not None:
                receipt = np.asarray(receipt)
                if (
                    receipt.shape == (1,)
                    and np.isfinite(receipt).all()
                    and receipt[0] >= 0
                    and receipt[0] == int(receipt[0])
                ):
                    physical_steps += int(receipt[0])
                else:
                    failure.add_note("Invalid physical-step fault receipt; consumption UNKNOWN")
            partial = None
            if rows:
                partial_path = directory / f"backend_{index}_partial.npz"
                write_npz(
                    partial_path,
                    {key: np.stack([row[key] for row in rows]) for key in rows[0]},
                )
                partial = dict(path=str(partial_path.resolve()), sha256=file_sha256(partial_path))
            write_json(
                directory / f"backend_{index}_failure.json",
                dict(
                    error=repr(failure),
                    actual_physics_steps=physical_steps,
                    actual_active_time_s=physical_steps * config["timing"]["physics_ms"] / 1000,
                    fault_substeps=receipt.tolist() if receipt is not None else "UNKNOWN",
                    fault_state="UNKNOWN",
                    samples=len(rows),
                    partial_trace=partial,
                    actual_conditions=actual_conditions,
                    identity=identity,
                    outcome="ENGINEERING_ERROR",
                ),
            )
            if session is not None:
                try:
                    session.close()
                except BaseException as closing:
                    failure.add_note("Diagnostic cleanup failed: " + repr(closing))
                session = None
            raise
        finally:
            if session is not None:
                session.close()
        if not rows:
            raise ValueError("Diagnostic backend produced no actual samples")
        path = directory / f"backend_{index}.npz"
        write_npz(path, {key: np.stack([row[key] for row in rows]) for key in rows[0]})
        trace = dict(
            path=str(path.resolve()),
            sha256=file_sha256(path),
            engine=endpoint["engine"],
            integration=endpoint["integration"],
            contact_sampling=endpoint["contact_sampling"],
            termination_reason=reason,
            outcome=outcome,
            task_outcome=task_outcome,
            actual_physics_steps=physical_steps,
            actual_conditions=actual_conditions,
            missing_signals=[
                key for key in ("requested", "previous", "raw_PD") if key not in rows[0]
            ],
            raw_action_semantics="actual Student mean only; non-Student raw is UNKNOWN (NaN)",
        )
        traces.append(trace)
        write_json(
            directory / "collection.json", dict(traces=traces, completed_backends=len(traces))
        )
    recorded = {**config, "version": "sim2sim_recorded_protocol_v1", "traces": traces}
    result = diagnose(recorded, output, model=model)
    result.update(
        mode="live",
        protocol_sha256=identity["protocol_sha256"],
        execution_identity=identity,
        extra_simulation_steps=sum(t["actual_physics_steps"] for t in traces),
        sequential_engines=True,
    )
    write_json(output, result)
    return result
