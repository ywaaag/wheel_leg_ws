"""CPU export and trajectory replay for the 115D timed Jump handoff."""

import ctypes as C
from pathlib import Path

import numpy as np
import torch

from native_stand.artifacts.c_actor import tanh_mean_source
from native_stand.artifacts.io import file_sha256, read_json, write_npz
from native_stand.learning.inference import InferenceSpec, load_model
from native_stand.tasks.jump import relay, relay_history
from native_stand.tasks.jump.relay_supervision import inference_spec
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import encode_task

from . import control_core

PROFILE = "jump_relay_history5_host_v1"
SEQUENCE = "jump_relay_history5_sequence_v1"
SOURCE = Path(__file__).with_name("jump_relay_control_source")
MOTION_ACTION = "motion_multiheight020_support_center_050_80_v1"
U, F, P = C.c_uint32, C.c_float, C.c_void_p


# Same ABI as rl_jump_relay.h; no native simulator or firmware device handles.
class Sample(C.Structure):
    _fields_ = [
        ("gyro", F * 3),
        ("gravity", F * 3),
        ("q", F * 4),
        ("dq", F * 6),
        ("adopted", F * 6),
        ("command", F * 3),
        ("adopted_valid", U),
    ]


class State(C.Structure):
    _fields_ = [
        *(
            (name, U)
            for name in (
                "abi",
                "jump_ms",
                "last_tick",
                "phase_tick",
                "next",
                "count",
                "last_key",
                "phase",
            )
        ),
        ("history", (F * 22) * 5),
        ("anchor", F * 6),
    ]


class Slot(C.Structure):
    _fields_ = [
        ("tick_ms", U),
        ("owner", U),
        ("jump_elapsed_ms", U),
        ("blend_numerator_ms", U),
        ("forward_command", F),
        ("motion_observation", F * 31),
        ("jump_observation", F * 115),
    ]


def export_execution(job, spec):
    """Validate the declared history contract, never select the adapter by width."""
    jump_ms = job.assets["jump_relay"]["jump_ms"]
    if (
        job.task != "jump"
        or job.action.version != relay_history.ACTION
        or (job.action.order, job.action.leg_scale_rad, job.action.wheel_scale_rad_s)
        != (relay.CHANNELS, 1.5, 80.0)
        or (job.control.policy_dt_s, job.control.height_command_m) != (0.01, relay.HEIGHT)
        or job.assets["jump_relay"]["version"] != relay.EXECUTION
        or vars(job.observation)
        != dict(
            frame_dim=22,
            actor_dim=115,
            critic_dim=sum(width for _, width in relay.critic_fields(job)),
            leg_input_scale_rad=1.5,
            wheel_input_scale_rad_s=100.0,
        )
        or (spec.kind, spec.input_dim, spec.output_dim) != ("tanh", 115, 6)
        or spec != inference_spec(job)
        or type(jump_ms) is not int
        or not 550 <= jump_ms <= relay.TEACHER_MAX_JUMP_MS
        or jump_ms % relay.POLICY_MS
        or (relay.height_course(job) and jump_ms not in relay.HEIGHT_WINDOWS_MS)
        or (relay.whole_height(job) and jump_ms != 850)
        or not all(spec.output_contract[k] for k in ("motion_actor_sha256", "motion_export_sha256"))
    ):
        raise ValueError("Jump host export needs the exact five-frame timed relay contract")
    return dict(
        version=PROFILE,
        jump_ms=jump_ms,
        policy_ms=relay.POLICY_MS,
        blend_ms=relay.BLEND_MS,
        host_only=True,
        hardware_output=False,
        target_kind="request_before_transport_and_adoption",
        actuation="external; no PD, motor, C contact FSM, or V4 queue in this module",
        **(
            {"onnx_profile": "mcu_fp32_batch1_v1"}
            if relay.whole_height(job) and spec.hidden_dims in relay_history.MCU_HIDDEN_DIMS
            else {}
        ),
    )


def dependencies(job):
    more = [
        dict(path=str(SOURCE / name), sha256=file_sha256(SOURCE / name), role="relay_C_source")
        for name in ("rl_jump_relay.c", "rl_jump_relay.h")
    ]
    manifest = control_core.verify_source()
    more.append(
        dict(
            path=str(control_core.SOURCE / "manifest.json"),
            sha256=file_sha256(control_core.SOURCE / "manifest.json"),
            role="C_manifest",
        )
    )
    more.extend(
        dict(path=str(control_core.SOURCE / name), sha256=sha, role="C_source")
        for name, sha in manifest["files"].items()
    )
    more.extend(
        dict(**job.assets["jump_bindings"][key], role=key)
        for key in ("motion_actor", "motion_export")
    )
    return more


def sequence_reference(golden):
    seq = None if golden is None else golden.get("relay_sequence")
    if (
        not isinstance(seq, dict)
        or set(seq) != {"version", "path", "sha256", "episodes"}
        or seq["version"] != SEQUENCE
        or not isinstance(seq["episodes"], list)
        or not 1 <= len(seq["episodes"]) <= 128
        or any(type(x) is not int or x < 0 for x in seq["episodes"])
        or len(set(seq["episodes"])) != len(seq["episodes"])
    ):
        raise ValueError(
            "Jump export --golden must bind a five-frame replay sequence and episode IDs"
        )
    if file_sha256(seq["path"]) != seq["sha256"]:
        raise ValueError("Jump relay replay sequence SHA differs")
    return seq


def _motion_model(directory, deps, spec):
    roles = {ref["role"]: ref for ref in deps if ref["role"] in ("motion_export", "motion_actor")}
    if set(roles) != {"motion_export", "motion_actor"}:
        raise ValueError("Frozen Motion050 Actor and export manifest are required")
    pt, export = roles["motion_actor"], roles["motion_export"]
    if (pt["sha256"], export["sha256"]) != (
        spec.output_contract["motion_actor_sha256"],
        spec.output_contract["motion_export_sha256"],
    ):
        raise ValueError("Jump host package Motion binding differs")
    manifest = read_json(directory / export["package_path"])
    motion = InferenceSpec.from_record(manifest["inference_spec"])
    if (
        manifest["files"]["actor.pt"] != pt["sha256"]
        or (motion.kind, motion.input_dim, motion.output_dim) != ("tanh", 31, 6)
        or motion.input_contract["version"] != "multiskill_mcu_v2"
        or motion.output_contract["action_version"] != MOTION_ACTION
        or motion.output_contract["input_leg_q_and_previous_scale_rad"] != 1.5
        or motion.output_contract["input_wheel_previous_scale_rad_s"] != 100.0
    ):
        raise ValueError("Jump host package needs its validated Motion050/80 contract")
    return load_model(directory / pt["package_path"], motion, sha256=pt["sha256"])


def _write_dispatch(path, motion_config, jump_ms):
    def vector(values):
        return ",".join(float(value).hex() for value in values)

    c = motion_config
    nodes = ",".join("{" + vector(row) + "}" for row in c.offsets[: c.node_count])
    path.write_text(
        '#include "jump_relay_policy.h"\n'
        "static const RLPolicyDecodeConfig motion = {"
        ".abi=RL_POLICY_CORE_ABI,.center_kind=RL_POLICY_CENTER_TABLE_WIDE,"
        f".leg_scale=.5f,.wheel_scale=80.f,.node_count={c.node_count}u,"
        f".geometry={{{vector(c.geometry)}}},"
        f".height_min={c.height_min.hex()},.height_max={c.height_max.hex()},"
        f".heights={{{vector(c.heights[: c.node_count])}}},.offsets={{{nodes}}}"
        "};\n"
        f"int RLJumpRelayConfiguredInit(RLJumpRelayState *s) {{return RLJumpRelayInit(s,{jump_ms}u);}}\n"
        "int RLJumpRelayEvaluate(const RLJumpRelayState *s,const RLJumpRelaySlot *slot,float *mean,float *requested)"
        "{if(!slot)return -1;"
        "int rc = slot->owner==RL_JUMP_RELAY_JUMP ? RLJumpRelayJumpMean(slot->jump_observation,mean)"
        ": RLJumpRelayMotionMean(slot->motion_observation,mean);"
        "return rc ? rc : RLJumpRelayResolve(s,slot,&motion,mean,requested);}\n"
    )
    path.with_suffix(".h").write_text(
        '#ifndef JUMP_RELAY_POLICY_H\n#define JUMP_RELAY_POLICY_H\n#include "rl_jump_relay.h"\n'
        "int RLJumpRelayConfiguredInit(RLJumpRelayState *s);\n"
        "int RLJumpRelayMotionMean(const float *obs,float *mean);\n"
        "int RLJumpRelayJumpMean(const float *obs,float *mean);\n"
        "int RLJumpRelayEvaluate(const RLJumpRelayState *s,const RLJumpRelaySlot *slot,float *mean,float *requested);\n"
        "#endif\n"
    )


class HostRelay:
    def __init__(self, path):
        lib = C.CDLL(str(path))
        lib.RLJumpRelayConfiguredInit.argtypes = [C.POINTER(State)]
        lib.RLJumpRelayObserve.argtypes = [
            C.POINTER(State),
            U,
            U,
            C.POINTER(Sample),
            C.POINTER(Slot),
        ]
        lib.RLJumpRelayEvaluate.argtypes = [C.POINTER(State), C.POINTER(Slot), P, P]
        lib.RLJumpRelayJumpMean.argtypes = [P, P]
        for name in (
            "RLJumpRelayConfiguredInit",
            "RLJumpRelayObserve",
            "RLJumpRelayEvaluate",
            "RLJumpRelayJumpMean",
        ):
            getattr(lib, name).restype = C.c_int
        self.lib = lib

    def state(self):
        state = State()
        if self.lib.RLJumpRelayConfiguredInit(C.byref(state)):
            raise ValueError("C Jump relay could not initialize")
        return state

    def evaluate(self, state, slot):
        mean, requested = np.empty((2, 6), dtype=np.float32)
        if self.lib.RLJumpRelayEvaluate(
            C.byref(state), C.byref(slot), mean.ctypes.data, requested.ctypes.data
        ):
            raise ValueError("C Jump relay rejected the selected slot")
        return mean.copy(), requested.copy()

    def means(self, inputs):
        means = np.empty((len(inputs), 6), np.float32)
        for x, y in zip(np.ascontiguousarray(inputs, dtype=np.float32), means, strict=True):
            if self.lib.RLJumpRelayJumpMean(x.ctypes.data, y.ctypes.data):
                raise ValueError("C Jump Actor rejected a numeric golden input")
        return means


def _sample(frame, command, adopted=None):
    s = Sample()
    s.gyro[:] = frame[:3] * 4.0
    s.gravity[:] = frame[3:6]
    s.q[:] = frame[6:10] * 1.5
    s.dq[:] = frame[10:16] / 0.05
    s.adopted[:] = _adopted(frame) if adopted is None else adopted
    s.command[:] = command
    s.adopted_valid = 1
    return s


def _adopted(frame):
    return frame[..., [16, 17, 20, 18, 19, 21]] * np.array([1.5, 1.5, 100] * 2, np.float32)


def _replay(host, seq, model, motion, decoder, jump_ms, directory):
    steps = jump_ms // relay.POLICY_MS
    with np.load(seq["path"], allow_pickle=False) as data:
        x, end = data["observations"], data["return_adopted"]
        if x.ndim != 3 or x.shape[0] != steps or x.shape[-1] != 115 or end.shape != (x.shape[1], 6):
            raise ValueError(
                "Jump replay has the wrong timing, observation or actual-adoption layout"
            )
        x = np.ascontiguousarray(x[:, seq["episodes"]], dtype=np.float32)
        end = np.ascontiguousarray(end[seq["episodes"]], dtype=np.float32)
    n = x.shape[1]
    times = np.arange(steps, dtype=np.float32) * np.float32(0.01)
    if not np.isfinite(x).all() or not np.isfinite(end).all():
        raise ValueError("Jump replay fields must be finite")
    np.testing.assert_array_equal(x[1:, :, :88], x[:-1, :, 22:110])
    np.testing.assert_allclose(
        x[:, :, 113], np.broadcast_to(times[:, None], (steps, n)), atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(x[:, :, 114], x[:, :, 113] * (1000 / jump_ms), atol=1e-6, rtol=0)
    np.testing.assert_allclose(x[:, :, 112], 2 * relay.HEIGHT, atol=1e-6, rtol=0)
    cmds = np.broadcast_to(
        x[0, :, 110:113] * np.array([4.0, 4.0, 0.5], dtype=np.float32), (steps + 8, n, 3)
    ).copy()
    cmds[4 : 4 + steps] = x[:, :, 110:113] * np.array([4.0, 4.0, 0.5], dtype=np.float32)
    frames = np.concatenate(
        (
            x[0, :, :88].reshape(n, 4, 22).transpose(1, 0, 2),
            x[:, :, 88:110],
            np.repeat(x[-1:, :, 88:110], 4, axis=0),
        )
    )
    adopted = _adopted(frames)
    adopted[-4:] = end
    frames[-4:, :, 16:20] = end[:, [0, 1, 3, 4]] / 1.5
    frames[-4:, :, 20:22] = end[:, [2, 5]] / 100.0

    with torch.inference_mode():
        xb = torch.from_numpy(x)
        mean_jump = model.mean(xb.flatten(0, 1)).reshape(steps, n, 6)
        cmd = torch.from_numpy(cmds)
        fr = torch.from_numpy(frames)
        motion_obs = torch.cat((fr, encode_task(cmd)), -1)
        motion_rows = torch.cat((motion_obs[:4], motion_obs[-4:]), 0)
        m = motion.mean(motion_rows.flatten(0, 1)).reshape(8, n, 6)
        center = decoder.center.centers(cmd[4, :, 2])
        scale, caps = relay.jump_action_bounds(center)
        jump_center = relay.jump_reference(center.repeat(steps, 1), cmd[4:-4, :, 0].flatten())
        target_jump = relay.jump_target(mean_jump.reshape(-1, 6), jump_center, scale, caps).reshape(
            steps, n, 6
        )
        h = cmd[4, :, 2].repeat(8)
        mt = decoder.decode(m.flatten(0, 1), h)["requested_target"].reshape(8, n, 6)
        for i in range(3):
            target_jump[i] = relay.blend_target(
                torch.from_numpy(adopted[4]), target_jump[i], i * 10
            )
            mt[4 + i] = relay.blend_target(torch.from_numpy(end), mt[4 + i], i * 10)
        expected = torch.cat((mt[:4], target_jump, mt[-4:])).numpy()
        expected_mean = torch.cat((m[:4], mean_jump, m[-4:])).numpy()

    owner = np.zeros(len(frames), dtype=np.uint32)
    owner[4:-4] = 1
    ticks = np.arange(len(frames), dtype=np.uint32) * relay.POLICY_MS
    c_mean, c_target = np.empty_like(expected_mean), np.empty_like(expected)
    obs_error = 0.0
    for r in range(n):
        s = host.state()
        for t, tick in enumerate(ticks):
            slot = Slot()
            sample = _sample(frames[t, r], cmds[t, r], adopted[t, r])
            if host.lib.RLJumpRelayObserve(
                C.byref(s), int(tick), int(t >= 4), C.byref(sample), C.byref(slot)
            ):
                raise ValueError("C Jump relay rejected an archived policy tick")
            elapsed = t - 4 if owner[t] else t - (steps + 4) if t >= steps + 4 else 3
            if (slot.owner, slot.jump_elapsed_ms, slot.blend_numerator_ms) != (
                owner[t],
                elapsed * 10 if owner[t] else 0,
                min(30, 10 * (elapsed + 1)),
            ):
                raise ValueError("C Jump relay changed owner, elapsed time, or blend schedule")
            obs = np.ctypeslib.as_array(
                slot.jump_observation if owner[t] else slot.motion_observation
            )
            obs_ref = x[t - 4, r] if owner[t] else motion_obs[t, r].numpy()
            obs_error = max(obs_error, float(np.abs(obs - obs_ref).max()))
            np.testing.assert_allclose(obs, obs_ref, atol=1e-6, rtol=1e-6)
            before = bytes(s)
            c_mean[t, r], c_target[t, r] = host.evaluate(s, slot)
            if bytes(s) != before:
                raise ValueError("C Jump shadow inference mutated history or adoption")
    np.testing.assert_allclose(c_mean, expected_mean, atol=2e-5, rtol=1e-5)
    error = np.abs(c_target - expected)
    np.testing.assert_allclose(
        c_target[..., [0, 1, 3, 4]], expected[..., [0, 1, 3, 4]], atol=5e-5, rtol=1e-5
    )
    np.testing.assert_allclose(c_target[..., [2, 5]], expected[..., [2, 5]], atol=2e-3, rtol=1e-5)
    write_npz(
        directory / "relay_host_golden.npz",
        dict(
            motion_frames=frames,
            jump_observations=x,
            actual_previous_target=adopted,
            commands=cmds,
            owner=owner,
            tick_ms=ticks,
            key_down=(ticks >= 40),
            expected_mean=expected_mean,
            expected_requested=expected,
            C_mean=c_mean,
            C_requested=c_target,
        ),
    )
    return dict(
        episodes=n,
        jump_ticks=n * steps,
        motion_prefix_ticks=4 * n,
        return_fixture_ticks=4 * n,
        observation_max_abs=obs_error,
        mean_max_abs=float(np.abs(c_mean - expected_mean).max()),
        leg_request_max_abs_rad=float(error[..., [0, 1, 3, 4]].max()),
        wheel_request_max_abs_rad_s=float(error[..., [2, 5]].max()),
        return_scope="recorded adopted anchor with repeated last sensed frame; not measured return dynamics",
    )


def build_host(directory, model, execution, copied, inputs, expected, seq):
    motion = _motion_model(directory, copied, model.spec)
    decoder = ActionDecoder.from_contract(motion.spec.output_contract)
    config = control_core.decoder_configuration(motion.spec.output_contract)
    path = directory / "relay_source"
    jump_c, motion_c = path / "jump_actor.c", path / "motion_actor.c"
    jump_c.write_text(tanh_mean_source(model.actor, input_dim=115, symbol="RLJumpRelayJumpMean"))
    motion_c.write_text(
        tanh_mean_source(motion.actor, input_dim=31, symbol="RLJumpRelayMotionMean")
    )
    dispatch = path / "jump_relay_policy.c"
    _write_dispatch(dispatch, config, execution["jump_ms"])
    build = control_core.build(
        directory / "control.so",
        source=directory / "control_core_source",
        additional_sources=(path / "rl_jump_relay.c", jump_c, motion_c, dispatch),
    )
    host = HostRelay(build["path"])
    actual = host.means(inputs)
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
    if execution.get("onnx_profile") == "mcu_fp32_batch1_v1":
        write_npz(
            directory / "relay_network_golden.npz",
            dict(inputs=inputs, torch_outputs=expected, C_outputs=actual),
        )
    checks = _replay(host, seq, model, motion, decoder, execution["jump_ms"], directory)
    return dict(build, path="control.so", source="control_core_source"), dict(
        **checks,
        version=PROFILE,
        network_golden_max_abs=float(np.abs(actual - expected).max()),
        state_bytes=C.sizeof(State),
        jump_network_weight_bytes=4 * sum(p.numel() for p in model.actor.mlp.parameters()),
        hardware="OFF",
        ARM="NOT_RUN",
        sim2sim="NOT_RUN",
    )
