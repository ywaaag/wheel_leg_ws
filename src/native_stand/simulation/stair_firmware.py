"""Build and drive the SHA-bound host Stair controller without a simulator."""

import ctypes as C
import re
import shutil
import subprocess
from pathlib import Path

from native_stand.artifacts.io import file_sha256, read_json, write_json_new
from native_stand.tasks.stair.firmware_relay import FIRMWARE

ROOT_FILES = (
    "application/chassis/rl_stair.c",
    "application/chassis/rl_stair.h",
    "application/chassis/rl_control.c",
    "application/chassis/rl_control.h",
    "application/chassis/rl_motion31.c",
    "application/chassis/rl_motion31.h",
    "application/chassis/rl_policy_core.c",
    "application/chassis/rl_policy_core.h",
    "application/chassis/rl_shadow.h",
    "application/balance/legalgorithm.c",
    "application/balance/leg_const.hpp",
    "application/balance/vel_meas.c",
    "application/balance/vel_meas.h",
    "application/chassis/chassis.c",
)
BRIDGE = Path(__file__).with_name("stair_firmware_bridge.c")
DEVICE = Path(__file__).with_name("stair_firmware_device.cu")
U, F, P = C.c_uint32, C.c_float, C.c_void_p
MOTION_ACTOR, STAIR_ACTOR = 0, 1
MOTION_OWNER, STAIR_OWNER, INHIBITED = 1, 2, 3
DRIVER_FEEDBACK, V4_MOTOR_PROXY = 0, 1


class Feedback(C.Structure):
    _fields_ = [
        ("tick", U),
        ("sequence", U),
        ("imu_tick", U),
        ("imu_sequence", U),
        ("feedback_ticks", U * 6),
        ("feedback_mask", U),
        ("link_fresh", U),
        ("feedback_ready", U),
        ("driving", U),
        ("motion_ready", U),
        ("torque_source", U),
        ("pitch", F),
        ("roll", F),
        ("yaw", F),
        ("gyro", F * 3),
        ("quaternion", F * 4),
        ("specific_force", F * 3),
        ("q", F * 4),
        ("dq", F * 6),
        ("torque_nm", F * 6),
        ("command", F * 3),
    ]


class Input(C.Structure):
    _fields_ = [
        (name, U)
        for name in ("sequence", "tick", "epoch", "actor", "previous_source", "previous_sequence")
    ] + [("observation", F * 31)]


class Readback(C.Structure):
    _fields_ = [
        (name, U)
        for name in (
            "phase",
            "fault",
            "owner",
            "request",
            "epoch",
            "adopted_sequence",
            "adopted_now",
            "impact_tick",
            "stair_tick",
            "ready_tick",
            "return_tick",
            "loaded_ms",
            "support_suspended",
            "can_enter",
            "anchored",
            "control_fault",
            "expedited",
            "blend_remaining",
        )
    ] + [
        ("target", F * 6),
        ("pd_limited_nm", F * 6),
        ("load_estimate", F * 2),
        ("tread_estimate", F * 2),
        ("adopted_height_m", F),
        ("wheel_to_root_m", F * 2),
        ("vx_estimate", F),
        ("accel_up", F),
        ("accel_forward", F),
    ]


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Pinned Stair firmware adapter input differs: " + old.splitlines()[0])
    return source.replace(old, new)


def _simulation_sources(locked):
    # Preserve deployed velocity arithmetic. Move only the state storage into
    # the C row, and stub the unused leg acceleration's DWT time source.
    vel = locked["application/balance/vel_meas.c"].decode()
    speed = _replace_once(
        vel,
        "float WorldXSpeedKF(float dt,",
        '#include "stair_speed_state.h"\n'
        "float stair_world_x_speed(StairSpeedState *state, float dt,",
    )
    speed = _replace_once(
        speed,
        "    static uint8_t inited = 0;\n"
        "    static float x[2]; /* [v, a] */\n"
        "    static float P[2][2];",
        "    float *x = state->x;\n    float (*P)[2] = state->p;",
    )
    speed = _replace_once(speed, "if (!inited)", "if (!state->inited)")
    speed = _replace_once(speed, "inited  = 1;", "state->inited = 1;")
    leg = locked["application/balance/legalgorithm.c"].decode("utf-8-sig")
    start, end = leg.index("\nvoid spd("), leg.index("\nLEGInstance *FK_Result_init")
    leg = _replace_once(leg[start:end], "void spd(", "void stair_leg_speed(")
    leg = _replace_once(leg, "    static uint32_t cnt;\n    static float dt;", "")
    leg = _replace_once(leg, "dt = DWT_GetDeltaT(&cnt);", "const float dt = .005f;")
    shim = "#include <math.h>\n#define arm_cos_f32 cosf\n#define arm_sin_f32 sinf\n"
    return {
        "stair_speed_state.c": speed,
        "stair_speed_state.h": (
            "#pragma once\n#include <stdint.h>\n"
            "typedef struct { uint8_t inited; float x[2], p[2][2]; } StairSpeedState;\n"
        ),
        "stair_leg_speed.c": '#include "arm_math.h"\n' + leg,
        "arm_math.h": shim,
    }


def build(repo, output, *, compiler="cc", firmware_commit=FIRMWARE):
    """Read the exact Git blobs; the firmware checkout and sources stay unchanged."""
    repo, out = Path(repo).resolve(strict=True), Path(output).resolve()
    if out.is_relative_to(repo):
        raise ValueError("Build the Stair host bridge outside the firmware repository")
    cc = shutil.which(compiler)
    if cc is None:
        raise RuntimeError("No host compiler for the Stair firmware")
    if not re.fullmatch(r"[0-9a-f]{40}", firmware_commit):
        raise ValueError("Stair firmware requires a full Git commit SHA")
    if firmware_commit != FIRMWARE:
        subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", FIRMWARE, firmware_commit],
            check=True,
            timeout=10,
        )
        changed = (
            subprocess.check_output(
                ["git", "-C", str(repo), "diff", "--name-only", "-z", FIRMWARE, firmware_commit],
                timeout=10,
            )
            .decode()
            .split("\0")
        )
        if set(filter(None, changed)) - set(ROOT_FILES[:2]):
            raise ValueError("Calibration commit changes more than Stair handoff C/H")
    locked = {
        path: subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{firmware_commit}:{path}"], timeout=10
        )
        for path in ROOT_FILES
    }
    out.mkdir(parents=True, exist_ok=False)
    for rel, value in locked.items():
        file = out / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as f:
            f.write(value)
    generated = _simulation_sources(locked)
    for name, source in generated.items():
        (out / name).write_text(source)
    paths = [
        out / f
        for f in locked
        if f.endswith(".c") and Path(f).name not in ("chassis.c", "vel_meas.c")
    ] + [out / name for name in generated if name.endswith(".c")]
    library = out / "stair_firmware.so"
    command = [
        cc,
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-shared",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-DRL_KINEMATICS_HOST",
        "-I" + str(out),
        "-I" + str(out / "application/chassis"),
        "-I" + str(out / "application/balance"),
        str(BRIDGE),
        *map(str, paths),
        "-lm",
        "-o",
        str(library),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    (out / "compiler.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Stair firmware host compile failed: " + result.stderr[-2500:])
    receipt = {
        "firmware_commit": firmware_commit,
        "files": {p: file_sha256(out / p) for p in locked},
        "generated": {p: file_sha256(out / p) for p in generated},
        "bridge_sha256": file_sha256(BRIDGE),
        "library_sha256": file_sha256(library),
        "compiler": cc,
        "compiler_sha256": file_sha256(cc),
        "flags": command[1:],
        "reference_only": True,
        "feedback": "caller_supplied_IMU_encoder_and_driver_telemetry_or_explicit_V4_motor_proxy",
        "speed_estimate": "pinned_WorldXSpeedKF_per_row_and_five_link_velocity; no_root_velocity_input",
    }
    write_json_new(out / "receipt.json", receipt)
    return library


def build_cuda(
    repo, output, *, arch, compiler="nvcc", host_compiler=None, firmware_commit=FIRMWARE
):
    """Compile the same C bodies as device functions; no CUDA launch or probe."""
    nvcc = shutil.which(compiler)
    if nvcc is None or not re.fullmatch(r"sm_[0-9]+", arch):
        raise ValueError("Stair device build requires nvcc and an explicit CUDA architecture")
    out = Path(output).resolve()
    host = build(repo, out / "host", firmware_commit=firmware_commit)
    receipt = read_json(host.with_name("receipt.json"))
    device = out / "device"
    device.mkdir(exist_ok=False)
    c_function = re.compile(
        r"^(?P<storage>static (?:inline )?)?"
        r"(?P<signature>(?:int|unsigned|void|float|uint(?:8|16|32)_t|RLControlDecision) [A-Za-z_]\w*\()",
        re.M,
    )
    generated = {
        Path(name).name: host.parent / name
        for name in (*receipt["files"], *receipt["generated"])
        if Path(name).name not in ("chassis.c", "vel_meas.c")
    }
    generated["bridge.c"] = BRIDGE
    generated[DEVICE.name] = DEVICE
    for name, source in generated.items():
        code = source.read_text(encoding="utf-8-sig")
        if name.endswith((".c", ".h")):
            code = c_function.sub(r"\g<storage>__device__ \g<signature>", code)
        (device / name).write_text(code)
    library = device / "stair_firmware_device.so"
    command = [
        nvcc,
        "--std=c++20",
        "-shared",
        "-Xcompiler=-fPIC",
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-O2",
        f"-arch={arch}",
        "-DRL_KINEMATICS_HOST",
        f"-I{device}",
        *(["-ccbin", str(host_compiler)] if host_compiler else []),
        str(device / DEVICE.name),
        "-o",
        str(library),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    (device / "compiler.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Stair firmware CUDA compile failed: " + result.stderr[-3500:])
    lib = C.CDLL(str(library))
    lib.stair_device_size.argtypes, lib.stair_device_size.restype = [U], C.c_size_t
    expected = Controller(host, 1)
    sizes = [lib.stair_device_size(i) for i in range(4)]
    if sizes != [expected.lib.stair_bridge_size(i) for i in range(4)]:
        raise ValueError("Stair host and CUDA build ABI differs")
    write_json_new(
        device / "receipt.json",
        {
            "firmware_commit": firmware_commit,
            "host_receipt_sha256": file_sha256(host.with_name("receipt.json")),
            "bridge_sha256": file_sha256(BRIDGE),
            "kernel_sha256": file_sha256(DEVICE),
            "generated": {name: file_sha256(device / name) for name in generated},
            "compiler_sha256": file_sha256(nvcc),
            "host_compiler_sha256": file_sha256(host_compiler) if host_compiler else None,
            "flags": command[1:],
            "abi_sizes": sizes,
            "library_sha256": file_sha256(library),
            "device_executed": False,
        },
    )
    return library


class Controller:
    """Distinct firmware state per row, even when other rows reset."""

    def __init__(self, library, n):
        if type(n) is not int or not 1 <= n <= 4096:
            raise ValueError("Invalid Stair firmware host batch")
        self.lib = lib = C.CDLL(str(Path(library).resolve(strict=True)))
        lib.stair_bridge_size.argtypes, lib.stair_bridge_size.restype = [U], C.c_size_t
        lib.stair_bridge_reset.argtypes = [P, U, U, U, F, C.POINTER(F)]
        lib.stair_bridge_reset.restype = None
        lib.stair_bridge_pd.argtypes = [P, U, C.POINTER(Feedback), C.POINTER(Readback)]
        lib.stair_bridge_observation.argtypes = [P, U, C.POINTER(Feedback), C.POINTER(Input)]
        lib.stair_bridge_publish.argtypes = [P, U, C.POINTER(Input), U, C.POINTER(F), C.POINTER(F)]
        lib.stair_bridge_pd.restype = lib.stair_bridge_observation.restype = (
            lib.stair_bridge_publish.restype
        ) = C.c_int
        if tuple(lib.stair_bridge_size(i) for i in range(1, 4)) != tuple(
            C.sizeof(t) for t in (Feedback, Input, Readback)
        ):
            raise ValueError("Stair firmware host ABI size differs")
        size = lib.stair_bridge_size(0)
        if not size or size % C.sizeof(U):
            raise ValueError("Stair firmware row size or alignment differs")
        self.rows, self.n = (U * (size // C.sizeof(U) * n))(), n

    def _row(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return i

    def reset(self, i, *, tick, sequence, height, adopted):
        self.lib.stair_bridge_reset(
            self.rows, self._row(i), tick, sequence, height, (F * 6)(*adopted)
        )

    def pd(self, i, feedback):
        out = Readback()
        if self.lib.stair_bridge_pd(self.rows, self._row(i), C.byref(feedback), C.byref(out)):
            raise ValueError("Invalid Stair firmware PD feedback")
        return out

    def observation(self, i, *, aged=None):
        out = Input()
        if self.lib.stair_bridge_observation(
            self.rows, self._row(i), C.byref(aged) if aged is not None else None, C.byref(out)
        ):
            raise ValueError("No valid Stair firmware observation")
        return out

    def publish(self, i, obs, *, output_tick, mean, stair_physical=None):
        if self.lib.stair_bridge_publish(
            self.rows,
            self._row(i),
            C.byref(obs),
            output_tick,
            (F * 6)(*mean),
            (F * 6)(*stair_physical) if stair_physical is not None else None,
        ):
            raise ValueError("Invalid Stair firmware policy output")
