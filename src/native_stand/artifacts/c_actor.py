"""Portable ELU/Tanh Actor C export using the existing physical decoder ABI."""

from pathlib import Path


def tanh_mean_source(actor, *, input_dim, symbol):
    """Emit the shared float32 Linear/ELU/Tanh six-channel inference function."""
    import numpy as np
    import torch

    layers = list(actor.mlp)
    if (
        not layers
        or len(layers) % 2 != 1
        or any(
            not isinstance(m, torch.nn.Linear if i % 2 == 0 else torch.nn.ELU)
            or isinstance(m, torch.nn.ELU)
            and m.alpha != 1.0
            for i, m in enumerate(layers)
        )
    ):
        raise ValueError("C Actor export requires explicit Linear/ELU layers")
    linear = [m for m in layers if isinstance(m, torch.nn.Linear)]
    if len(linear) != len([m for m in layers if isinstance(m, torch.nn.ELU)]) + 1:
        raise ValueError("C Actor requires ELU between every Linear layer")
    if linear[0].in_features != input_dim or linear[-1].out_features != 6:
        raise ValueError("C Actor input width or six-output contract differs")
    width = max(max(m.in_features, m.out_features) for m in linear)

    def constant(name, values):
        flat = np.asarray(values, np.float32).reshape(-1)
        if not np.isfinite(flat).all():
            raise ValueError("Nonfinite C Actor weights")
        # Hex floating literals reproduce every saved float32 weight exactly.
        values = ",".join(float(v).hex() + "f" for v in flat)
        return f"static const float {name}[{len(flat)}] = {{{values}}};\n"

    code = "#include <math.h>\n"
    for i, m in enumerate(linear):
        code += constant(f"w{i}", m.weight.detach().cpu().numpy())
        code += constant(f"b{i}", m.bias.detach().cpu().numpy())
    code += f"int {symbol}(const float *input,float *mean) {{\nfloat a[{width}],b[{width}];\n"
    code += "if(!input || !mean)return -1;\n"
    code += f"for(int j=0;j<{input_dim};j++){{if(!isfinite(input[j]))return -1;a[j]=input[j];}}\n"
    for i, m in enumerate(linear):
        n, k = m.in_features, m.out_features
        code += (
            f"for(int j=0;j<{k};j++){{float s=b{i}[j];for(int k=0;k<{n};k++)s+=w{i}[j*{n}+k]*a[k];"
        )
        code += "b[j]=tanhf(s);}" if i == len(linear) - 1 else "b[j]=s>=0?s:expm1f(s); }"
        code += f"\nfor(int j=0;j<{k};j++)a[j]=b[j];\n"
    code += "for(int j=0;j<6;j++){if(!isfinite(a[j]))return -2;mean[j]=a[j];}return 0;}\n"
    return code


def export_recovery_actor(actor, directory, inputs, expected, *, core_source=None):
    return export_cubic_actor(
        actor, actor.contract, directory, inputs, expected, core_source=core_source
    )


def export_cubic_actor(actor, contract, directory, inputs, expected, *, core_source=None):
    import ctypes
    import time

    import numpy as np
    import torch

    from native_stand.simulation.control_core import build

    directory = Path(directory)
    linear = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)]
    stair = contract.get("action_version") == "stair_atomic_physical025_v1"
    prefix = "StairActor" if stair else "RecoveryActor"
    stem = "stair_actor" if stair else "recovery_actor"
    height_bounds = ".25,.height_max=.25" if stair else ".30,.height_max=.40"
    if stair:
        from .c_weights import weight_blob

        dimensions = [linear[0].in_features, *(layer.out_features for layer in linear)]
        (directory / "stair_actor_weights.f32").write_bytes(weight_blob(actor, dimensions))

    code = tanh_mean_source(actor, input_dim=31, symbol=f"{prefix}Mean")
    code += '#include "rl_policy_core.h"\n' + f'#include "{stem}.h"\n'
    width = max(max(m.in_features, m.out_features) for m in linear)

    def vector(values):
        return ",".join(format(float(x), ".17g") for x in values)

    code += (
        "static const RLPolicyDecodeConfig config = {"
        ".abi=RL_POLICY_CORE_ABI,.center_kind=RL_POLICY_RECOVERY_CUBIC,"
        f".leg_scale=.15f,.wheel_scale=100.f,.height_min={height_bounds},"
        f".offset={{{vector(contract['center_rad'])}}},"
        f".leg_lower={{{vector(contract['leg_lower_rad'])}}},"
        f".leg_upper={{{vector(contract['leg_upper_rad'])}}}" + "};\n"
    )
    code += (
        f"int {prefix}Physical(const float *input,float *mean,float *physical){{"
        f"int r={prefix}Mean(input,mean);if(r)return r;"
        "return RLPolicyDecode(&config,mean,input[24]*.5f,physical);}\n"
    )
    header = """#ifndef RECOVERY_ACTOR_H
#define RECOVERY_ACTOR_H
/* Same normalized31D observation; actual adopted previous; CAD/model order.
 * Mean returns Tanh6; Physical calls the cubic decoder exactly ONCE.
 * Caller retains queues, actual adoption, PD/V4 and motor/NET routing. */
int RecoveryActorMean(const float *input, float *mean);
int RecoveryActorPhysical(const float *input, float *mean, float *physical);
#endif
"""
    if stair:
        header = header.replace("RECOVERY_ACTOR_H", "STAIR_ACTOR_H").replace(
            "RecoveryActor", prefix
        )
    (directory / f"{stem}.c").write_text(code)
    (directory / f"{stem}.h").write_text(header)
    library = directory / f"{stem}_host.so"
    build(
        library,
        additional_sources=(directory / f"{stem}.c",),
        **({"source": core_source} if core_source is not None else {}),
    )
    lib = ctypes.CDLL(str(library))
    array = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    run = getattr(lib, f"{prefix}Physical")
    run.argtypes = [array, array, array]
    run.restype = ctypes.c_int
    x = np.ascontiguousarray(inputs, np.float32)
    means, physical = [], []
    for row in x:
        mean = np.empty(6, np.float32)
        target = np.empty(6, np.float32)
        if run(row, mean, target):
            raise ValueError("C Actor rejected real golden observation")
        means.append(mean)
        physical.append(target)
    with torch.inference_mode():
        expected_mean = actor.mlp(torch.from_numpy(x)).tanh().numpy()
    means, physical = np.stack(means), np.stack(physical)
    np.testing.assert_allclose(means, expected_mean, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        physical[:, [0, 1, 3, 4]], expected[:, [0, 1, 3, 4]], atol=5e-5, rtol=1e-5
    )
    np.testing.assert_allclose(physical[:, [2, 5]], expected[:, [2, 5]], atol=1e-3, rtol=1e-5)
    np.savez_compressed(directory / "golden_C.npz", inputs=x, mean=means, outputs=physical)
    row = x[0]
    mean = np.empty(6, np.float32)
    target = np.empty(6, np.float32)
    for _ in range(100):
        run(row, mean, target)
    durations = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        run(row, mean, target)
        durations.append(time.perf_counter_ns() - start)
    return dict(
        version="Stair_ELU_Tanh_C99_v1" if stair else "Recovery_ELU_Tanh_C99_v1",
        decoder="shared RLPolicyDecode exactly once",
        mean_max_abs_error=float(abs(means - expected_mean).max()),
        leg_max_abs_error_rad=float(
            abs(physical[:, [0, 1, 3, 4]] - expected[:, [0, 1, 3, 4]]).max()
        ),
        wheel_max_abs_error_rad_s=float(abs(physical[:, [2, 5]] - expected[:, [2, 5]]).max()),
        network_weight_bytes=sum((m.weight.numel() + m.bias.numel()) * 4 for m in linear),
        scratch_array_bytes=2 * width * 4,
        host_call_median_us=float(np.median(durations) / 1000),
        host_call_p95_us=float(np.percentile(durations, 95) / 1000),
        timing_scope="local CPU C call including ctypes; not MCU latency/stack/Flash certification",
        ARM="NOT_RUN",
        hardware="OFF",
    )
