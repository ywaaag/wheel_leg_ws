"""Real-state PT/ONNX/C decoder/PD checks on an exported Motion050 candidate."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import numpy as np

from native_stand.artifacts.deployment import control_binding, verify_package
from native_stand.artifacts.io import file_sha256, read_json, write_json, write_npz


def configuration_header(contract, control):
    from .control_core import decoder_configuration

    config = decoder_configuration(contract)

    def values(xs):
        return "{" + ", ".join(format(float(x), ".17g") for x in xs) + "}"

    return (
        '#ifndef MOTION050_CANDIDATE_CONFIG_H\n#define MOTION050_CANDIDATE_CONFIG_H\n#include "rl_policy_core.h"\n'
        "/* Original 050 center, one decoder. Hardware uses latest valid feedback/targets. */\n"
        "static const RLPolicyDecodeConfig Motion050DecoderConfig = {\n"
        f" .abi={config.abi}u, .center_kind={config.center_kind}u, .node_count={config.node_count}u,\n"
        f" .leg_scale={config.leg_scale:.17g}, .wheel_scale={config.wheel_scale:.17g},\n"
        f" .geometry={values(config.geometry)}, .height_min={config.height_min:.17g}, .height_max={config.height_max:.17g},\n"
        f" .offset={values(config.offset)}, .heights={values(list(config.heights)[:config.node_count])},\n"
        " .offsets={"
        + ", ".join(values(config.offsets[i]) for i in range(config.node_count))
        + '},\n};\n'
        f'static const float Motion050PdGains[3]={values([control[k] for k in ("leg_kp", "leg_kd", "wheel_kv")])};\n'
        f'static const float Motion050MotorCapsNm[6]={values(control["effort_limits_nm"])};\n#endif\n'
    )


def export_motion_review(package, output, rows, config):
    """Atomic review artifact; source package/template/checkpoint remain untouched."""
    import ctypes
    import subprocess

    import onnx
    import torch
    from onnx.reference import ReferenceEvaluator

    from native_stand.artifacts.c_actor import tanh_mean_source
    from native_stand.artifacts.c_weights import weight_blob, write_template
    from native_stand.learning.inference import InferenceSpec, load_model
    from native_stand.tasks.motion.action_contract import ActionDecoder

    from .control_core import ControlCore

    package, output = Path(package), Path(output)
    manifest = verify_package(package)
    dependencies = dict(
        package_manifest=file_sha256(package / "manifest.json"),
        config=config,
        traces=[
            dict(path=r["student"]["trace"], sha256=r["student"]["trace_sha256"]) for r in rows
        ],
    )
    if output.exists():
        receipt = read_json(output / "report.json")
        if receipt["dependencies"] != dependencies:
            raise ValueError("Existing golden artifact belongs to another candidate/data set")
        for name, digest in receipt["files"].items():
            if file_sha256(output / name) != digest:
                raise ValueError("Golden member SHA differs")
        return dict(path=str(output), report_sha256=file_sha256(output / "report.json"))
    temporary = output.with_name("." + output.name + ".building-" + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    spec = InferenceSpec.from_record(manifest["inference_spec"])
    if (spec.input_dim, spec.hidden_dims, spec.output_dim) != (31, (256, 128, 64), 6):
        raise ValueError("Motion256 C export requires 31/256/128/64/6")
    model = load_model(package / "actor.pt", spec, sha256=manifest["files"]["actor.pt"])
    blob = weight_blob(model.actor, [31, 256, 128, 64, 6])
    template = config["C_template"]
    if file_sha256(template["path"]) != template["sha256"]:
        raise ValueError("C template SHA differs")
    write_template(template["path"], temporary / "tjb_network_data_params.c", blob)
    (temporary / "weights.bin").write_bytes(blob)
    graph = onnx.load(str(package / "actor.onnx"))
    for value in (graph.graph.input[0], graph.graph.output[0]):
        value.type.tensor_type.shape.dim[0].ClearField("dim_param")
        value.type.tensor_type.shape.dim[0].dim_value = 1
    keep = []
    for node in graph.graph.node:
        if node.op_type == "Constant":
            if (
                len(node.output) != 1
                or len(node.attribute) != 1
                or node.attribute[0].type != onnx.AttributeProto.TENSOR
            ):
                raise ValueError("Unsupported ONNX weight constant")
            tensor = onnx.TensorProto()
            tensor.CopyFrom(node.attribute[0].t)
            tensor.name = node.output[0]
            graph.graph.initializer.append(tensor)
        else:
            keep.append(node)
    del graph.graph.node[:]
    graph.graph.node.extend(keep)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(temporary / "actor_single.onnx"))
    evaluator = ReferenceEvaluator(graph)
    decoder = ActionDecoder.from_contract(spec.output_contract)
    core = ControlCore(control_binding(package), spec.output_contract)
    control = manifest["execution"]["control"]
    caps = np.asarray(control["effort_limits_nm"], np.float32)
    gains = [control[k] for k in ("leg_kp", "leg_kd", "wheel_kv")]
    (temporary / "motion050_candidate_config.h").write_text(
        configuration_header(spec.output_contract, control)
    )
    actor_source = temporary / "motion050_actor_host.c"
    actor_source.write_text(
        tanh_mean_source(model.actor, input_dim=31, symbol="Motion050GoldenMean")
    )
    wrapper = temporary / "decode_wrapper.c"
    wrapper.write_text(
        '#include "motion050_candidate_config.h"\n'
        "int Motion050GoldenMean(const float *, float *);\n"
        "int Motion050GoldenDecode(const float *m, float h, float *t) "
        "{ return RLPolicyDecode(&Motion050DecoderConfig,m,h,t); }\n"
        "int Motion050GoldenInfer(const float *x, float *m, float *t) { "
        "int r=Motion050GoldenMean(x,m); return r ? r : Motion050GoldenDecode(m,x[24]*.5f,t); }\n"
    )
    source = package / "control_source"
    library = temporary / "decode_host.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-O2",
            str(wrapper),
            str(actor_source),
            str(source / "rl_policy_core.c"),
            str(source / "rl_motion31.c"),
            "-I" + str(source),
            "-I" + str(temporary),
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
    )
    compiled = ctypes.CDLL(str(library))
    compiled.Motion050GoldenDecode.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
    compiled.Motion050GoldenInfer.argtypes = [ctypes.c_void_p] * 3
    flat = np.frombuffer(blob, dtype="<f4")
    golden = []
    errors = dict.fromkeys(
        (
            "ONNX",
            "C_blob",
            "C_inference",
            "C_end_to_end_leg",
            "C_end_to_end_wheel",
            "decode",
            "PD",
            "limited_PD",
            "encode",
            "header",
            "previous",
        ),
        0.0,
    )
    previous_samples = 0
    for row in rows:
        trace = row["student"]["trace"]
        if file_sha256(trace) != row["student"]["trace_sha256"]:
            raise ValueError("Real-state golden trace SHA differs")
        with np.load(trace, allow_pickle=False) as data:
            indices = np.flatnonzero(data["policy_sample"])
            indices = indices[
                np.linspace(
                    0, len(indices) - 1, min(len(indices), config["golden_per_scenario"]), dtype=int
                )
            ]
            for index in indices:
                x = data["observation"][index][None].astype(np.float32)
                mean = model.mean(torch.from_numpy(x)).numpy()
                actual = evaluator.run(None, {"observation": x})[0]
                cpu, offset = x.copy(), 0
                for layer, (nin, nout) in enumerate(
                    zip([31, 256, 128, 64], [256, 128, 64, 6], strict=True)
                ):
                    w = flat[offset : offset + nin * nout].reshape(nout, nin)
                    offset += nin * nout
                    b = flat[offset : offset + nout]
                    offset += nout
                    cpu = cpu @ w.T + b
                    cpu = np.where(cpu < 0, np.expm1(cpu), cpu) if layer < 3 else np.tanh(cpu)
                height = float(x[0, 24] * 0.5)
                py = decoder.decode(torch.from_numpy(mean), torch.tensor([height]))[
                    "requested_target"
                ][0].numpy()
                c = core.decode(mean[0], height)
                header_target = np.empty(6, np.float32)
                c_mean, c_target = np.empty(6, np.float32), np.empty(6, np.float32)
                if compiled.Motion050GoldenInfer(
                    x.ctypes.data, c_mean.ctypes.data, c_target.ctypes.data
                ):
                    raise ValueError("Compiled Motion Actor rejected real state")
                if (
                    compiled.Motion050GoldenDecode(
                        mean.ctypes.data, height, header_target.ctypes.data
                    )
                    != 0
                ):
                    raise ValueError("Compiled decoder configuration rejected real state")
                q, dq = data["q"][index, [0, 1, 3, 4]], data["dq"][index]
                raw, limited = core.pd(q, dq, target=c, gains=gains, caps=caps)
                expected = np.empty(6, np.float32)
                expected[[0, 1, 3, 4]] = (
                    gains[0] * (py[[0, 1, 3, 4]] - q) - gains[1] * dq[[0, 1, 3, 4]]
                )
                expected[[2, 5]] = gains[2] * (py[[2, 5]] - dq[[2, 5]])
                core.adopted = np.r_[
                    x[0, 16:18] * 1.5, x[0, 20] * 100, x[0, 18:20] * 1.5, x[0, 21] * 100
                ].astype(np.float32)
                previous_error = 0.0
                if "previous" in data and "adopted" in data:
                    adopted = np.ascontiguousarray(data["previous"][index], dtype=np.float32)
                    if index > 0:
                        np.testing.assert_array_equal(adopted, data["adopted"][index - 1])
                    previous_error = float(np.max(abs(adopted - core.adopted)))
                    if core.lib.RLPolicyAdopt(adopted.ctypes.data, core.adopted.ctypes.data):
                        raise ValueError("C cache rejected an actually adopted target")
                    previous_samples += 1
                encoded = core.encode(
                    x[0, :3] * 4,
                    x[0, 3:6],
                    x[0, 6:10] * 1.5,
                    x[0, 10:16] * 20,
                    x[0, 22:25] * [4, 4, 0.5],
                )
                values = dict(
                    ONNX=np.max(abs(mean - actual)),
                    C_blob=np.max(abs(mean - cpu)),
                    C_inference=np.max(abs(mean[0] - c_mean)),
                    C_end_to_end_leg=np.max(abs(py[[0, 1, 3, 4]] - c_target[[0, 1, 3, 4]])),
                    C_end_to_end_wheel=np.max(abs(py[[2, 5]] - c_target[[2, 5]])),
                    decode=np.max(abs(py - c)),
                    PD=np.max(abs(raw - expected)),
                    limited_PD=np.max(abs(limited - np.clip(expected, -caps, caps))),
                    encode=np.max(abs(encoded - x[0])),
                    header=np.max(abs(c - header_target)),
                    previous=previous_error,
                )
                for key, value in values.items():
                    errors[key] = max(errors[key], float(value))
                golden.append(
                    dict(
                        input=x[0],
                        mean=mean[0],
                        ONNX=actual[0],
                        blob=cpu[0],
                        C_mean=c_mean,
                        physical=py,
                        C_physical=c,
                        C_end_to_end=c_target,
                        feedback_q=q,
                        feedback_dq=dq,
                        C_PD=raw,
                        C_limited=limited,
                        previous=core.adopted.copy(),
                    )
                )
    if not golden or any(
        errors[k] > limit
        for k, limit in dict(
            ONNX=1e-5,
            C_blob=1e-5,
            C_inference=1e-5,
            C_end_to_end_leg=5e-5,
            C_end_to_end_wheel=1e-3,
            decode=2e-6,
            PD=1e-4,
            limited_PD=1e-4,
            encode=2e-6,
            header=2e-6,
            previous=1e-5,
        ).items()
    ):
        raise ValueError("Real-state numerical parity failed: " + str(errors))
    write_npz(
        temporary / "real_state_golden.npz",
        {k: np.asarray([row[k] for row in golden]) for k in golden[0]},
    )
    report = dict(
        dependencies=dependencies,
        samples=len(golden),
        trajectory_previous_samples=previous_samples,
        C_inference="compiled portable ELU/Tanh host reference; X-CUBE-AI runtime not executed",
        input_shape=[1, 31],
        max_abs_errors=errors,
        weight_bytes=len(blob),
        weight_blob_sha256=hashlib.sha256(blob).hexdigest(),
        serialization="affine output-major W then bias, little-endian FP32; compatible with bound existing converter layout",
        converter_executed=False,
        firmware_modified=False,
        ARM="NOT_RUN",
        hardware="NOT_RUN",
        files={p.name: file_sha256(p) for p in temporary.iterdir() if p.is_file()},
    )
    write_json(temporary / "report.json", report)
    os.rename(temporary, output)
    return dict(path=str(output), report_sha256=file_sha256(output / "report.json"))
