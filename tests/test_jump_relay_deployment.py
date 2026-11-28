"""Public host-only export replays a timed two-Actor handoff through the real C ABI."""

import ctypes as C
import shutil
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_jump_relay_history import history_job
from test_jump_relay_supervision import supervision_job

from native_stand.artifacts.deployment import control_binding, verify_package
from native_stand.artifacts.io import file_sha256, read_json, write_json, write_npz
from native_stand.cli import main
from native_stand.learning.inference import InferenceSpec, build_actor
from native_stand.simulation import control_core
from native_stand.simulation.jump_relay_deployment import PROFILE, SEQUENCE, HostRelay, Sample, Slot
from native_stand.tasks.jump import relay, relay_history
from native_stand.tasks.jump.relay_supervision import inference_spec
from native_stand.tasks.motion.encoding import encode_frame, encode_task

FROZEN_TEST_SCOPE = "PORTABLE"


def ref(path):
    return dict(path=str(path), sha256=file_sha256(path))


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("jump-relay-host")
    motion_job, _ = supervision_job(tmp)
    teacher = motion_job.supervision.teachers[0]
    motion = InferenceSpec.from_record(teacher.inference)
    motion = replace(
        motion,
        output_contract={
            **motion.output_contract,
            "input_leg_q_and_previous_scale_rad": 1.5,
            "input_wheel_previous_scale_rad_s": 100.0,
        },
    )
    motion_actor = build_actor(motion)
    pt = tmp / "motion_050.pt"
    torch.save(dict(actor=motion_actor.state_dict(), inference_spec=motion.record()), pt)
    manifest = write_json(
        tmp / "motion_050.json",
        dict(inference_spec=motion.record(), files={"actor.pt": file_sha256(pt)}),
    )
    base = history_job()
    job = replace(
        base,
        model=replace(base.model, actor_hidden_dims=(256, 128, 64)),
        assets={
            **base.assets,
            "jump_bindings": {"motion_actor": ref(pt), "motion_export": ref(manifest)},
        },
    )
    spec = inference_spec(job)
    actor = build_actor(spec)
    checkpoint = tmp / "actor.pt"
    torch.save(dict(actor=actor.state_dict(), output_contract=spec.output_contract), checkpoint)
    run = tmp / "run"
    write_json(run / "run.json", dict(config=job.as_run_record()))

    rng = torch.Generator().manual_seed(544)
    n, steps = 2, 70
    command = torch.tensor([[0.0, 0.0, 0.34], [2.0, 0.2, 0.34]])
    cmd = encode_task(command)[:, :3]
    gravity = torch.tensor([[0.0, -1.0, 0.0]]).expand(n, -1)
    ring = relay_history.History(torch.zeros(n))
    x = []
    for t in range(steps + 4):
        gyro = torch.rand(n, 3, generator=rng) * 3
        q = torch.rand(n, 6, generator=rng) - 0.5
        dq = 4 * torch.rand(n, 6, generator=rng) - 2
        adopted = q + 0.1 + t * 0.001
        frame = encode_frame(
            gyro,
            gravity,
            q,
            dq,
            adopted[:, [0, 1, 3, 4]],
            adopted[:, [2, 5]] * 40,
            torch.zeros_like(q),
        )
        ring.push(frame, 10 * t)
        if t >= 4:
            x.append(ring.observation(cmd, 10 * (t - 4), 700))
    seq = torch.stack(x).numpy()
    return_adopted = np.array(
        [[0.20, -0.36, 28.0, -0.29, -0.17, -14.0], [0.23, -0.52, -36.0, -0.14, -0.33, -19.0]],
        np.float32,
    )
    trace = write_npz(
        tmp / "sequence.npz",
        dict(states=seq.reshape(-1, 115), observations=seq, return_adopted=return_adopted),
    )
    golden = write_json(
        tmp / "golden.json",
        dict(
            **ref(trace),
            indices=[0, 1, 50, 139],
            relay_sequence=dict(**ref(trace), version=SEQUENCE, episodes=[0, 1]),
        ),
    )
    output = tmp / "export"
    argv = [
        "export",
        "--run",
        str(run),
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(output),
        "--golden",
        str(golden),
    ]
    return argv, output, trace, motion.output_contract


@pytest.fixture(scope="module")
def bundle(inputs):
    argv, output, trace, motion_contract = inputs
    assert main(argv + ["--dry-run"]) == 0
    assert not output.exists()
    assert main(argv + ["--onnx"]) == 0
    return output, trace, motion_contract


def test_cli_packs_distinct_c_contract_and_golden_for_the_small_student(bundle, tmp_path):
    output, trace, _ = bundle
    moved = tmp_path / "relocated"
    shutil.copytree(output, moved)
    manifest = verify_package(moved)
    assert manifest["execution"]["C_core"] == PROFILE
    assert manifest["execution"]["jump_relay"]["host_only"] is True
    assert manifest["checks"]["ARM"] == "NOT_RUN"
    assert manifest["checks"]["ONNX_reference"] is True
    c = manifest["checks"]["C_jump_relay"]
    assert c["jump_ticks"] == 140 and c["return_fixture_ticks"] == 8
    assert c["jump_network_weight_bytes"] == 284952
    with pytest.raises(ValueError, match="policy-core"):
        control_binding(moved)
    with (
        np.load(trace, allow_pickle=False) as source,
        np.load(moved / "relay_host_golden.npz", allow_pickle=False) as proof,
    ):
        np.testing.assert_array_equal(proof["owner"], np.r_[np.zeros(4), np.ones(70), np.zeros(4)])
        np.testing.assert_array_equal(proof["actual_previous_target"][74], source["return_adopted"])
        assert proof["key_down"][74:].all()
        assert not np.array_equal(
            proof["expected_requested"][3], proof["actual_previous_target"][4]
        )
        assert c["observation_max_abs"] < 1e-6
        assert c["wheel_request_max_abs_rad_s"] < 5e-4


def test_c_key_edges_cold_history_and_stale_or_invalid_slots_leave_requests_unadopted(bundle):
    output, _, motion_contract = bundle
    host = HostRelay(output / "control.so")
    state = host.state()
    packet = Sample()
    packet.gravity[:] = [0, -1, 0]
    packet.command[:] = [2.0, 0.23, 0.34]
    packet.adopted_valid = 1
    packet.adopted[:] = [0.1, -0.2, 10, -0.1, -0.4, -10]

    base = (1 << 32) - 25  # wrap through the receiver's uint32 millisecond clock

    def read(i, key, expected=0):
        s = Slot()
        assert (
            host.lib.RLJumpRelayObserve(
                C.byref(state), (base + 10 * i) % 2**32, key, C.byref(packet), C.byref(s)
            )
            == expected
        )
        return s

    for i in range(5):
        assert read(i, 1).owner == 0  # boot held; no delayed trigger when the ring fills
    read(5, 0)
    s = read(6, 1)
    assert (s.owner, s.jump_elapsed_ms, s.blend_numerator_ms) == (1, 0, 10)
    np.testing.assert_allclose(
        s.jump_observation[104:110],
        [0.1 / 1.5, -0.2 / 1.5, -0.1 / 1.5, -0.4 / 1.5, 0.10, -0.10],
        atol=2e-8,
    )
    anchor = bytes(state)
    mean = np.zeros(6, np.float32)
    target = np.zeros_like(mean)
    config = control_core.decoder_configuration(motion_contract)
    fn = host.lib.RLJumpRelayResolve
    fn.argtypes = [
        C.POINTER(type(state)),
        C.POINTER(Slot),
        C.POINTER(type(config)),
        C.c_void_p,
        C.c_void_p,
    ]
    assert not fn(C.byref(state), C.byref(s), C.byref(config), mean.ctypes.data, target.ctypes.data)
    np.testing.assert_allclose(
        target[[2, 5]], np.array([10, -10]) * 2 / 3 - 2 / 0.06 / 3, atol=2e-6
    )
    for index in [2, 5]:
        mean[index] = -2
    assert not fn(C.byref(state), C.byref(s), C.byref(config), mean.ctypes.data, target.ctypes.data)
    np.testing.assert_allclose(target[[2, 5]], np.array([10, -10]) * 2 / 3 - 80 / 3, atol=3e-6)
    mean[0] = np.nan
    assert (
        fn(C.byref(state), C.byref(s), C.byref(config), mean.ctypes.data, target.ctypes.data) == -1
    )
    assert bytes(state) == anchor
    read(6, 0, -1)
    read(8, 0, -1)
    packet.adopted_valid = 0
    read(7, 0, -1)
    assert bytes(state) == anchor
    packet.adopted_valid = 1
    read(7, 1)
    with pytest.raises(ValueError, match="rejected"):
        host.evaluate(state, s)
    for i in range(8, 76):
        assert read(i, 1 if i != 75 else 0).owner == 1
    assert read(76, 1).owner == 0  # a fresh edge cannot interfere with the return boundary
    assert read(77, 0).blend_numerator_ms == 20
    assert read(78, 1).blend_numerator_ms == 30  # still blending out
    assert read(79, 1).owner == 0
    read(80, 0)
    assert read(81, 1).owner == 1


def test_cli_rejects_old_timed_model_and_unbound_sequences(inputs, tmp_path):
    argv, _, _, _ = inputs
    legacy = tmp_path / "legacy"
    original = read_json(argv[argv.index("--run") + 1] + "/run.json")
    original["config"]["action"]["version"] = relay.ACTION
    write_json(legacy / "run.json", original)
    bad = list(argv)
    bad[bad.index("--run") + 1] = str(legacy)
    assert main(bad + ["--dry-run"]) == 2

    wrong = read_json(argv[-1])
    wrong["relay_sequence"]["sha256"] = "0" * 64
    bad_file = write_json(tmp_path / "unbound.json", wrong)
    bad = list(argv)
    bad[-1] = str(bad_file)
    bad[bad.index("--output") + 1] = str(tmp_path / "must_not_write")
    assert main(bad) != 0
    assert not (tmp_path / "must_not_write").exists()
