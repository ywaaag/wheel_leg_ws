"""Stair frozen evidence, source gaps and the real public C package consumer."""

import numpy as np
import torch

from native_stand.artifacts.deployment import verify_package
from native_stand.artifacts.io import file_sha256, write_json, write_npz
from native_stand.cli import main
from native_stand.experiments.config import load_job_config
from native_stand.experiments.stair_supervision import paired
from native_stand.learning.inference import InferenceSpec, build_actor
from native_stand.tasks.stair.atomic import input_contract, output_contract, task_vector

FROZEN_TEST_SCOPE = "PORTABLE"


def _ref(path, **fields):
    return dict(path=str(path), sha256=file_sha256(path), **fields)


def test_source_gap_does_not_certify_even_when_student_succeeds():
    def candidate(rolling):
        return dict(
            groups=[dict(episodes=[dict(level=0, reset_counter=1, row=0, rolling=rolling)])],
            summary=dict(
                terminal=1,
                safety_ended=0,
                rolling_confirmed=int(rolling),
                confirmed=int(rolling),
                within_1s=0,
                confirm_p90_s=1.4,
                confirm_median_s=1.4,
                supported=int(rolling),
                whole_cleared=int(rolling),
                dual_wheel_crossed=int(rolling),
            ),
        )

    report = paired(candidate(False), candidate(True))
    assert report["teacher_qualified"] == report["retained"] == 0
    assert report["source_gaps"] and not report["limited_isaac_pass"]
    assert paired(candidate(True), candidate(True))["limited_isaac_pass"]


def test_cli_exports_stair_onnx_and_c_only_with_bound_frozen_evidence(tmp_path):
    # Controlled synthetic fixture for ABI/CLI only; production binding uses
    # the frozen independent Isaac observations, never this fixture.
    spec = InferenceSpec(
        "stair_atomic_physical",
        31,
        (256, 128, 64),
        6,
        input_contract(),
        output_contract([0.18, 0.15, -0.18, 0.15]),
    )
    actor = build_actor(spec)
    frozen = tmp_path / "frozen.pt"
    torch.save(
        dict(
            actor=actor.state_dict(),
            inference_spec=spec.record(),
            output_contract=spec.output_contract,
            actor_only=True,
        ),
        frozen,
    )
    with torch.no_grad():
        x = torch.zeros((3, 31))
        x[:, 3:6] = torch.tensor([0.0, 0.0, -1.0])
        x[:, 22:] = task_vector(x)
        y = actor.mean(x).numpy()
    trace = tmp_path / "trace.npz"
    write_npz(
        trace,
        dict(
            states=x.numpy(),
            previous_adopted=np.zeros((3, 6), np.float32),
            entry_target=np.zeros((3, 6), np.float32),
            post_step_adopted=y / 3,
            behavior_physical=y,
            row=np.arange(3),
            pre_action_policy_tick=np.arange(3) + 1,
        ),
    )
    job = load_job_config("configs/jobs/stair_atomic025_prepared.json").as_run_record()
    job.update(task="stair", algorithm="distillation", backend="cpu")
    job["assets"] = dict(stair_distillation=dict(version="stair_atomic_distill_v1"))
    job["supervision"] = dict(
        teachers=[
            dict(
                name="qualified",
                **_ref(frozen),
                inference=spec.record(),
                labels=dict(kind="physical"),
            )
        ],
        student=spec.record(),
        student_labels=dict(kind="physical"),
        dataset=_ref(trace),
        phases=[dict(operation="label"), dict(operation="fit", rounds=1)],
    )
    run = tmp_path / "run"
    root = run / "supervision"
    root.mkdir(parents=True)
    write_json(run / "run.json", dict(config=job))
    golden = tmp_path / "golden.json"
    write_json(golden, _ref(trace, indices=[0, 1, 2]))
    arguments = [
        "export",
        "--run",
        str(run),
        "--checkpoint",
        str(frozen),
        "--output",
        str(tmp_path / "package"),
        "--onnx",
        "--golden",
        str(golden),
    ]
    assert main(arguments) != 0
    freeze = root / "candidate_freeze.json"
    write_json(freeze, dict(actor=_ref(frozen)))
    evaluated = dict(
        model=dict(name="student_frozen", checkpoint=_ref(frozen)), groups=[dict(trace=_ref(trace))]
    )
    write_json(
        root / "independent_final.json",
        dict(
            partition="holdout",
            candidate_freeze=_ref(freeze),
            chosen=evaluated,
            capability="SOURCE_GAP",
            evidence=dict(frozen_motion=_ref(frozen), results=[evaluated]),
        ),
    )
    assert main(arguments) == 0
    package = tmp_path / "package"
    manifest = verify_package(package)
    assert manifest["execution"]["stair"]["task"] == "stair"
    assert manifest["execution"]["stair"]["deployable"] is False
    assert manifest["execution"]["stair"]["isaac_scope"] == "SOURCE_GAP"
    assert manifest["actor_output_space"] == "physical_target"
    assert manifest["checks"]["stair_execution"]["first_owned_rows"] == 3
    assert manifest["checks"]["C_actor"]["network_weight_bytes"] == 198936
    assert (package / "stair_actor_weights.f32").stat().st_size == 198936
    assert "StairActorPhysical" in (package / "stair_actor.h").read_text()
    assert "actor.onnx" in manifest["files"]
