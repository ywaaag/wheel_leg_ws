"""Preserve the v8 relay contract through BC, handoff and MCU export."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from native_stand.artifacts.checkpoint import load_actor_source
from native_stand.artifacts.deployment import export_package
from native_stand.artifacts.io import file_sha256, write_json, write_npz
from native_stand.experiments.config import load_job_config
from native_stand.experiments.supervision import PhaseConfig, SupervisionConfig, TeacherConfig
from native_stand.learning.inference import build_actor
from native_stand.simulation.relay_playback import _jump_inference_job
from native_stand.tasks.jump import relay_supervision as bc

FROZEN_TEST_SCOPE = "PORTABLE"


def fixture_job(tmp_path):
    teacher_job = load_job_config(
        Path(__file__).parents[1] / "configs/jobs/jump_relay_whole_height_v8_isaac_prepared.json"
    )
    teacher_spec = bc.inference_spec(teacher_job)
    path = tmp_path / "teacher.pt"
    torch.save(dict(actor=build_actor(teacher_spec).state_dict()), path)
    teacher = TeacherConfig(
        "teacher", str(path), file_sha256(path), teacher_spec.record(), bc.LABEL_SPACE
    )
    job = replace(
        teacher_job,
        backend="cpu",
        algorithm="distillation",
        model=replace(teacher_job.model, actor_hidden_dims=(160, 128, 64)),
        runtime=replace(teacher_job.runtime, envs=1, device="cpu"),
        storage=replace(teacher_job.storage, background_checkpoints=False),
        assets={
            **teacher_job.assets,
            "jump_bindings": {
                **teacher_job.assets.get("jump_bindings", {}),
                "jump_history_label_teacher": dict(path=str(path), sha256=teacher.sha256),
            },
        },
    )
    spec = bc.inference_spec(job)
    job = replace(
        job,
        supervision=SupervisionConfig(
            (teacher,),
            (PhaseConfig("fit", rounds=1),),
            spec.record(),
            bc.LABEL_SPACE,
            dict(
                kind=bc.HISTORY_LABELS,
                label_sources=[dict(name=x) for x in ("physical_evidence", "causal_trace")],
            ),
        ),
    )
    return teacher_job, job, spec


def test_v8_bc_and_relay_handoff_bind_small_shape_and_original_timing(tmp_path):
    teacher, student, spec = fixture_job(tmp_path)
    assert student.model.critic_input == 694
    bc.validate_job(student)
    run = write_json(tmp_path / "run.json", dict(config=student.as_run_record()))
    packet = dict(student_run=dict(path=str(run), sha256=file_sha256(run)))
    bound = _jump_inference_job(teacher, packet, spec)
    assert (bound.model.actor_hidden_dims, bound.model.critic_input) == ((160, 128, 64), 694)
    assert bound.control == teacher.control and bound.assets == teacher.assets
    with pytest.raises(ValueError, match="frozen run"):
        _jump_inference_job(teacher, {}, spec)
    output = {**spec.output_contract, "previous_source": "requested"}
    with pytest.raises(ValueError, match="declared MCU"):
        _jump_inference_job(teacher, packet, replace(spec, output_contract=output))


def test_mcu_export_has_static_fp32_onnx_and_120_numeric_pairs(tmp_path):
    _, _, spec = fixture_job(tmp_path)
    path = tmp_path / "small.pt"
    torch.save(dict(actor=build_actor(spec).state_dict()), path)
    x = np.random.default_rng(3).normal(0, 0.35, (120, 115)).astype(np.float32)
    rows = write_npz(tmp_path / "dataset.npz", dict(states=x))
    golden = dict(path=str(rows), sha256=file_sha256(rows), indices=list(range(len(x))))
    export = tmp_path / "export"
    manifest = export_package(
        load_actor_source(path),
        spec,
        export,
        execution={"jump_relay": {"onnx_profile": "mcu_fp32_batch1_v1"}},
        onnx=True,
        golden=golden,
    )
    with np.load(export / "golden.npz") as data:
        np.testing.assert_array_equal(data["inputs"], x)
        assert abs(data["onnx_outputs"] - data["outputs"]).max() < 1e-6
    graph = onnx.load(export / "actor.onnx").graph
    assert graph.output[0].name == "mean_action"
    assert manifest["checks"]["ONNX_error"]["weight_bytes"] == 191256
    assert (export / "actor.onnx").stat().st_size < 200_000
