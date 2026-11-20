from dataclasses import replace

import numpy as np
import pytest
import torch

from native_stand.artifacts.checkpoint import load_actor_source
from native_stand.artifacts.io import file_sha256
from native_stand.experiments.config import load_job_config
from native_stand.experiments.supervision import PhaseConfig, SupervisionConfig, TeacherConfig
from native_stand.experiments.supervision_flow import execute
from native_stand.learning.inference import InferenceSpec, build_actor, from_source
from native_stand.simulation.dispatch import DispatchError, require_supported
from native_stand.tasks.registry import build_task_from_registry
from native_stand.tasks.stair import bridge_supervision as bridge
from native_stand.tasks.stair.action import output_contract
from native_stand.tasks.stair.spec import ACTION

FROZEN_TEST_SCOPE = "PORTABLE"


def test_stair_bridge_fits_one_new_actor_from_two_physical_teachers(tmp_path):
    base = load_job_config("configs/jobs/stair020_recenter_prepared.json")
    center = dict(
        action_version="motion_multiheight020_support_center_050_80_v1",
        leg_halfwidth_rad=0.50,
        wheel_halfwidth_rad_s=80.0,
        center_formula=dict(
            version="flat_two_link_geometry_v1",
            hip_above_root_m=0.0,
            wheel_radius_m=0.06,
            equivalent_upper_m=0.21,
            equivalent_lower_m=0.25,
            hip_zero_deg=47.0,
            active_zero_deg=47.0,
        ),
        height_command_range_m=[0.2, 0.4],
        support_offset_table=dict(height_m=[0.2, 0.4], offset_rad=[[0.0, 0.0]] * 2),
    )
    recovery = dict(
        action_version=bridge.RECOVERY_OUTPUT,
        center_rad=[-0.1, -0.2, 0.1, -0.2],
        leg_lower_rad=[-1.5] * 4,
        leg_upper_rad=[1.5] * 4,
        center_slope_rad=0.15,
        wheel_scale_rad_s=100.0,
    )
    stair_spec = InferenceSpec(
        "tanh", 25, (12,), 6, {"version": base.model.interface}, output_contract(center, ACTION)
    )
    recovery_spec = InferenceSpec(
        "recovery_physical", 31, (12,), 6, {"version": bridge.RECOVERY_INPUT}, recovery
    )
    teachers = []
    for spec, labels, view in (
        (
            stair_spec,
            {"kind": "stair_handoff", "contract": stair_spec.output_contract},
            bridge.STAIR_VIEW,
        ),
        (recovery_spec, {"kind": "physical"}, bridge.RECOVERY_VIEW),
    ):
        path = tmp_path / f"{view}.pt"
        torch.save(
            dict(actor=build_actor(spec).state_dict(), output_contract=spec.output_contract), path
        )
        teachers.append(
            TeacherConfig(
                view, str(path), file_sha256(path), spec.record(), labels, observation_adapter=view
            )
        )

    sample = np.zeros((18, 26), dtype=np.float32)
    sample[:, 23:25] = [0.8, 0.68]
    sample[:, 25] = np.arange(18) % 2
    data = tmp_path / "collected.npz"
    np.savez(
        data,
        states=sample,
        episodes=np.arange(18) // 2,
        roles=np.repeat(["train", "development", "holdout"], 6),
        condition_recovery_phase=sample[:, 25].astype(np.int64),
    )
    student = InferenceSpec(
        bridge.KIND, 26, (8,), 6, bridge.student_input(), bridge.student_output(recovery, [8])
    )
    job = replace(
        base,
        algorithm="distillation",
        backend="cpu",
        model=replace(
            base.model,
            actor_input=26,
            actor_hidden_dims=(8,),
            interface=bridge.INPUT,
            action_version=bridge.OUTPUT,
        ),
        observation=replace(base.observation, actor_dim=26),
        action=replace(
            base.action, version=bridge.OUTPUT, leg_scale_rad=0.15, wheel_scale_rad_s=100.0
        ),
        runtime=replace(base.runtime, device="cpu"),
        supervision=SupervisionConfig(
            teachers=tuple(teachers),
            phases=(PhaseConfig("label"), PhaseConfig("fit", rounds=2)),
            student=student.record(),
            student_labels={"kind": "physical"},
            dataset={"path": str(data), "sha256": file_sha256(data)},
            objective={
                "kind": "physical_huber",
                "scales": [0.05, 0.05, 10.0] * 2,
                "phase_weights": {"0": 1.0, "1": 1.0},
                "updates_per_round": 2,
            },
            batch_size=4,
        ),
    )
    require_supported(job, "distill")
    assert build_task_from_registry(job).actor_dim == 26
    with pytest.raises(DispatchError):
        require_supported(job, "train")
    charged = []
    state, done = execute(
        job,
        tmp_path / "fit",
        stop_requested=lambda: False,
        on_round_saved=lambda _r: None,
        on_round_complete=charged.append,
    )
    assert done and state["rounds"] == 2
    assert sum(r["optimizer_steps"] for r in charged) == 4
    with np.load(tmp_path / "fit/phase_000_label/labels.npz") as label:
        assert np.array_equal(label["teacher_owner"], sample[:, 25])
        assert np.array_equal(label["roles"], np.repeat(["train", "development", "holdout"], 6))
        for i, view in enumerate(bridge.TEACHER_VIEWS):
            expected_x = bridge.teacher_observation(
                torch.from_numpy(sample[sample[:, 25] == i]), view
            )
            actor = from_source(load_actor_source(teachers[i].path), (stair_spec, recovery_spec)[i])
            target = actor.mean(expected_x)
            if i == 0:
                target = bridge.stair_teacher_target(target, expected_x, stair_spec.output_contract)
            np.testing.assert_allclose(
                label["teacher_actions"][sample[:, 25] == i], target.numpy(), atol=2e-6
            )
    deployed = from_source(load_actor_source(state["selected"]["path"]), student)
    assert deployed.mean(torch.from_numpy(sample)).shape == (18, 6)
    full = load_actor_source(state["latest"]["path"]).payload
    assert full["optimizer"] and full["rng"] and full["split"]["holdout"]
    with pytest.raises(ValueError, match="visible request"):
        bridge.phase_columns(sample, 1 - sample[:, 25])
