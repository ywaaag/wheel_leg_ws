"""A CPU fit consumes verified, time-routed Jump labels through the public lifecycle."""

import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_jump_relay import prepared

from native_stand.artifacts.io import file_sha256, identified_digest, write_json, write_npz
from native_stand.experiments.config import job_from_record
from native_stand.experiments.supervision import (
    PhaseConfig,
    SupervisionConfig,
    TeacherConfig,
    preflight,
)
from native_stand.experiments.supervision_flow import execute
from native_stand.learning.inference import InferenceSpec, build_actor, load_model
from native_stand.simulation.dispatch import DispatchError, require_supported
from native_stand.tasks.jump import relay
from native_stand.tasks.jump import relay_supervision as bc
from native_stand.tasks.motion.encoding import encode_task
from native_stand.tasks.registry import build_task_from_registry

FROZEN_TEST_SCOPE = "PORTABLE"


def supervision_job(tmp_path):
    def ref(path, **fields):
        return dict(path=str(path), sha256=file_sha256(path), **fields)

    out = dict(
        action_version="motion_multiheight020_support_center_050_80_v1",
        leg_halfwidth_rad=0.5,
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
        height_command_range_m=[0.20, 0.40],
        support_offset_table=dict(height_m=[0.2, 0.4], offset_rad=[[0, 0], [0, 0]]),
    )
    motion = InferenceSpec("tanh", 31, (8,), 6, {"version": "multiskill_mcu_v2"}, out)
    checkpoint = tmp_path / "motion.pt"
    torch.save(
        dict(actor=build_actor(motion).state_dict(), inference_spec=motion.record()), checkpoint
    )
    source_list = []
    for name in ("reference_script", "physical_evidence"):
        path = tmp_path / name
        path.write_text(name)
        source_list.append(ref(path, name=name))
    teacher = TeacherConfig(
        name="motion050",
        **ref(checkpoint),
        inference=motion.record(),
        labels=dict(kind="motion_contract", contract=out),
    )
    base = prepared()
    job = replace(
        base,
        backend="cpu",
        algorithm="distillation",
        runtime=replace(base.runtime, device="cpu", envs=1),
        storage=replace(base.storage, background_checkpoints=False, tensorboard=False),
        model=replace(base.model, actor_hidden_dims=(8,)),
        assets={**base.assets, "jump_bindings": {"motion_actor": ref(checkpoint)}},
    )
    spec = bc.inference_spec(job)
    recipe = SupervisionConfig(
        (teacher,),
        (PhaseConfig("fit", rounds=2),),
        spec.record(),
        bc.LABEL_SPACE,
        dict(kind=bc.LABELS, label_sources=source_list, fit_epochs_per_round=3),
        batch_size=2,
    )
    states = torch.zeros(6, 33)
    states[:, 22:31] = encode_task(torch.tensor([[2.0, 0.0, 0.34]]).expand(6, -1))
    states[:, 0] = torch.arange(6) * 0.1
    states[1::2, -2:] = torch.tensor([0.01, 10 / 700])
    target = torch.zeros(6, 6)
    target[1::2, [0, 1, 3, 4]] = torch.tensor([0.2, 0.1, -0.2, -0.1])
    teachers = bc.label_teachers(recipe)
    return replace(job, supervision=recipe), dict(
        states=states.numpy(),
        episodes=np.repeat([10, 20, 30], 2),
        valid=np.ones(6, dtype=bool),
        roles=np.repeat(bc.ROLES, 2),
        teacher_owner=np.tile([0, 1], 3),
        teacher_actions=target.numpy(),
        label_provenance=np.array(
            json.dumps(
                dict(
                    input_version=relay.INTERFACE,
                    action_version=relay.ACTION,
                    action_dim=6,
                    action_units="policy_output",
                    teachers=teachers,
                    teacher_set=identified_digest(teachers),
                    actual_owner_column="teacher_owner",
                    label_space=bc.LABEL_SPACE,
                )
            )
        ),
    )


def bind(job, path, arrays):
    write_npz(path, arrays)
    return replace(
        job,
        supervision=replace(
            job.supervision,
            dataset={
                **job.supervision.dataset,
                "path": str(path),
                "sha256": file_sha256(path),
            },
        ),
    )


def test_relay_supervision_publishes_reloadable_actor_and_disjoint_splits(tmp_path):
    job, arrays = supervision_job(tmp_path)
    job = job_from_record(bind(job, tmp_path / "labels.npz", arrays).as_run_record())
    require_supported(job, "distill")
    assert build_task_from_registry(job).contract == relay.contract(job)
    with pytest.raises(DispatchError):
        require_supported(job, "train")
    assert preflight(job)["physical_preflight"] is False
    assert job.supervision.plan()["PPO_updates"] == 0
    updates = []
    state, finished = execute(
        job,
        tmp_path / "fit",
        stop_requested=lambda: False,
        on_round_complete=updates.append,
        on_round_saved=lambda _: None,
    )
    assert finished and state["rounds"] == len(updates) == 2
    assert sum(x["optimizer_steps"] for x in updates) == 6
    candidate = state["selected"]
    model = load_model(candidate["path"], bc.inference_spec(job), sha256=candidate["sha256"])
    assert model.mean(torch.from_numpy(arrays["states"])).shape == (6, 6)
    assert "optimizer" not in model.source.payload
    full = torch.load(state["latest"]["path"], map_location="cpu", weights_only=False)
    assert full["fit_epochs_per_round"] == 3
    assert full["split"] == dict(train=[10], validation=[20], holdout=[30])
    assert full["optimizer"]["state"] and full["rng"] and full["shuffle_rng"].numel()


@pytest.mark.parametrize(
    "invalid,match",
    [
        ("route", "observable"),
        ("split", "跨集合"),
        ("cap", "envelope"),
        ("source", "SHA differs"),
        ("time", "observable"),
    ],
)
def test_relay_supervision_rejects_misbound_input_before_fit(tmp_path, invalid, match):
    job, arrays = supervision_job(tmp_path)
    if invalid == "route":
        arrays["teacher_owner"][0] = 1
    elif invalid == "split":
        arrays["episodes"][2] = 10
    elif invalid == "cap":
        arrays["teacher_actions"][1, 2] = -0.95  # beyond the absolute wheel cap with 2 m/s bias
    elif invalid == "time":
        arrays["states"][1, -1] = 0.7
    else:
        (tmp_path / "reference_script").write_text("different behavior")
    job = bind(job, tmp_path / "labels.npz", arrays)
    with pytest.raises(ValueError, match=match):
        preflight(job)


def test_distill_worker_records_preclaim_task_failure(tmp_path):
    from native_stand.experiments.budget import Budget
    from native_stand.experiments.state import RunStateStore
    from native_stand.experiments.worker import main

    job, arrays = supervision_job(tmp_path)
    job = bind(job, tmp_path / "labels.npz", arrays)
    wrong = replace(job, backend="isaac")
    write_json(tmp_path / "run.json", dict(config=wrong.as_run_record()))
    budget = Budget.create(
        tmp_path / "budget.json",
        smoke_updates=0,
        formal_updates=0,
        distill_rounds=2,
        distillation=True,
    )
    store = RunStateStore(tmp_path)
    store.create(run_id=tmp_path.name, owner={"pid": os.getpid() + 1}, stage="distill")
    reader, writer = os.pipe()
    try:
        assert main(["--run-dir", str(tmp_path), "--handshake-fd", str(writer)]) == 1
        msg = json.loads(os.read(reader, 4096))
    finally:
        os.close(reader)
        os.close(writer)
    assert store.read()["status"] == msg["status"] == "FAILED"
    assert "bounded CPU labels" in msg["failure"] == store.read()["failure"]
    assert budget.used() == dict(smoke=0, formal=0, distill=0)
