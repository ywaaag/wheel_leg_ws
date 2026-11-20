from dataclasses import replace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from native_stand.artifacts.checkpoint import load_actor_source
from native_stand.artifacts.io import file_sha256, identified_digest
from native_stand.experiments.config import load_job_config
from native_stand.experiments.supervision import (
    PhaseConfig,
    SupervisionConfig,
    TeacherConfig,
    preflight,
)
from native_stand.experiments.supervision_flow import execute
from native_stand.learning.inference import InferenceSpec, build_actor, from_source
from native_stand.learning.ppo import assembly, stair_continuous
from native_stand.simulation.dispatch import DispatchError, require_supported
from native_stand.tasks.registry import build_task_from_registry
from native_stand.tasks.stair import autonomous_supervision as auto
from native_stand.tasks.stair import bridge_supervision as bridge
from native_stand.tasks.stair.action import output_contract
from native_stand.tasks.stair.spec import ACTION

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize("routed", (False, True))
def test_atomic_actor_uses_existing_fit_with_prelabelled_physical_data(tmp_path, routed):
    from native_stand.learning.distillation.objective import STAIR_WHEEL_LOGIT_HUBER
    from native_stand.tasks.stair import atomic

    base = load_job_config("configs/jobs/stair_atomic025_prepared.json")
    spec = InferenceSpec(
        atomic.KIND,
        atomic.DIM,
        (8,),
        6,
        atomic.input_contract(),
        atomic.output_contract([0.18, 0.14, -0.18, 0.14]),
    )
    teacher = tmp_path / "source.pt"
    torch.save({"actor": build_actor(spec).state_dict(), "inference_spec": spec.record()}, teacher)
    td = TeacherConfig(
        "identified_label_source",
        str(teacher),
        file_sha256(teacher),
        spec.record(),
        {"kind": "physical"},
    )
    states = np.zeros((9, atomic.DIM), dtype=np.float32)
    states[:, 22:] = [0, 0, 0.5, 0, 1, 0, 1, 0, 0]
    path = tmp_path / "labels.npz"
    provenance = dict(
        teacher_sha256=td.sha256,
        input_version=atomic.INPUT,
        action_version=base.action.version,
        action_units="policy_output",
        action_dim=6,
    )
    payload = dict(
        states=states,
        teacher_actions=np.zeros((9, 6), dtype=np.float32),
        episodes=np.arange(9) // 3,
        valid=np.ones(9, dtype=bool),
        roles=np.repeat(["train", "development", "holdout"], 3),
        condition_recovery_phase=np.zeros(9, dtype=np.int64),
    )
    teachers = [td]
    if routed:
        for name in ("support", "brake"):
            src = tmp_path / f"{name}.pt"
            torch.save(
                {"actor": build_actor(spec).state_dict(), "inference_spec": spec.record()}, src
            )
            teachers.append(replace(td, name=name, path=str(src), sha256=file_sha256(src)))
        states[:, 0] = np.tile([0.0, 0.1, 0.2], 3)
        payload["teacher_owner"] = np.tile(np.arange(3), 3)
        records = atomic.label_teachers(teachers)
        provenance.pop("teacher_sha256")
        provenance.update(
            teachers=records,
            actual_owner_column="teacher_owner",
            teacher_set=identified_digest(records),
            label_space={"kind": "physical"},
        )

    def write_labels():
        import json

        np.savez(path, **payload, label_provenance=np.array(json.dumps(provenance)))

    write_labels()
    job = replace(
        base,
        algorithm="distillation",
        backend="cpu",
        model=replace(base.model, actor_hidden_dims=(8,)),
        runtime=replace(base.runtime, device="cpu"),
        supervision=SupervisionConfig(
            teachers=tuple(teachers),
            phases=(PhaseConfig("fit", rounds=2),),
            student=spec.record(),
            student_labels={"kind": "physical"},
            dataset={"kind": atomic.LABELS, "path": str(path), "sha256": file_sha256(path)},
            objective={
                "kind": "physical_huber",
                "scales": [0.05, 0.05, 10.0] * 2,
                "phase_weights": {"0": 1.0},
                "updates_per_round": 2,
            },
            batch_size=3,
        ),
    )
    require_supported(job, "distill")
    preflight(job)
    used = []
    state, completed = execute(
        job,
        tmp_path / "supervision",
        stop_requested=lambda: False,
        on_round_complete=lambda row: used.append(row["round"]),
        on_round_saved=None,
    )
    assert completed and state["rounds"] == 2 and used == [1, 2]
    saved = load_actor_source(tmp_path / "supervision/phase_000_fit/student_actor.pt")
    assert "optimizer" not in saved.payload
    observations = torch.from_numpy(states)
    assert from_source(saved, spec).mean(observations).shape == (9, 6)

    # Reproduce the failure as a real warm start. Both wheel logits are deep
    # in tanh saturation; the ordinary physical loss alone has a tiny gradient.
    saturated = build_actor(spec)
    saturated.load_state_dict(saved.payload["actor"], strict=True)
    with torch.no_grad():
        saturated.mlp[-1].weight[[2, 5]] = 0
        saturated.mlp[-1].bias[[2, 5]] = torch.tensor([9.0, -9.0])
        prior_logits = saturated.mlp(observations)[:, [2, 5]].abs()
    saturation_source = tmp_path / "saturated_actor.pt"
    torch.save(
        {"actor": saturated.state_dict(), "inference_spec": spec.record()}, saturation_source
    )
    followup = replace(
        job,
        supervision=replace(
            job.supervision,
            phases=(PhaseConfig("fit", rounds=1),),
            initial_student={
                "path": str(saturation_source),
                "sha256": file_sha256(saturation_source),
            },
            objective={
                **job.supervision.objective,
                "kind": STAIR_WHEEL_LOGIT_HUBER,
                "wheel_logit_weight": 0.25,
            },
            learning_rate=0.01,
        ),
    )
    preflight(followup)
    state, completed = execute(
        followup,
        tmp_path / "followup",
        stop_requested=lambda: False,
        on_round_complete=None,
        on_round_saved=None,
    )
    assert completed and state["rounds"] == 1
    selected = load_actor_source(tmp_path / "followup/phase_000_fit/student_actor.pt")
    learned = from_source(selected, spec)
    with torch.no_grad():
        physical, logits = learned.actor.mean_and_logits(observations)
    assert (prior_logits - logits[:, [2, 5]].abs() > 0.05).all()
    torch.testing.assert_close(physical, learned.mean(observations), rtol=0, atol=0)
    wrong = tmp_path / "other.pt"
    different = replace(spec, hidden_dims=(9,))
    torch.save(
        {"actor": build_actor(different).state_dict(), "inference_spec": different.record()}, wrong
    )
    wrong_spec = replace(
        followup,
        supervision=replace(
            followup.supervision,
            initial_student={"path": str(wrong), "sha256": file_sha256(wrong)},
        ),
    )
    with pytest.raises(ValueError, match="contract differs"):
        preflight(wrong_spec)
    if routed:
        payload["teacher_owner"][3] = 2  # Same visible row as row 0, different source.
        write_labels()
        mismatched = replace(
            job,
            supervision=replace(
                job.supervision,
                dataset={**job.supervision.dataset, "sha256": file_sha256(path)},
            ),
        )
        with pytest.raises(ValueError, match="identical visible observations"):
            preflight(mismatched)
        payload["teacher_owner"][3] = 0
    payload["roles"][3] = "holdout"
    write_labels()
    job = replace(
        job,
        supervision=replace(
            job.supervision,
            dataset={
                **job.supervision.dataset,
                "sha256": file_sha256(path),
            },
        ),
    )
    with pytest.raises(ValueError, match="跨集合"):
        preflight(job)


@pytest.mark.parametrize("mode", ["request", "residual", "composed"])
def test_stair_bridge_fits_one_new_actor_from_two_physical_teachers(tmp_path, mode):
    autonomous = mode != "request"
    composed = mode == "composed"
    contract = auto if autonomous else bridge
    dims = auto.DIM if autonomous else 26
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
        actor_dimensions=[31, 12, 6],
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
            contract.STAIR_VIEW,
        ),
        (recovery_spec, {"kind": "physical"}, contract.RECOVERY_VIEW),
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

    sample = np.zeros((18, dims), dtype=np.float32)
    sample[:, 23:25] = [0.8, 0.68]
    owner = np.arange(18) % 2
    sample[:, 25 if not autonomous else 22] = owner * (0.8 if autonomous else 1.0)
    phase = auto.sampling_phase(torch.from_numpy(sample)).numpy() if autonomous else owner
    valid = np.ones(len(sample), bool)
    extra = {}
    init = None
    if autonomous:
        valid[1] = (
            False  # A pre-reset state is kept, but never trains Recovery without tread support.
        )
        extra = dict(condition_stair_supported=valid, condition_stair_whole_over=valid)
        prior = load_actor_source(teachers[0].path)
        output = auto.student_output(
            recovery,
            stair_spec.output_contract,
            [25, 12, 6],
            prior.sha256,
            [8],
            **(
                dict(taper=auto.COMPOSED_TAPER, recovery_sha256=teachers[1].sha256)
                if composed
                else {}
            ),
        )
    else:
        output = bridge.student_output(recovery, [8])
    student = InferenceSpec(contract.KIND, dims, (8,), 6, contract.student_input(), output)
    if autonomous:
        seeded = build_actor(student)
        seeded.initialize_prior(prior)
        if composed:
            recovery_source = load_actor_source(teachers[1].path)
            seeded.initialize_recovery(recovery_source)
        init_path = tmp_path / "seed.pt"
        torch.save(
            dict(
                actor=seeded.state_dict(), inference_spec=student.record(), output_contract=output
            ),
            init_path,
        )
        init = dict(path=str(init_path), sha256=file_sha256(init_path))
        # Includes post-impact frames: even there, zero residual preserves the physical prior.
        old = from_source(prior, stair_spec).mean(torch.from_numpy(sample[:, :25]))
        reference = bridge.stair_teacher_target(
            old, torch.from_numpy(sample[:, :25]), stair_spec.output_contract
        )
        initial_target = seeded({"student_actor": torch.from_numpy(sample)})
        if composed:
            teacher_frame = auto.teacher_observation(
                torch.from_numpy(sample[owner == 1]), auto.RECOVERY_VIEW
            )
            teacher_model = from_source(recovery_source, recovery_spec)
            torch.testing.assert_close(
                initial_target[owner == 1], teacher_model.mean(teacher_frame), atol=1e-5, rtol=1e-6
            )
            torch.testing.assert_close(
                initial_target[owner == 0], reference[owner == 0], rtol=0, atol=0
            )
        else:
            torch.testing.assert_close(initial_target, reference, rtol=0, atol=0)
    data = tmp_path / "collected.npz"
    np.savez(
        data,
        states=sample,
        episodes=np.arange(18) // 2,
        roles=np.repeat(["train", "development", "holdout"], 6),
        condition_recovery_phase=phase,
        transition_valid=valid,
        **extra,
    )
    job = replace(
        base,
        algorithm="distillation",
        backend="cpu",
        model=replace(
            base.model,
            actor_input=dims,
            actor_hidden_dims=(8,),
            interface=contract.INPUT,
            action_version=output["action_version"],
        ),
        observation=replace(base.observation, actor_dim=dims),
        action=replace(
            base.action,
            version=output["action_version"],
            leg_scale_rad=0.15,
            wheel_scale_rad_s=100.0,
        ),
        runtime=replace(base.runtime, device="cpu"),
        supervision=SupervisionConfig(
            teachers=tuple(teachers),
            phases=(PhaseConfig("label"), PhaseConfig("fit", rounds=2)),
            student=student.record(),
            student_labels={"kind": "physical"},
            dataset={"path": str(data), "sha256": file_sha256(data)},
            initial_student=init,
            objective={
                "kind": "physical_huber",
                "scales": [0.05, 0.05, 10.0] * 2,
                "phase_weights": {str(k): 1.0 for k in set(phase)},
                "updates_per_round": 2,
            },
            batch_size=4,
        ),
    )
    require_supported(job, "distill")
    assert build_task_from_registry(job).actor_dim == dims
    preflight(job)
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
        assert np.array_equal(label["teacher_owner"], np.where(valid, owner, -1))
        assert np.array_equal(label["roles"], np.repeat(["train", "development", "holdout"], 6))
        for i, view in enumerate(contract.TEACHER_VIEWS):
            mask = valid & (owner == i)
            expected_x = contract.teacher_observation(torch.from_numpy(sample[mask]), view)
            actor = from_source(load_actor_source(teachers[i].path), (stair_spec, recovery_spec)[i])
            target = actor.mean(expected_x)
            if i == 0:
                target = bridge.stair_teacher_target(target, expected_x, stair_spec.output_contract)
            np.testing.assert_allclose(label["teacher_actions"][mask], target.numpy(), atol=2e-6)
    deployed = from_source(load_actor_source(state["selected"]["path"]), student)
    assert deployed.mean(torch.from_numpy(sample)).shape == (18, 6)
    full = load_actor_source(state["latest"]["path"]).payload
    assert full["optimizer"] and full["rng"] and full["split"]["holdout"]
    if autonomous:
        deployed.actor.verify_prior(prior)
        result = deployed.mean(torch.from_numpy(sample))
        torch.testing.assert_close(result[owner == 0], reference[owner == 0], rtol=0, atol=0)
        assert not torch.equal(result[owner == 1], reference[owner == 1])
        envelope = auto.COMPOSED_TAPER if composed else auto.SETTLE_TAPER
        reseeded = build_actor(
            replace(
                student,
                output_contract={**output, "correction_envelope_s": list(envelope)},
            )
        )
        reseeded.load_state_dict(deployed.actor.state_dict(), strict=True)
        mid = torch.from_numpy(sample.copy())
        mid[:, 22] = 1.2 / 3.0
        torch.testing.assert_close(
            reseeded({"student_actor": mid}), seeded({"student_actor": mid}), atol=0, rtol=0
        )
        if composed:
            deployed.actor.verify_recovery(recovery_source)
            ppo_from_selected(tmp_path, student, deployed, state["selected"], sample)
        with pytest.raises(ValueError, match="unsupported or pre-edge"):
            auto.require_late_admission(
                np.ones(18, bool),
                dict(recovery_phase=phase, stair_supported=valid, stair_whole_over=valid),
            )
    else:
        with pytest.raises(ValueError, match="visible request"):
            bridge.phase_columns(sample, 1 - sample[:, 25])


def test_autonomous_stair_history_reads_only_prior_rows_and_warm_fills_after_handoff():
    x = torch.zeros(2, 25)
    h = auto.History(x)
    for t in range(29):
        x.fill_(t)
        y = h.observe(x, torch.tensor([1 <= t < 27, t >= 3], dtype=torch.bool))
        assert y.shape == (2, 49)
        if t == 26:
            torch.testing.assert_close(y[:, 25], torch.tensor([18.0, 18.0]))
            torch.testing.assert_close(y[:, 37], torch.tensor([2.0, 3.0]))
    x.fill_(50)
    y = h.observe(x, torch.tensor([True, True]))
    torch.testing.assert_close(y[0, 25:], torch.full((24,), 50.0))


def ppo_from_selected(tmp_path, spec, deployed, selection, sample):
    prepared = load_job_config("configs/jobs/new_stair_ppo_prepared.json")
    selected = load_actor_source(selection["path"])
    job = replace(
        prepared,
        model=replace(prepared.model, actor_hidden_dims=spec.hidden_dims),
        initialization=replace(
            prepared.initialization,
            mode="actor_only",
            checkpoint=selected.path,
            sha256=selected.sha256,
        ),
        assets={**prepared.assets, "new_stair_policy": spec.record()},
        runtime=replace(prepared.runtime, envs=8, steps_per_env=2, device="cpu"),
        ppo=replace(prepared.ppo, critic_warmup_updates=0, epochs=1, minibatches=2),
    )
    x = torch.from_numpy(sample[:8].copy())
    x[:, 22] = torch.linspace(1.95 / 3, 2.05 / 3, 8)
    obs = TensorDict(
        {
            assembly.ACTOR_KEY: x,
            assembly.CRITIC_KEY: torch.randn(8, 562),
            assembly.CONTROL_KEY: (torch.arange(8).reshape(-1, 1) < 6),
        },
        batch_size=[8],
    )
    learner = stair_continuous.build_policy(job, obs, source=selected)["ppo"]
    initial = learner.actor(obs)
    torch.testing.assert_close(initial, deployed.mean(x), rtol=0, atol=0)
    seed = {k: v.clone() for k, v in learner.actor.seed.state_dict().items()}
    learner.critic_control_only = True
    for _ in range(2):
        original = learner.act(obs)
        old_log_prob = learner.transition.actions_log_prob.clone()
        assert torch.equal(learner.actor.get_output_log_prob(original), old_log_prob)
        learner.process_env_step(obs, original[:, 0], torch.zeros(8, dtype=torch.bool), {})
    learner.compute_returns(obs)
    learner.update()
    assert learner.mask_summary["actor_optimizer_steps"] == 2
    assert learner.mask_summary["critic_optimizer_steps"] == 2
    assert any(learner.actor.transition_offset.weight.flatten() != 0)
    for k, v in learner.actor.seed.state_dict().items():
        assert torch.equal(v, seed[k])
    full = assembly.capture_full(learner, counters={"updates": 1})
    current = stair_continuous.inference_spec(spec)
    p = tmp_path / "full_ppo.pt"
    torch.save(
        {**full, "output_contract": current.output_contract, "inference_spec": current.record()}, p
    )
    source = load_actor_source(p)
    rebound = stair_continuous.build_policy(job, obs, source=source)["ppo"]
    assembly.restore_full(rebound, full)
    torch.testing.assert_close(learner.actor(obs), rebound.actor(obs), rtol=0, atol=0)
    restored = from_source(source, current)
    torch.testing.assert_close(restored.mean(x), rebound.actor(obs), rtol=0, atol=0)
