"""Managed iteration: actual BC/Adam, scripted engine IO, no physical integration."""

import copy
import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_motion_wide_distillation import contracts

from native_stand.artifacts.dataset import create_view
from native_stand.artifacts.io import file_sha256, read_json, write_json, write_npz
from native_stand.artifacts.model_refs import ModelIndex
from native_stand.experiments.budget import Budget, BudgetError
from native_stand.experiments.config import load_job_config
from native_stand.experiments.diagnostic_batch import plan_attempt
from native_stand.experiments.iterative_supervision import execute, resume_preflight
from native_stand.experiments.owner import create_run
from native_stand.experiments.state import RunStateStore
from native_stand.experiments.supervision import SupervisionConfig, semantic_identity
from native_stand.learning.inference import InferenceSpec, build_actor
from native_stand.tasks.motion.replication_selection import choose, compare

FROZEN_TEST_SCOPE = "PORTABLE"
ROOT = Path(__file__).resolve().parents[1]


def ref(path, **extra):
    return dict(path=str(path), sha256=file_sha256(path), **extra)


def fixture_job(tmp_path, *, max_blocks=None, rounds=2, width=8):
    _, contract = contracts(tmp_path)
    hidden = (256, 128, 64) if width == 256 else (8,)
    contract["actor_dimensions"] = [31, *hidden, 6]
    spec = InferenceSpec("tanh", 31, hidden, 6, {"version": "multiskill_mcu_v2"}, contract)
    torch.manual_seed(11)
    actor = build_actor(spec)
    teacher = tmp_path / "teacher.pt"
    torch.save(
        dict(actor=actor.state_dict(), inference_spec=spec.record(), output_contract=contract),
        teacher,
    )
    initial = tmp_path / "initial.pt"
    with torch.no_grad():
        [m for m in actor.modules() if isinstance(m, torch.nn.Linear)][-1].bias.add_(0.2)
    torch.save(
        dict(actor=actor.state_dict(), inference_spec=spec.record(), output_contract=contract),
        initial,
    )
    states = np.zeros((60, 31), np.float32)
    states[:, 4] = -1
    states[:, 22] = 0.25 / 4
    states[:, 24] = 0.68
    states[:, [25, 28]] = 1
    data = tmp_path / "teacher_states.npz"
    write_npz(
        data,
        dict(
            states=states,
            episodes=np.repeat(np.arange(12), 5),
            roles=np.repeat(["train", "development", "holdout"], 20),
        ),
    )
    dataset = tmp_path / "anchors.json"
    create_view(dataset, [ref(data, collection_id="anchors")])
    cases = [
        dict(
            name=name,
            scenario=name,
            duration_s=6,
            score_window_s=[4, 6],
            commands=[[0, 0.25, 0, 0.34]],
            events=[],
        )
        for name in ("one", "two")
    ]
    case_path = tmp_path / "cases.json"
    write_json(
        case_path, dict(cases=cases, teacher_by_scenario={"one": "teacher", "two": "teacher"})
    )
    converter = tmp_path / "converter_identity.py"
    converter.write_text("# provenance fixture, never imported\n")
    template = tmp_path / "template.c"
    template.write_text("const ai_u64 s_tjb_network_weights_array_u64[24867] = {\n};\n")
    relative = dict(
        vx_MAE_additive_mps=0.08,
        yaw_MAE_additive_rad_s=0.15,
        dq_hf_factor=1.25,
        dq_hf_additive_rad_s=0.005,
        dq_full_factor=1.25,
        dq_full_additive_rad_s=0.05,
        recovery_delay_additive_s=0.5,
    )
    domain = dict(
        version="motion_observable_teacher_domain_v1",
        role="core_vm1",
        reference_height_m=0.34,
        command_tolerance=1e-6,
        core_max_vx_mps=1,
        quiet_gyro_rad_s=0.25,
        quiet_leg_dq_rad_s=0.25,
        quiet_wheel_dq_rad_s=5,
        quiet_tilt_rad=0.04,
    )
    iteration = dict(
        version="motion_iterative_distillation_v1",
        cases=ref(case_path),
        core_teachers=["teacher"],
        plant=dict(motion_vm1_contract=dict(path="unused", sha256="a" * 64)),
        gates=dict(support_force_N=2, dual_support_fraction=0.6, support_fraction_comparison="gt"),
        relative_gates=relative,
        max_blocks=max_blocks,
        patience=2,
        resources=dict(
            workers=2,
            cases_per_probe=1,
            diagnostic_wall_s=60,
            diagnostic_output_bytes=8 * 2**20,
            fit_wall_s=120,
            fit_output_bytes=64 * 2**20,
            minimum_free_bytes=1,
        ),
        seeds=dict(
            train_start=101,
            fit_start=201,
            development=301,
            final=[401, 402],
            stress=dict(seed=403, ages_ms=[0, 30], scenarios=["one"]),
            sealed=[501],
        ),
        sampling={c["scenario"]: [[0, 6, 60]] for c in cases},
        observation_envelopes=dict(
            teacher=dict(version="teacher_observation_box_v1", lower=[-10] * 31, upper=[10] * 31)
        ),
        export=dict(
            onnx=True, golden_per_scenario=3, converter=ref(converter), C_template=ref(template)
        ),
    )
    supervision = SupervisionConfig.from_record(
        dict(
            teachers=[
                dict(
                    name="teacher",
                    path=str(teacher),
                    sha256=file_sha256(teacher),
                    inference=spec.record(),
                    labels=dict(kind="motion_contract", contract=contract),
                    observation_domain=domain,
                )
            ],
            student=spec.record(),
            student_labels=dict(kind="motion_contract", contract=contract),
            dataset=ref(dataset, kind="episode_dataset_view_v1"),
            initial_student=ref(initial),
            phases=[
                dict(operation="label"),
                dict(operation="fit", rounds=rounds),
                dict(operation="compare"),
            ],
            batch_size=32,
            iteration=iteration,
        )
    )
    job = load_job_config(ROOT / "configs/jobs/motion_supported015_dqgain.json")
    return dataclasses.replace(
        job,
        algorithm="distillation",
        assets={},
        backend="cpu",
        runtime=dataclasses.replace(job.runtime, device="cpu"),
        action=dataclasses.replace(
            job.action, version=contract["action_version"], leg_scale_rad=0.5, wheel_scale_rad_s=80
        ),
        model=dataclasses.replace(
            job.model, actor_hidden_dims=hidden, action_version=contract["action_version"]
        ),
        limits=dataclasses.replace(
            job.limits, chain_wall_s=None, smoke_updates=0, formal_updates=0
        ),
        supervision=supervision,
    )


def context(job, tmp_path):
    directory = create_run(job, runs_root=tmp_path / "runs", run_id="managed")
    budget = Budget.create(
        directory / "budget.json",
        smoke_updates=0,
        formal_updates=0,
        distillation=True,
        distill_rounds=job.supervision.rounds,
    )
    output = directory / "attempt"
    output.mkdir()
    budget.reserve("attempt", "distill", output)
    store = RunStateStore(directory)
    store.create(run_id=directory.name, owner=dict(pid=os.getpid()), stage="distill")
    store.claim(pid=os.getpid(), attempt_id="attempt", stage="distill")
    ctx = NS(
        run_dir=directory,
        output=output,
        budget=budget,
        attempt_id="attempt",
        store=store,
        refs=ModelIndex(directory.parent / "models.json"),
    )

    def complete(progress):
        budget.charge_rounds("attempt", output, rounds=1)
        budget.charge_resources("attempt", output, supervised_updates=progress["optimizer_steps"])
        store.update(rounds_used=progress["round"])

    def saved(progress):
        store.update(
            latest_model=dict(checkpoint=progress["latest_path"], sha256=progress["latest_sha256"])
        )

    return ctx, complete, saved


class ScriptedDiagnostics:
    def __init__(self, *, latest_passes=False):
        self.paths = []
        self.latest_passes = latest_passes

    def run(self, paths, *, stop_requested, stop_file, on_result):
        for path in paths:
            if stop_requested():
                return
            self.paths.append(str(path))
            cfg = read_json(path)
            output = Path(cfg["output"])
            output.mkdir()
            teacher = Path(cfg["actor"]["path"]).name == "teacher.pt"
            passed = (
                teacher or self.latest_passes and "distillation_latest.pt" in cfg["actor"]["path"]
            )
            results = []
            for case in cfg["cases"]:
                folder = output / case["name"]
                folder.mkdir()
                x = np.zeros((60, 31), np.float32)
                x[:, 4] = -1
                x[:, 22] = 0.25 / 4
                x[:, 24] = 0.68
                x[:, [25, 28]] = 1
                # One out-of-domain state proves that UNKNOWN stays out of BC.
                if case["role"] == "train":
                    x[0, 0] = 50
                trace = dict(
                    time=np.arange(60, dtype=np.float32) * 0.01 + 0.001,
                    observation=x,
                    policy_sample=np.ones(60, bool),
                    q=np.zeros((60, 6), np.float32),
                    dq=np.zeros((60, 6), np.float32),
                )
                write_npz(folder / "trace.npz", trace)
                results.append(
                    dict(
                        case=case,
                        teacher_eligible=passed,
                        full_episode_dual_support_fraction=1.0,
                        termination=None,
                        completed=True,
                        initial_state=dict(seed=case["seed"], fixed_plant="fixture"),
                        vx_MAE_mps=0.1 if passed else 0.5,
                        yaw_MAE_rad_s=0,
                        dq_band10_40_RMS_rad_s=[0] * 4,
                        dq_full_RMS_rad_s=[0] * 4,
                        events=[],
                        **(
                            {"capability": {"passed": passed, "checks": {"quality": passed}}}
                            if "capability" in case
                            else {}
                        ),
                        trace_sha256=file_sha256(folder / "trace.npz"),
                    )
                )
            value = dict(
                results=results,
                physics_steps=7,
                all_cases_executed=True,
                protocol_sha256=file_sha256(path),
            )
            write_json(output / "result.json", value)
            on_result(path, value)


def test_unlimited_BC_and_absolute_physical_receipts_are_not_refunded_or_recharged(tmp_path):
    budget = Budget.create(
        tmp_path / "budget.json", smoke_updates=0, formal_updates=0, distillation=True
    )
    budget.reserve("one", "distill", tmp_path / "one")
    budget.charge_rounds("one", tmp_path / "one", rounds=100)
    budget.account_resources("one", tmp_path / "one", "episode", physical_steps=20)
    budget.account_resources("one", tmp_path / "one", "episode", physical_steps=20)
    budget.finalize("one", tmp_path / "one", "STOPPED_BOUNDED")
    budget.reserve("two", "distill", tmp_path / "two")
    budget.account_resources("two", tmp_path / "two", "episode", physical_steps=25)
    assert budget.used()["distill"] == 100 and budget.limits()["distill"] is None
    assert read_json(budget.path)["resources_used"]["physical_steps"] == 25
    with pytest.raises(BudgetError, match="backwards"):
        budget.account_resources("two", tmp_path / "two", "episode", physical_steps=24)


def test_core_task_loss_rejected_and_ties_keep_incumbent():
    def row(name, passed=True, error=0.1):
        return dict(
            case=dict(
                scenario=name,
                seed=1,
                role="development",
                duration_s=6,
                score_window_s=[4, 6],
                commands=[],
                events=[],
            ),
            teacher_eligible=passed,
            full_episode_dual_support_fraction=1.0,
            initial_state={"same": True},
            vx_MAE_mps=error,
            yaw_MAE_rad_s=0,
            dq_band10_40_RMS_rad_s=[0] * 4,
            dq_full_RMS_rad_s=[0] * 4,
        )

    groups = dict(core="core", new="new")
    teachers = {s: row(s) for s in groups}
    relative = dict(
        vx_MAE_additive_mps=0.08,
        yaw_MAE_additive_rad_s=0.15,
        dq_hf_factor=1.25,
        dq_hf_additive_rad_s=0.005,
        dq_full_factor=1.25,
        dq_full_additive_rad_s=0.05,
        recovery_delay_additive_s=0.5,
    )
    old = compare(dict(core=row("core"), new=row("new", False)), teachers, groups, relative)
    bad = compare(dict(core=row("core", False), new=row("new")), teachers, groups, relative)
    assert choose(old, bad)["core_task_loss"] and not choose(old, bad)["replaced"]
    assert not choose(old, old)["replaced"]


def test_recipe_preserves_old_identity_and_rejects_split_or_gate_changes(tmp_path):
    job = fixture_job(tmp_path)
    old = dataclasses.replace(job.supervision, iteration=None)
    assert "iteration" not in old.record()
    assert SupervisionConfig.from_record(old.record()) == old
    cfg = copy.deepcopy(job.supervision.iteration)
    cfg["seeds"]["final"][0] = cfg["seeds"]["development"]
    with pytest.raises(ValueError, match="Distinct"):
        dataclasses.replace(job.supervision, iteration=cfg)
    cfg = copy.deepcopy(job.supervision.iteration)
    cfg["gates"]["support_fraction_comparison"] = "ge"
    with pytest.raises(ValueError, match="60 percent"):
        dataclasses.replace(job.supervision, iteration=cfg)
    assert job.supervision.rounds is None
    assert job.supervision.plan()["iteration"]["scenarios"] == 2
    cfg = copy.deepcopy(job.supervision.iteration)
    cfg["sampling"].pop("two")
    with pytest.raises(ValueError, match="sampling windows"):
        dataclasses.replace(job.supervision, iteration=cfg).plan()


def test_unused_teacher_adapters_preserve_legacy_identity_and_active_adapter_is_bound(tmp_path):
    recipe = fixture_job(tmp_path).supervision
    record = recipe.record()
    assert all(
        "observation_adapter" not in t and "action_adapter" not in t for t in record["teachers"]
    )
    explicit = copy.deepcopy(record)
    explicit["teachers"][0].update(observation_adapter=None, action_adapter=None)
    assert semantic_identity(SupervisionConfig.from_record(explicit)) == semantic_identity(recipe)
    explicit["teachers"][0]["observation_adapter"] = "jump37_to_motion31_v1"
    adapted = SupervisionConfig.from_record(explicit)
    assert adapted.record()["teachers"][0]["observation_adapter"] == "jump37_to_motion31_v1"
    assert semantic_identity(adapted) != semantic_identity(recipe)


def test_CLI_iteration_dry_run_neither_submits_nor_loads_a_model(tmp_path, monkeypatch, capsys):
    from native_stand import cli
    from native_stand.experiments import owner

    job = fixture_job(tmp_path)
    monkeypatch.setattr(cli, "load_job_config", lambda path: job)
    monkeypatch.setattr(owner, "submit", lambda *a, **k: pytest.fail("dry-run submitted a worker"))
    monkeypatch.setattr(
        owner, "DiagnosticPool", lambda *a: pytest.fail("dry-run created diagnostics")
    )
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("dry-run loaded weights"))
    assert (
        cli.main(["distill", "--config", str(tmp_path / "recipe.json"), "--dry-run", "--json"]) == 0
    )
    import json

    result = json.loads(capsys.readouterr().out)
    assert (
        result["supervised_rounds"] is None and not result["writes"] and not result["starts_engine"]
    )
    assert result["iteration"]["scenarios"] == 2


def test_CUDA_identity_accepts_torch_UUID_without_prefix_but_refuses_a_different_GPU(
    tmp_path, monkeypatch
):
    from native_stand.experiments.iterative_supervision import preflight
    from native_stand.simulation import motion_vm1_plant

    job = fixture_job(tmp_path)
    identifier = "e704e7d4-2965-4712-9759-ba6b9910bd72"
    job = dataclasses.replace(
        job,
        runtime=dataclasses.replace(job.runtime, device="cuda:0"),
        assets=dict(physical_gpu_uuid="GPU-" + identifier),
    )
    monkeypatch.setattr(motion_vm1_plant, "load_contract", lambda ref: {})
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: NS(uuid=identifier))
    preflight(job)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: NS(uuid="another-physical-device")
    )
    with pytest.raises(ValueError, match="CUDA mapping differs"):
        preflight(job)


@pytest.mark.parametrize("response_version", [None, "motion_local_response_gravity_tangent_v2"])
def test_own_state_reteaching_plateau_and_no_final_leakage(tmp_path, response_version):
    job = fixture_job(tmp_path)
    if response_version:
        job = dataclasses.replace(
            job,
            supervision=dataclasses.replace(
                job.supervision,
                loss=dict(
                    kind="motion_physical_huber",
                    leg_scale_rad=0.05,
                    wheel_scale_rad_s=10,
                    sensitivity=dict(
                        version=response_version,
                        weight=0.04,
                        directions=4,
                        finite_step=0.001,
                        batch_size=16,
                    ),
                ),
            ),
        )
    ctx, completed, saved = context(job, tmp_path)
    runner = ScriptedDiagnostics()
    done = execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    assert done
    state = read_json(ctx.run_dir / "iteration/state.json")
    assert state["status"] == "PLATEAU_REVIEW" and state["completed_blocks"] == 2
    assert state["best"]["sha256"] == job.supervision.initial_student["sha256"]
    assert ctx.budget.used()["distill"] == 4
    assert ctx.store.read()["updates_used"] == 0 and ctx.store.read()["rounds_used"] == 4
    latest = torch.load(ctx.store.read()["latest_model"]["checkpoint"], weights_only=False)
    assert latest["round"] == 4 and latest["optimizer"]["state"]
    assert latest["supervision_identity"] != semantic_identity(job.supervision)
    assert not (ctx.run_dir / "iteration/candidate_freeze.json").exists()
    assert all(
        c["case"]["role"] != "holdout"
        for path in runner.paths
        for c in read_json(Path(read_json(path)["output"]) / "result.json")["results"]
    )
    admission = read_json(ctx.run_dir / "iteration/block_001/admission.json")
    assert all(r["UNKNOWN"] == 1 for r in admission["episodes"])
    with np.load(
        ctx.run_dir / "iteration/block_001/supervision/phase_000_label/labels.npz"
    ) as data:
        assert (data["teacher_owner"][~data["valid"]] == -1).all()
        assert np.isnan(data["teacher_actions"][~data["valid"]]).all()
        if response_version:
            assert np.isnan(data["teacher_response"][~data["valid"]]).all()
            assert np.isfinite(data["teacher_response"][data["valid"]]).all()


def test_dagger_replay_preserves_separate_mass_for_same_scenario_across_runs(tmp_path):
    job = fixture_job(tmp_path, max_blocks=2, rounds=1)
    previous = read_json(job.supervision.dataset["path"])
    historic = tmp_path / "old_student_trace.npz"
    with np.load(previous["sources"][0]["path"], allow_pickle=False) as anchors:
        write_npz(historic, dict(states=anchors["states"][:5]))
    weighted = tmp_path / "weighted_replay.json"
    create_view(
        weighted,
        [
            *previous["sources"],
            ref(
                historic,
                collection_id="iteration1:one",
                episode_id=0,
                role="train",
                training_weight=4,
            ),
        ],
        previous=previous,
    )
    job = dataclasses.replace(
        job,
        supervision=dataclasses.replace(
            job.supervision,
            dataset=ref(weighted, kind="episode_dataset_view_v1"),
            iteration={**job.supervision.iteration, "min_blocks": 2},
        ),
    )
    ctx, completed, saved = context(job, tmp_path)
    runner = ScriptedDiagnostics()
    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    root = ctx.run_dir / "iteration"
    assert ctx.budget.used()["distill"] == 2
    with np.load(root / "block_002/supervision/phase_000_label/labels.npz") as labels:
        weights = labels["sampling_weight"]
        keys = labels["physical_episode_keys"]
        historical = "iteration1:one:0"
        fresh = [
            next(
                r["physical_episode_key"]
                for r in read_json(root / f"block_{b:03d}/admission.json")["episodes"]
                if r["scenario"] == "one"
            )
            for b in (1, 2)
        ]
        assert len({historical, *fresh}) == 3
        for key, mass in zip([historical, *fresh], (4.0, 1.0, 1.0), strict=True):
            valid = (keys == key) & labels["valid"]
            assert valid.any() and (labels["roles"][valid] == "train").all()
            assert np.isclose(weights[valid].sum(), mass)


def test_stop_resume_preserves_Adam_split_and_does_not_repeat_collected_physics(tmp_path):
    job = fixture_job(tmp_path)
    ctx, completed, saved = context(job, tmp_path)
    runner = ScriptedDiagnostics()
    assert not execute(
        job,
        ctx,
        stop_requested=lambda: ctx.budget.used()["distill"] >= 1,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    first_paths = list(runner.paths)
    logical = read_json(ctx.run_dir / "run.json")["logical_run_id"]
    recovery = resume_preflight(job, ctx.run_dir, 1, logical)
    assert recovery["checkpoint"] == ctx.store.read()["latest_model"]["checkpoint"]
    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    assert len(set(runner.paths)) == len(runner.paths)
    assert set(first_paths) <= set(runner.paths)
    assert read_json(ctx.budget.path)["resources_used"]["physical_steps"] == 7 * len(runner.paths)
    assert ctx.budget.used()["distill"] == 4
    with pytest.raises(ValueError, match="terminal"):
        resume_preflight(job, ctx.run_dir, 4, logical)


def test_frozen_final_and_real_export_choose_latest_not_offline_loss(tmp_path):
    pytest.importorskip("onnx")
    job = fixture_job(tmp_path, max_blocks=2, rounds=1, width=256)
    ctx, completed, saved = context(job, tmp_path)
    runner = ScriptedDiagnostics(latest_passes=True)
    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    state = read_json(ctx.run_dir / "iteration/state.json")
    assert state["status"] == "ACCEPTED_LIMITED_MUJOCO"
    assert "distillation_latest.pt" in state["best"]["path"]
    assert state["completed_blocks"] == 1 and ctx.budget.used()["distill"] == 1
    freeze = read_json(ctx.run_dir / "iteration/candidate_freeze.json")
    assert freeze["actor"] == state["best"] and freeze["final_feedback_for_selection"] is False
    final = read_json(ctx.run_dir / "iteration/independent_final.json")
    assert final["accepted"] and not final["feedback_used_for_training_or_selection"]
    assert (ctx.run_dir / "deployment/actor.onnx").exists()
    review = read_json(ctx.run_dir / "iteration/deployment_review/report.json")
    assert review["weight_bytes"] == 198936 and review["max_abs_errors"]["header"] == 0
    assert review["hardware"] == "NOT_RUN" and not review["firmware_modified"]
    assert review["samples"] == 6
    before = len(runner.paths)
    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    assert len(runner.paths) == before and ctx.budget.used()["distill"] == 1


def test_predeclared_dagger_block_precedes_freeze_when_incumbent_already_passes(tmp_path):
    pytest.importorskip("onnx")
    job = fixture_job(tmp_path, max_blocks=1, rounds=1, width=256)
    cfg = {**job.supervision.iteration, "min_blocks": 1}
    teacher = job.supervision.teachers[0]
    incumbent = dict(path=teacher.path, sha256=teacher.sha256)
    job = dataclasses.replace(
        job,
        supervision=dataclasses.replace(job.supervision, iteration=cfg, initial_student=incumbent),
    )
    ctx, completed, saved = context(job, tmp_path)
    runner = ScriptedDiagnostics(latest_passes=True)
    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    root = ctx.run_dir / "iteration"
    assert read_json(root / "comparisons/baseline.json")["all_passed"]
    assert read_json(root / "block_001/admission.json")["episodes"]
    assert read_json(root / "candidate_freeze.json")["actor"]["sha256"] == teacher.sha256
    assert ctx.budget.used()["distill"] == 1
    roles = [read_json(path)["cases"][0]["role"] for path in runner.paths]
    assert roles.index("train") < roles.index("holdout")


def test_partial_diagnostic_is_preserved_then_retried_with_new_identity(tmp_path):
    charged = []
    protocol = dict(cases=[1])
    path, result = plan_attempt(
        tmp_path, "episode", protocol, account=lambda key, n: charged.append((key, n))
    )
    assert result is None
    output = Path(read_json(path)["output"])
    output.mkdir()
    write_json(output / "progress.json", dict(physics_steps=3, completed=False))
    second, _ = plan_attempt(
        tmp_path, "episode", protocol, account=lambda key, n: charged.append((key, n))
    )
    assert second != path and output.exists() and charged[-1][1] == 3
    write_json(
        second.with_suffix(".process.json"), dict(pid=1, start_ticks="not-current", finished=False)
    )
    partial = Path(read_json(second)["output"])
    partial.mkdir()
    write_json(partial / "progress.json", dict(physics_steps=4, completed=False))
    with pytest.raises(ValueError, match="exact final physical counter"):
        plan_attempt(tmp_path, "episode", protocol, account=lambda key, n: None)


def test_preflight_rejects_missing_partition_before_any_physics(tmp_path, monkeypatch):
    from native_stand.experiments.iterative_supervision import preflight

    job = fixture_job(tmp_path)
    monkeypatch.setattr("native_stand.simulation.motion_vm1_plant.load_contract", lambda _: {})
    monkeypatch.setattr("native_stand.artifacts.dataset.expand_sources", lambda _: [{}])
    monkeypatch.setattr(
        "native_stand.artifacts.dataset.read_source",
        lambda _: {"roles": np.array(["train", "development"])},
    )
    with pytest.raises(ValueError, match="before physical collection"):
        preflight(job)


def test_capability_stages_expand_cumulatively_before_any_final(tmp_path):
    from native_stand.experiments.iterative_supervision import Iteration

    job = fixture_job(tmp_path, max_blocks=1, rounds=1)
    manifest = read_json(job.supervision.iteration["cases"]["path"])
    for c in manifest["cases"]:
        c["capability"] = dict(
            version="motion_capability_acceptance_v2",
            ability="M01" if c["scenario"] == "one" else "M07",
            mode="stand" if c["scenario"] == "one" else "height",
            limits=dict(roll_peak_rad=0.1),
        )
    manifest["stages"] = [
        dict(name="base", scenarios=["one"]),
        dict(name="height", scenarios=["two"]),
    ]
    p = tmp_path / "staged_cases.json"
    write_json(p, manifest)
    cfg = copy.deepcopy(job.supervision.iteration)
    cfg["cases"] = ref(p)
    job = dataclasses.replace(job, supervision=dataclasses.replace(job.supervision, iteration=cfg))
    ctx, complete, saved = context(job, tmp_path)
    flow = Iteration(job, ctx, lambda: False, complete, saved, ScriptedDiagnostics())
    assert [c["scenario"] for c in flow.cases] == ["one"]
    with pytest.raises(ValueError, match="all capability stages"):
        flow.final()
    flow.state["matrix_stage"] = 1
    flow.activate_stage()
    assert [c["scenario"] for c in flow.cases] == ["one", "two"]
    assert flow.groups == dict(one="core", two="new")
    flow.save("expanded")
    restored = Iteration(job, ctx, lambda: False, complete, saved, ScriptedDiagnostics())
    assert len(restored.cases) == 2 and restored.state["matrix_stage"] == 1


def test_staged_manifest_cannot_drop_or_duplicate_a_required_ability(tmp_path):
    from native_stand.experiments.iterative_supervision import _manifest

    job = fixture_job(tmp_path)
    m = read_json(job.supervision.iteration["cases"]["path"])
    m["stages"] = [dict(name="base", scenarios=["one"])]
    p = tmp_path / "bad_stages.json"
    write_json(p, m)
    cfg = copy.deepcopy(job.supervision.iteration)
    cfg["cases"] = ref(p)
    recipe = dataclasses.replace(job.supervision, iteration=cfg)
    with pytest.raises(ValueError, match="every scenario"):
        _manifest(recipe)


def test_source_gap_does_not_prevent_useful_BC_or_allow_acceptance(tmp_path):
    job = fixture_job(tmp_path, max_blocks=1, rounds=1)
    manifest = read_json(job.supervision.iteration["cases"]["path"])
    for c in manifest["cases"]:
        c["capability"] = dict(
            version="motion_capability_acceptance_v2",
            ability="M03",
            mode="spin",
            limits=dict(speed_peak_mps=1),
        )
    manifest["stages"] = [dict(name="base", scenarios=["one", "two"])]
    p = tmp_path / "gap_stages.json"
    write_json(p, manifest)
    cfg = copy.deepcopy(job.supervision.iteration)
    cfg["cases"] = ref(p)
    job = dataclasses.replace(job, supervision=dataclasses.replace(job.supervision, iteration=cfg))
    ctx, complete, saved = context(job, tmp_path)

    class GapDiagnostics(ScriptedDiagnostics):
        def run(self, paths, **kwargs):
            def result(path, value):
                protocol = read_json(path)
                if Path(protocol["actor"]["path"]).name == "teacher.pt":
                    value["results"][0]["teacher_eligible"] = False
                    value["results"][0]["capability"]["passed"] = False
                    write_json(Path(protocol["output"]) / "result.json", value)
                kwargs["on_result"](path, value)

            return super().run(paths, **{**kwargs, "on_result": result})

    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=complete,
        on_round_saved=saved,
        runner=GapDiagnostics(latest_passes=True),
    )
    assert ctx.budget.used()["distill"] == 1
    assert read_json(ctx.run_dir / "iteration/source_gaps.json")["acceptance_blocked"]
    assert not read_json(ctx.run_dir / "iteration/summary.json")["capability_accepted"]
    assert not (ctx.run_dir / "iteration/candidate_freeze.json").exists()


def test_qualified_scope_keeps_failed_teacher_rows_without_demanding_student_exceeds_them(tmp_path):
    job = fixture_job(tmp_path)
    scripted = ScriptedDiagnostics(latest_passes=True)
    ctx, completed, saved = context(job, tmp_path)
    from native_stand.experiments.iterative_supervision import Iteration

    flow = Iteration(job, ctx, lambda: False, completed, saved, scripted)
    old = flow.comparison(
        "old", flow.state["best"], job.supervision.iteration["seeds"]["development"], "development"
    )
    students = {r["scenario"]: copy.deepcopy(r["student"]) for r in old["rows"]}
    teachers = {r["scenario"]: copy.deepcopy(r["teacher"]) for r in old["rows"]}
    groups = {r["scenario"]: "core" for r in old["rows"]}
    teachers["two"]["teacher_eligible"] = False
    students["two"]["teacher_eligible"] = True
    relative = {
        **job.supervision.iteration["relative_gates"],
        "acceptance_scope": "teacher_qualified_only_v1",
        "minimum_teacher_coverage_fraction": 0.5,
    }
    before = compare(students, teachers, groups, relative)
    students["one"] = copy.deepcopy(teachers["one"])
    students["two"]["teacher_eligible"] = False
    after = compare(students, teachers, groups, relative)
    assert after["all_passed"] and after["counts"]["required_conditions"] == 1
    assert not next(r for r in after["rows"] if r["scenario"] == "two")["required"]
    assert choose(before, after)["replaced"] and not choose(before, after)["core_task_loss"]
    assert not compare(
        students, teachers, groups, {**relative, "minimum_teacher_coverage_fraction": 0.75}
    )["all_passed"]
    teachers["one"]["teacher_eligible"] = False
    empty = compare(students, teachers, groups, relative)
    assert not empty["all_passed"] and not empty["coverage_passed"]
    with pytest.raises(ValueError, match="qualification differs"):
        choose(after, empty)


def three_teacher_job(tmp_path, *, max_blocks=1, rounds=1, width=256):
    job = fixture_job(tmp_path, max_blocks=max_blocks, rounds=rounds, width=width)
    common = dict(
        version="motion_replication_teacher_domain_v3",
        reference_height_m=0.34,
        command_tolerance=1e-5,
        core_forward_mps=1.0,
        core_reverse_mps=1.0,
        spin_max_yaw_rad_s=2.0,
        quiet_c0_enabled=True,
        quiet_gyro_rad_s=0.25,
        quiet_leg_dq_rad_s=0.25,
        quiet_wheel_dq_rad_s=5.0,
        quiet_tilt_rad=0.04,
    )
    domains = {
        name: dict(common, role=role)
        for name, role in [("vM1", "core_vm1"), ("C0", "quiet_c0"), ("u2200", "new_u2200")]
    }
    original = job.supervision.teachers[0]
    teachers = tuple(
        dataclasses.replace(original, name=name, observation_domain=domain)
        for name, domain in domains.items()
    )
    cfg = copy.deepcopy(job.supervision.iteration)
    cfg["core_teachers"] = ["vM1", "C0"]
    cfg["seeds"]["stress"]["scenarios"] = ["one", "two"]
    cfg["observation_envelopes"] = {
        name: copy.deepcopy(next(iter(cfg["observation_envelopes"].values()))) for name in domains
    }
    cfg["teacher_selection"] = dict(
        version="motion_teacher_route_qualification_v1",
        seed=5001,
        scenarios=["one", "two"],
        mandatory=["one"],
        routes=[dict(name="declared", domains=domains)],
    )
    cfg["relative_gates"].update(
        acceptance_scope="teacher_qualified_only_v1", minimum_teacher_coverage_fraction=0.5
    )
    manifest = read_json(cfg["cases"]["path"])
    manifest["teacher_by_scenario"] = {name: "vM1" for name in ("one", "two")}
    p = tmp_path / "qualified_cases.json"
    write_json(p, manifest)
    cfg["cases"] = ref(p)
    job = dataclasses.replace(
        job, supervision=dataclasses.replace(job.supervision, teachers=teachers, iteration=cfg)
    )
    return job


def test_three_teacher_selection_reuses_receipts_and_training_skips_unqualified_sources(tmp_path):
    from native_stand.experiments.iterative_supervision import Iteration

    pytest.importorskip("onnx")
    job = three_teacher_job(tmp_path)
    cfg = job.supervision.iteration
    ctx, complete, saved = context(job, tmp_path)

    class QualifyingDiagnostics(ScriptedDiagnostics):
        def run(self, paths, **kwargs):
            def result(path, value):
                cfg = read_json(path)
                source = (
                    Path(cfg["actor"]["path"]).name == "teacher.pt"
                    or "routing_teachers" in cfg["actor"]
                )
                if source:
                    for row in value["results"]:
                        row["teacher_eligible"] = row["case"]["scenario"] == "one"
                write_json(Path(cfg["output"]) / "result.json", value)
                kwargs["on_result"](path, value)

            return super().run(paths, **{**kwargs, "on_result": result})

    runner = QualifyingDiagnostics(latest_passes=True)
    flow = Iteration(job, ctx, lambda: False, complete, saved, runner)
    assert flow.select_teacher_route()
    receipt = read_json(flow.root / "teacher_selection.json")
    assert set(receipt["sources"]) == {"vM1", "C0", "u2200"}
    assert not receipt["student_scores_used"] and receipt["mandatory_passed"]
    count = len(runner.paths)
    physics = read_json(ctx.budget.path)["resources_used"]["physical_steps"]
    restored = Iteration(job, ctx, lambda: False, complete, saved, runner)
    assert restored.select_teacher_route()
    assert len(runner.paths) == count
    assert read_json(ctx.budget.path)["resources_used"]["physical_steps"] == physics
    baseline = restored.comparison(
        "qualified_baseline", restored.state["best"], cfg["seeds"]["development"], "development"
    )
    restored.state["best_comparison"] = ref(restored.root / "comparisons/qualified_baseline.json")
    assert baseline["counts"]["source_gap_conditions"] == 1
    assert [c["scenario"] for c in restored.training_cases()] == ["one"]
    restored.block(1)
    training = [read_json(p)["cases"] for p in runner.paths if "train_001" in p]
    assert training and all(c["scenario"] == "one" for rows in training for c in rows)
    assert ctx.budget.used()["distill"] == 1
    assert restored.run()
    final = read_json(restored.root / "independent_final.json")
    assert final["accepted"] and final["acceptance_scope"] == "teacher_qualified_only_v1"
    assert all(gaps == ["two"] for gaps in final["source_gaps"])
    package = read_json(ctx.run_dir / "deployment/manifest.json")
    assert package["execution"]["acceptance_scope"] == "teacher_qualified_only_v1"
    assert any(Path(r["path"]).name == "independent_final.json" for r in package["dependencies"])


class AdaptiveDiagnostics(ScriptedDiagnostics):
    """The challenger learns 'two' but loses protected 'one'; never deploy it."""

    def run(self, paths, **kwargs):
        def result(path, value):
            cfg = read_json(path)
            source = (
                "routing_teachers" in cfg["actor"]
                or Path(cfg["actor"]["path"]).name == "teacher.pt"
            )
            incumbent = Path(cfg["actor"]["path"]).name == "initial.pt"
            for row in value["results"]:
                passed = source or row["case"]["scenario"] == ("one" if incumbent else "two")
                row["teacher_eligible"] = passed
                row["vx_MAE_mps"] = 0.1 if passed else 0.5
                row["capability"] = dict(passed=passed, checks=dict(quality=passed))
            write_json(Path(cfg["output"]) / "result.json", value)
            kwargs["on_result"](path, value)

        return super().run(paths, **{**kwargs, "on_result": result})


def test_fresh_reteaching_replays_evolved_learner_while_protecting_incumbent(tmp_path):
    class FreshDiagnostics(AdaptiveDiagnostics):
        def run(self, paths, **kwargs):
            def result(path, value):
                cfg = read_json(path)
                if Path(cfg["actor"]["path"]).name == "fresh_unfit.pt":
                    for row in value["results"]:
                        row.update(
                            teacher_eligible=False,
                            vx_MAE_mps=0.5,
                            capability=dict(passed=False, checks=dict(quality=False)),
                        )
                    write_json(Path(cfg["output"]) / "result.json", value)
                kwargs["on_result"](path, value)

            return super().run(paths, **{**kwargs, "on_result": result})

    job = fixture_job(tmp_path, max_blocks=2, rounds=1)
    old = job.supervision.initial_student
    learner = tmp_path / "fresh_unfit.pt"
    learner.write_bytes(Path(old["path"]).read_bytes())
    cfg = copy.deepcopy(job.supervision.iteration)
    manifest = read_json(cfg["cases"]["path"])
    for c, name in zip(manifest["cases"], ("M01", "M07"), strict=True):
        c["capability"] = dict(
            version="motion_capability_acceptance_v3",
            ability=name,
            mode="stand",
            limits=dict(roll_peak_rad=0.1),
        )
    manifest.update(
        stages=[dict(name="matrix", scenarios=["one", "two"])],
        reference_policy="observable_teacher_router_v1",
    )
    case_file = tmp_path / "fresh_cases.json"
    write_json(case_file, manifest)
    cfg.update(
        cases=ref(case_file),
        min_blocks=2,
        continuation=dict(
            version="motion_closed_loop_reteaching_v1",
            actor=ref(learner),
            profiles=[
                dict(rounds=1, failed_episode_mass=4, learning_rate=1e-4),
                dict(rounds=1, failed_episode_mass=6, learning_rate=5e-5),
            ],
            max_adaptations=1,
        ),
    )
    cfg["relative_gates"].update(
        acceptance_scope="teacher_qualified_only_v1", minimum_teacher_coverage_fraction=0.75
    )
    job = dataclasses.replace(job, supervision=dataclasses.replace(job.supervision, iteration=cfg))
    ctx, completed, saved = context(job, tmp_path)
    runner = FreshDiagnostics()
    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=completed,
        on_round_saved=saved,
        runner=runner,
    )
    r = ctx.run_dir / "iteration"
    state = read_json(r / "state.json")
    assert (state["completed_blocks"], ctx.budget.used()["distill"]) == (2, 2)
    assert state["best"]["sha256"] == old["sha256"]
    first = read_json(r / "block_001/reteaching.json")
    second = read_json(r / "block_002/reteaching.json")
    assert first["learner"]["path"] == str(learner)
    assert second["learner"]["sha256"] != first["learner"]["sha256"]
    assert second["regressed_core"] == ["one"]
    assert state["decisions"][0]["learner_improved"]
    assert not state["decisions"][0]["improved"] and not (r / "candidate_freeze.json").exists()
    for i, block in enumerate((first, second), 1):
        paths = [p for p in runner.paths if f"/train_{i:03d}/" in p]
        assert paths
        for path in paths:
            protocol = read_json(path)
            assert protocol["actor"]["sha256"] == block["learner"]["sha256"]
            assert all(c["role"] == "train" and c["seed"] == 100 + i for c in protocol["cases"])
    sources = read_json(r / "block_002/dataset.json")["sources"]
    assert any(row.get("scenario") == "one" and row["training_weight"] == 8 for row in sources)


def continuation_job(tmp_path, *, max_blocks=3):
    from native_stand.experiments.iterative_supervision import REFERENCE_FILES, Iteration

    job = three_teacher_job(tmp_path, max_blocks=max_blocks, rounds=2, width=8)
    cfg = copy.deepcopy(job.supervision.iteration)
    manifest = read_json(cfg["cases"]["path"])
    for c in manifest["cases"]:
        c["capability"] = dict(
            version="motion_capability_acceptance_v2",
            ability="M01" if c["scenario"] == "one" else "M07",
            mode="stand" if c["scenario"] == "one" else "height",
            limits=dict(roll_peak_rad=0.1),
        )
    manifest["reference_policy"] = "observable_teacher_router_v1"
    manifest["stages"] = [
        dict(name="base", scenarios=["one"]),
        dict(name="height", scenarios=["two"]),
    ]
    p = tmp_path / "adaptive_cases.json"
    write_json(p, manifest)
    cfg["cases"] = ref(p)
    job = dataclasses.replace(job, supervision=dataclasses.replace(job.supervision, iteration=cfg))
    ctx, complete, saved = context(job, tmp_path / "source")
    runner = AdaptiveDiagnostics()
    flow = Iteration(job, ctx, lambda: False, complete, saved, runner)
    assert flow.select_teacher_route()
    flow.comparison(
        "source_full",
        flow.state["best"],
        cfg["seeds"]["development"],
        "development",
        cases=flow.all_cases,
    )
    root = ROOT / "src/native_stand"
    evidence = tmp_path / "reuse.json"
    ctx.budget.finalize(ctx.attempt_id, ctx.output, "COMPLETED")
    write_json(
        evidence,
        dict(
            version="motion_replication_development_reuse_v1",
            run=ref(ctx.run_dir / "run.json"),
            budget=ref(ctx.run_dir / "budget.json"),
            qualification=ref(flow.root / "teacher_selection.json"),
            comparison=ref(flow.root / "comparisons/source_full.json"),
            engine_sha256={name: file_sha256(root / name) for name in REFERENCE_FILES},
        ),
    )
    actor = tmp_path / "continuation.pt"
    actor.write_bytes(Path(job.supervision.initial_student["path"]).read_bytes())
    # Different deterministic Actor identity; this is an initialization, not a full resume.
    payload = torch.load(actor, weights_only=False)
    payload["actor"][next(iter(payload["actor"]))] += 0.01
    torch.save(payload, actor)
    cfg["patience"] = 1
    cfg["continuation"] = dict(
        version="motion_adaptive_reteaching_v1",
        actor=ref(actor),
        evidence=ref(evidence),
        profiles=[
            dict(rounds=2, failed_episode_mass=4, learning_rate=1e-4),
            dict(rounds=3, failed_episode_mass=9, learning_rate=5e-5),
        ],
        max_adaptations=None,
    )
    return dataclasses.replace(job, supervision=dataclasses.replace(job.supervision, iteration=cfg))


def test_adaptive_workflow_reuses_evidence_resumes_and_keeps_rejected_actor_for_learning(tmp_path):
    job = continuation_job(tmp_path)
    ctx, complete, saved = context(job, tmp_path / "next")
    runner = AdaptiveDiagnostics()
    assert job.supervision.rounds == 9  # a conservative ceiling for varying bounded blocks
    assert not execute(
        job,
        ctx,
        stop_requested=lambda: ctx.budget.used()["distill"] >= 1,
        on_round_complete=complete,
        on_round_saved=saved,
        runner=runner,
    )
    first_paths = list(runner.paths)
    used = read_json(ctx.budget.path)["resources_used"]["physical_steps"]
    assert not any("reference_development" in p or "qualify_" in p for p in first_paths)
    logical = read_json(ctx.run_dir / "run.json")["logical_run_id"]
    recovery = resume_preflight(job, ctx.run_dir, 1, logical)
    boundary = torch.load(recovery["checkpoint"], weights_only=False)
    assert boundary["optimizer"]["state"] and boundary["labels"]["sampling"] == "episode_mass_v1"
    assert execute(
        job,
        ctx,
        stop_requested=lambda: False,
        on_round_complete=complete,
        on_round_saved=saved,
        runner=runner,
    )
    state = read_json(ctx.run_dir / "iteration/state.json")
    assert state["status"] == "BLOCK_LIMIT" and state["completed_blocks"] == 3
    assert state["adaptations"] == 3 and state["matrix_stage"] == 1
    assert state["best"]["sha256"] == job.supervision.initial_student["sha256"]
    assert (
        state["learner"]["sha256"] == job.supervision.iteration["continuation"]["actor"]["sha256"]
    )
    assert ctx.budget.used()["distill"] == 7  # 2 + 3 + 2; the stopped round is charged once
    assert ctx.store.read()["updates_used"] == 0
    assert len(runner.paths) == len(set(runner.paths)) and used < 7 * len(runner.paths)
    assert read_json(ctx.budget.path)["resources_used"]["physical_steps"] == 7 * len(runner.paths)
    for p in runner.paths:
        record = read_json(p)
        assert all(c["role"] != "holdout" for c in record["cases"])
        if "offline_best" in p or "latest_full" in p:
            assert {c["scenario"] for c in record["cases"]} <= {"one", "two"}
    first = read_json(ctx.run_dir / "iteration/block_001/reteaching.json")
    second = read_json(ctx.run_dir / "iteration/block_002/reteaching.json")
    assert first["profile"] != second["profile"] and first["focus"] == second["focus"] == "base"
    assert read_json(ctx.run_dir / "iteration/block_003/reteaching.json")["focus"] == "height"
    view = read_json(ctx.run_dir / "iteration/block_001/dataset.json")
    assert {s["training_weight"] for s in view["sources"]} >= {1, 2, 4}
    labels = ctx.run_dir / "iteration/block_001/supervision/phase_000_label/labels.npz"
    with np.load(labels) as data:
        assert set(data["roles"]) == {"train", "development", "holdout"}
        assert (data["sampling_weight"] > 0).all()
        assert (data["teacher_owner"][~data["valid"]] == -1).all()
        for episode in set(data["physical_episode_keys"]):
            selected = (data["physical_episode_keys"] == episode) & data["valid"]
            assert any(
                np.isclose(data["sampling_weight"][selected].sum(), mass) for mass in (1, 2, 4)
            )
    assert not (ctx.run_dir / "iteration/candidate_freeze.json").exists()


@pytest.mark.parametrize("defect", ["holdout", "engine", "trace", "teacher"])
def test_development_reuse_rejects_changed_contract_or_final_feedback(tmp_path, defect):
    from native_stand.experiments.iterative_supervision import continuation_evidence

    job = continuation_job(tmp_path)
    cfg = copy.deepcopy(job.supervision.iteration)
    option = cfg["continuation"]
    evidence = read_json(option["evidence"]["path"])
    if defect == "holdout":
        path = Path(evidence["comparison"]["path"])
        value = read_json(path)
        value["role"] = "holdout"
        write_json(path, value)
        evidence["comparison"] = ref(path)
    elif defect == "engine":
        evidence["engine_sha256"][next(iter(evidence["engine_sha256"]))] = "0" * 64
    elif defect == "trace":
        row = read_json(evidence["comparison"]["path"])["rows"][0]["teacher"]
        Path(row["trace"]).write_bytes(b"changed")
    else:
        cfg["relative_gates"]["vx_MAE_additive_mps"] += 0.01
    write_json(option["evidence"]["path"], evidence)
    option["evidence"] = ref(option["evidence"]["path"])
    recipe = dataclasses.replace(job.supervision, iteration=cfg)
    with pytest.raises(ValueError, match="identity differs|consumer changed|trace identity"):
        continuation_evidence(recipe)
