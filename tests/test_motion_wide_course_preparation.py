"""Complete 050 course preparation preserves state and cannot mint training credit."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_motion_spin_branches import equal_tree
from test_motion_turn_focus_recipe import prepared_fixture

from native_stand.artifacts.branch_initialization import CONTINUED_COURSE, require_allocated
from native_stand.artifacts.checkpoint import save_full
from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json
from native_stand.simulation.isaac.motion_backend import _resolve_source, validate_job
from native_stand.tasks.motion import downhill
from native_stand.tasks.motion.branch_state import confirmation_execution_identity
from native_stand.tasks.motion.spec import WIDE_OUTPUT_VERSION, build_task

FROZEN_TEST_SCOPE = "PORTABLE"


def prepared_wide(tmp_path):
    job, source, obs = prepared_fixture(tmp_path)
    contract = copy.deepcopy(source["output_contract"])
    contract.update(action_version=WIDE_OUTPUT_VERSION, leg_halfwidth_rad=0.5)
    write_json(job.assets["output_contract"], contract)
    source.update(action_version=WIDE_OUTPUT_VERSION, output_contract=contract)
    sigma = torch.tensor([0.04, 0.04, 0.025, 0.04, 0.04, 0.025])
    source["std"] = sigma
    source["actor"]["log_std"] = sigma.log()
    source["source_anchor_actor"]["log_std"] = sigma.log()
    save_full(job.initialization.checkpoint, source)
    job = replace(
        job,
        action=replace(job.action, version=WIDE_OUTPUT_VERSION, leg_scale_rad=0.5),
        model=replace(job.model, action_version=WIDE_OUTPUT_VERSION),
        initialization=replace(
            job.initialization, sha256=file_sha256(job.initialization.checkpoint)
        ),
    )
    fields = copy.deepcopy(job.reward.fields)
    fields["scale_corrections"]["output_scales"] = [0.5, 80.0]
    job = replace(job, reward=replace(job.reward, fields=fields))
    job.assets["output_contract_sha256"] = file_sha256(job.assets["output_contract"])
    cfg = job.assets["branch_course"]
    cfg["confirmation_execution_sha256"] = confirmation_execution_identity(job)
    prep_path = Path(job.assets["branch_initialization"]["path"])
    record = read_json(prep_path)
    original_path = Path(record["source_run"]["path"])
    original = read_json(original_path)
    current = job.as_run_record()
    for key in ("model", "observation", "action", "control", "reward", "ppo"):
        original["config"][key] = current[key]
    original["config"]["assets"]["output_contract_sha256"] = job.assets["output_contract_sha256"]
    write_json(original_path, original)
    state_path = Path(record["observed_state"]["path"])
    state = read_json(state_path)
    state["latest_model"]["sha256"] = job.initialization.sha256
    write_json(state_path, state)
    for key in ("source_run", "observed_state", "output_contract"):
        record[key]["sha256"] = file_sha256(record[key]["path"])
    record["source"]["sha256"] = job.initialization.sha256
    record["target_course_sha256"] = json_digest(cfg)
    write_json(prep_path, record)
    job.assets["branch_initialization"]["sha256"] = file_sha256(prep_path)
    return job, source, obs


def test_full_050_uses_course_boundary_and_preserves_complete_learning_state(tmp_path):
    job, source, _ = prepared_wide(tmp_path)
    assert not job.assets.get("wide_actor_admission")
    validate_job(job)
    loaded = _resolve_source(job, None)
    for key in ("actor", "critic", "optimizer", "std", "training_rng", "warmup_updates_done"):
        equal_tree(source[key], loaded.payload[key])
    assert loaded.payload["model_online_updates"] == 5011
    assert (
        job.assets["historical_online_updates"] - loaded.payload["online_updates_including_smoke"]
        == 55
    )
    with pytest.raises(ValueError, match="课程准备不是训练分配"):
        require_allocated(job)
    with pytest.raises(ValueError, match="只允许零额度"):
        validate_job(replace(job, limits=replace(job.limits, formal_updates=1)))


def test_motion_downhill_reselection_restores_indexed_model_without_refunding_updates(tmp_path):
    job, source, _ = prepared_wide(tmp_path)
    branch_path = Path(job.assets["branch_initialization"]["path"])
    branch = read_json(branch_path)
    run_path, state_path, budget_path = (
        Path(branch[key]["path"]) for key in ("source_run", "observed_state", "observed_budget")
    )
    run, state, budget = (read_json(p) for p in (run_path, state_path, budget_path))
    previous = tmp_path / run["run_id"]

    def ref(path):
        return dict(path=str(path), sha256=file_sha256(path))

    chosen = previous / "checkpoints/model_update_3000.pt"
    final = chosen.with_name("model_update_3055.pt")
    chosen.parent.mkdir(parents=True)
    run["logical_run_id"] = "downhill-donor"
    source.update(
        logical_run_id=run["logical_run_id"],
        run_identity=str(previous),
        counters={"new_run_updates": 3000},
    )
    save_full(chosen, source)
    save_full(final, {**source, "update": 3055, "counters": {"new_run_updates": 3055}})
    selected = dict(checkpoint=str(chosen), sha256=file_sha256(chosen), update=3000)
    terminal = dict(checkpoint=str(final), sha256=file_sha256(final), update=3055)
    state.update(status="STOPPED_BOUNDED", failure=None, latest_model=terminal)
    budget["attempts"] = {"donor": {"status": "STOPPED_BOUNDED", "updates": 3055}}
    run["config"]["reward"]["fields"]["downhill"] = downhill.reward_configuration(
        progressive=True, outcome=True
    )
    write_json(run_path, run)
    write_json(state_path, state)
    write_json(budget_path, budget)
    index = write_json(chosen.parent / "inventory.json", {"checkpoints": [selected, terminal]})
    settlement = write_json(
        tmp_path / "settlement.json",
        dict(
            state=ref(state_path),
            budget=ref(budget_path),
            consumed_total=5152,
            retired_remaining_updates=0,
        ),
    )
    fields = {
        **job.reward.fields,
        "downhill": downhill.reward_configuration(
            progressive=True, outcome=True, jitter_tolerant=True
        ),
    }
    job = replace(
        job,
        initialization=replace(job.initialization, checkpoint=chosen, sha256=selected["sha256"]),
        reward=replace(job.reward, fields=fields),
        limits=replace(job.limits, formal_updates=4945),
    )
    job.assets.update(preparation_only=False, new_independent_authorization=False)
    course = job.assets["branch_course"]
    course["confirmation_execution_sha256"] = confirmation_execution_identity(job)
    allocation = write_json(
        tmp_path / "allocation.json",
        dict(
            version="selected_branch_shared_allocations_v1",
            settlement_sha256=file_sha256(settlement),
            already_consumed_updates=5152,
            remaining_before_allocation=4945,
            allocations=[
                dict(
                    run_id=job.name,
                    branch="motion",
                    smoke_updates=0,
                    formal_updates=4945,
                    source_sha256=selected["sha256"],
                    output_contract_sha256=job.assets["output_contract_sha256"],
                    execution_sha256=course["confirmation_execution_sha256"],
                )
            ],
        ),
    )
    branch.update(
        version=CONTINUED_COURSE,
        budget_status="MOTION_TRAINING",
        downhill_reward_transition=True,
        source={**ref(chosen), "model_local_update": 3000, "full_checkpoint": True},
        source_run=ref(run_path),
        observed_state=ref(state_path),
        observed_budget=ref(budget_path),
        selected_checkpoint_inventory=ref(index),
        target_course_sha256=json_digest(course),
        settlement=ref(settlement),
        allocation=ref(allocation),
    )
    write_json(branch_path, branch)
    job.assets["branch_initialization"] = ref(branch_path)

    assert require_allocated(job)["formal_updates"] == 4945
    loaded = _resolve_source(job, None)
    assert loaded.path == chosen and read_json(state_path)["latest_model"] == terminal
    for key in ("actor", "critic", "optimizer", "std", "training_rng", "warmup_updates_done"):
        equal_tree(source[key], loaded.payload[key])
    assert loaded.payload["online_updates_including_smoke"] == 5097

    with pytest.raises(ValueError, match="配方与有界分配不一致"):
        require_allocated(replace(job, limits=replace(job.limits, formal_updates=5000)))
    write_json(index, {"checkpoints": [terminal]})
    branch["selected_checkpoint_inventory"] = ref(index)
    write_json(branch_path, branch)
    job.assets["branch_initialization"] = ref(branch_path)
    with pytest.raises(ValueError, match="清单不一致"):
        _resolve_source(job, None)


@pytest.mark.parametrize("change", ["missing", "actor_only", "contract", "source_sha"])
def test_full_050_admission_does_not_bypass_source_or_initialization_guards(tmp_path, change):
    job, _, _ = prepared_wide(tmp_path)
    if change == "missing":
        job.assets.pop("branch_initialization")
        with pytest.raises(ValueError):
            build_task(job)
    elif change == "actor_only":
        job = replace(job, initialization=replace(job.initialization, mode="actor_only"))
        with pytest.raises(ValueError):
            validate_job(job)
    elif change == "contract":
        job = replace(job, action=replace(job.action, leg_scale_rad=1.0))
        with pytest.raises(ValueError):
            validate_job(job)
    else:
        job = replace(job, initialization=replace(job.initialization, sha256="0" * 64))
        with pytest.raises(ValueError, match="SHA"):
            _resolve_source(job, None)
