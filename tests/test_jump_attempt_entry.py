"""Real C entry profiles: attempt access, mechanical guards and legacy isolation."""

from types import SimpleNamespace

import pytest
import torch
from test_jump_outcome import controller_config
from test_jump_unified import feedback

from native_stand.simulation.jump_build import build
from native_stand.simulation.jump_unified import UnifiedJump
from native_stand.tasks.jump.outcome import (
    ATTEMPT_CONFIG_ID,
    ATTEMPT_PROFILE,
    attempt_entry,
    controller_record,
    request_phase,
)

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return build(tmp_path_factory.mktemp("entry_c") / "control.so")


def control(library, *, attempt=True):
    cfg = controller_config()
    if attempt:
        cfg.config_id = ATTEMPT_CONFIG_ID
    return UnifiedJump(library["path"], 1, library_sha=library["sha256"], config=cfg)


def row(tick):
    i = feedback(tick)
    i.key_down = 1
    i.dq[2] = 72
    i.dq[5] = -74
    i.gyro[0] = 1.0
    return i


@pytest.mark.parametrize("phase", [9, 3, 4, 5])
def test_drifting_supported_request_enters_push_from_balance_or_passive_landing(library, phase):
    c = control(library)
    c.states[0].phase = phase
    accepted = None
    for tick in range(0, 35, 5):
        assert c.step([row(tick)]) >= 0
        if c.states[0].phase == 2:
            accepted = tick
            break
    assert accepted == 15  # 5ms contact debounce, then 10ms entry dwell.
    assert c.states[0].epoch == c.states[0].request_id == 1
    assert not c.states[0].airborne and not c.states[0].success
    # A held request cannot start another jump during PUSH.
    c.step([row(20)])
    assert c.states[0].epoch == 1
    c.load_state_dict(c.state_dict())


@pytest.mark.parametrize("blocked", ["single_support", "tilt", "gyro", "command"])
def test_attempt_does_not_bypass_support_attitude_or_command_guards(library, blocked):
    c = control(library)
    for tick in range(0, 200, 5):
        i = row(tick)
        if blocked == "single_support":
            i.internal_tau[0] = 0
        if blocked == "tilt":
            i.gravity[:] = [0, -0.8, 0.6]
        if blocked == "gyro":
            i.gyro[:] = [3.1, 0, 0]
        if blocked == "command":
            i.command[0] = 0.2
        c.step([i])
        assert c.states[0].epoch == 0 and c.states[0].phase != 2
    assert c.states[0].fault == 0
    if blocked == "command":
        assert c.states[0].status == 4


@pytest.mark.parametrize("fault", ["support_unavailable", "leg_range", "stale"])
def test_attempt_preserves_real_faults_and_actor_invalidation(library, fault):
    c = control(library)
    for tick in range(0, 40, 5):
        i = row(tick)
        if fault == "support_unavailable":
            i.support_model_valid = 0
        if fault == "leg_range":
            i.leg_length[0] = 0.374
        if fault == "stale":
            i.sensor_tick = (tick - 30) & 0xFFFFFFFF
        c.step([i])
        if c.states[0].fault:
            break
    assert c.states[0].phase == 8
    assert c.states[0].fault == {"support_unavailable": 5, "leg_range": 13, "stale": 1}[fault]
    assert not c.observe()[1].any()


def test_previous_outcome_profile_still_rejects_fast_wheels_and_body_rate(library):
    c = control(library, attempt=False)
    for tick in range(0, 1100, 5):
        c.step([row(tick)])
    assert c.states[0].epoch == 0 and c.states[0].phase == 9
    for tick in range(1100, 1210, 5):
        i = feedback(tick)
        i.key_down = 1
        c.step([i])
    assert c.states[0].epoch == 1 and c.states[0].phase == 2


def test_request_scheduler_includes_only_first_supported_attempt_phases():
    phases = torch.arange(10)
    assert request_phase(phases, supported_attempt=True).nonzero().flatten().tolist() == [
        3,
        4,
        5,
        9,
    ]
    assert request_phase(phases).nonzero().flatten().tolist() == [9]
    job = SimpleNamespace(
        assets=dict(
            jump_entry_profile=ATTEMPT_PROFILE, jump_objective="jump_first_takeoff_course_v1"
        )
    )
    record = controller_record(job)
    assert attempt_entry(job) and record["config_id"] == ATTEMPT_CONFIG_ID
    assert record["request_after_ms"] == 50 and record["entry"]["wheel_speed_gate_rad_s"] is None
    with pytest.raises(ValueError):
        attempt_entry(SimpleNamespace(assets={"jump_entry_profile": "unknown"}))
    with pytest.raises(ValueError):
        attempt_entry(SimpleNamespace(assets={"jump_entry_profile": ATTEMPT_PROFILE}))


def test_explicit_entry_transition_preserves_learning_state_and_is_strict_on_resume():
    import copy
    from dataclasses import replace

    from test_jump_skill_policy import equal, sample, small_job, update

    from native_stand.learning.policies.factory import build_policy

    job, obs = small_job(), sample()
    old = build_policy(job, obs)
    update(old, obs)
    execution = dict(identity="old-execution", training_semantics=dict(controller="old"))
    saved = old["capture"]({"updates": 1}, execution_state=execution)
    original = copy.deepcopy(saved)
    assets = dict(job.assets, jump_entry_profile=ATTEMPT_PROFILE)
    new_job = replace(
        job,
        initialization=replace(job.initialization, mode="full", sha256="a" * 64),
        assets=assets,
    )
    assets["jump_physics_transition"] = dict(
        source_checkpoint_sha256="a" * 64,
        source_execution_identity=execution["identity"],
        source_training_semantics=execution["training_semantics"],
        target_training_semantics=dict(controller=controller_record(new_job)),
        force_new_cohort=True,
    )
    new = build_policy(new_job, obs)
    new["restore"](saved)
    restored = new["capture"]({"updates": 1}, execution_state=execution)
    for key in ("actor", "critic", "optimizer", "std", "optimizer_parameter_binding"):
        equal(saved[key], restored[key])
    equal(saved, original)
    assert restored["jump_learning_semantics"]["controller"] == controller_record(new_job)
    # A same-profile checkpoint restores without the one-time transition.
    same = replace(
        new_job, assets={k: v for k, v in assets.items() if k != "jump_physics_transition"}
    )
    build_policy(same, obs)["restore"](restored)
    with pytest.raises(ValueError, match="semantics differ"):
        build_policy(same, obs)["restore"](saved)
    bad = copy.deepcopy(restored)
    bad["jump_learning_semantics"]["controller"]["request_after_ms"] = 300
    with pytest.raises(ValueError, match="semantics differ"):
        build_policy(new_job, obs)["restore"](bad)


@pytest.mark.parametrize("stationary", [False, True])
def test_playback_and_CLI_export_keep_the_actual_attempt_controller(tmp_path, stationary):
    import json
    from dataclasses import replace
    from pathlib import Path

    from test_jump_skill_policy import small_job

    from native_stand.artifacts.io import file_sha256
    from native_stand.cli import main
    from native_stand.learning.ppo.jump_unified import DirectActor
    from native_stand.simulation.jump_unified import job_controller_config
    from native_stand.simulation.playback import PlaybackPlan
    from native_stand.tasks.jump.spec import build_task

    job = small_job()
    job = replace(job, assets=dict(job.assets, jump_entry_profile=ATTEMPT_PROFILE))
    if stationary:
        from native_stand.tasks.jump import skill_course
        from native_stand.tasks.jump.outcome import STATIONARY_PROFILE

        job = replace(
            job,
            reward=replace(job.reward, version=skill_course.STATIONARY_REWARD),
            assets=dict(
                job.assets,
                jump_entry_profile=STATIONARY_PROFILE,
                jump_stationary_motion=skill_course.STATIONARY,
            ),
        )
    source = tmp_path / "actor.pt"
    torch.save(
        dict(
            actor_only=True,
            actor=DirectActor((8,)).state_dict(),
            output_contract=build_task(job).contract,
        ),
        source,
    )
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(
        json.dumps(dict(config=job.as_run_record(), model_index=str(tmp_path / "models.json")))
    )
    output = tmp_path / "package"
    assert (
        main(
            [
                "export",
                "--run",
                str(run),
                "--checkpoint",
                str(source),
                "--output",
                str(output),
                "--json",
            ]
        )
        == 0
    )
    result = json.loads((output / "manifest.json").read_text())
    assert result["execution"]["jump_controller"] == controller_record(job)
    assert result["source"]["sha256"] == file_sha256(source)
    prepared = PlaybackPlan(
        run, source, job, dict(asset_sha256="fixture"), build_task(job).contract, {}
    )
    assert prepared.record()["jump_controller"] == controller_record(job)
    assert job_controller_config(job).config_id == controller_record(job)["config_id"]
    core = [d for d in result["dependencies"] if Path(d["path"]).name == "rl_jump_core.c"]
    assert len(core) == 1 and core[0]["sha256"] == file_sha256(
        Path(__file__).parents[1] / "src/native_stand/simulation/jump_control_source/rl_jump_core.c"
    )
