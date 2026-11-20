"""A new physical cohort requires explicit full-state provenance, never same-run bypass."""

import copy
from types import SimpleNamespace

import pytest

from native_stand.simulation.jump_isaac import IsaacJump
from native_stand.simulation.jump_isaac_scene import (
    CLOSURE_SOLVER,
    IMPACT_SOLVER,
    PHYSICAL_CONTRACT,
    physical_contract,
)
from native_stand.tasks.jump.adaptive_course import AdaptiveCourse
from native_stand.tasks.jump.isaac_contract import TRAINING

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize("name", ["execution_manifest", "execution_jump_response"])
def test_valid_external_identity_cannot_substitute_different_actual_execution_source(
    tmp_path, name
):
    from pathlib import Path

    from native_stand.artifacts.io import file_sha256
    from native_stand.simulation.jump_backend import validate_execution_sources

    directory = Path(__file__).parents[1] / "src/native_stand/simulation"
    refs = {
        key: dict(path=str(directory / path), sha256=file_sha256(directory / path))
        for key, path in (
            ("execution_manifest", "jump_control_source/manifest.json"),
            ("execution_jump_response", "jump_response.py"),
        )
    }
    job = SimpleNamespace(assets=dict(jump_bindings=refs))
    original = refs[name]
    moved = tmp_path / Path(original["path"]).name
    moved.write_bytes(Path(original["path"]).read_bytes())
    refs[name] = dict(path=str(moved), sha256=file_sha256(moved))
    validate_execution_sources(job)  # Relocation of equal bytes is still supported.
    moved.write_bytes(moved.read_bytes() + b"\n")
    refs[name]["sha256"] = file_sha256(moved)
    with pytest.raises(ValueError, match="实际执行源码.*" + name):
        validate_execution_sources(job)


def transition_env(tmp_path):
    prior = [AdaptiveCourse(seed=i, plant_id="old", DR_id="nominal") for i in range(2)]
    for course in prior:
        request = course.next_episode()
        course.record(request, jump_control_s=0.2, success=False, fault=True)
        course.next_episode()
    state = dict(
        version=TRAINING,
        identity="old-identity",
        restore="fresh_reset",
        courses=[c.state_dict() for c in prior],
    )
    transition = dict(
        source_checkpoint_sha256="a" * 64,
        source_execution_identity=state["identity"],
        source_physical_contract=None,
        target_physical_contract=PHYSICAL_CONTRACT,
        course_evidence="fresh_physics_cohort_preserve_rng_and_counters",
    )
    env = IsaacJump.__new__(IsaacJump)
    env.num_envs = 2
    env.output = tmp_path
    env.identity = "new-identity"
    env.physical_contract = copy.deepcopy(PHYSICAL_CONTRACT)
    env.job = SimpleNamespace(
        initialization=SimpleNamespace(mode="full", sha256="a" * 64),
        assets={"jump_physics_transition": transition},
    )
    env.courses = [AdaptiveCourse(seed=i + 99, plant_id="new", DR_id="nominal") for i in range(2)]
    env.reset_calls = 0

    def reset():
        env.reset_calls += 1

    env.reset = reset
    return env, state


def test_full_learning_transfer_explicitly_starts_new_physical_evidence(tmp_path):
    env, state = transition_env(tmp_path)
    original = copy.deepcopy(state)
    env.initialize_from_training_state(state)
    assert state == original
    assert env.reset_calls == 1 and env.completed == [] and env.serial == 0
    for course, old in zip(env.courses, state["courses"], strict=True):
        assert course.rng.bit_generator.state == old["rng"]
        assert (course.serial, course.episodes) == (old["serial"], old["episodes"])
        assert course.generation == old["generation"] + 1
        assert not course.pending and not any(course.buffers.values())
        assert not any(course.windows.values()) and sum(course.control_s.values()) == 0
        assert course.plant_id == "new"
    assert (tmp_path / "physics_transition.json").is_file()
    with pytest.raises(ValueError, match="restore identity"):
        env.load_runtime_state(state)


def test_explicit_engine_change_starts_new_evidence_with_same_layout_identity(tmp_path):
    env, state = transition_env(tmp_path)
    env.identity = state["identity"]
    transition = env.job.assets["jump_physics_transition"]
    transition.update(force_new_cohort=True, reason="local6.0.1_to_remote6.2_engine_build")
    env.initialize_from_training_state(state)
    assert env.reset_calls == 1
    for course, prior in zip(env.courses, state["courses"], strict=True):
        assert course.rng.bit_generator.state == prior["rng"]
        assert course.episodes == prior["episodes"]


@pytest.mark.parametrize("practice", [False, True])
def test_landing_course_migration_keeps_stage_but_not_qualification(tmp_path, practice):
    from dataclasses import asdict

    from native_stand.tasks.jump import skill_course

    env, state = transition_env(tmp_path)
    env.supported_attempt = True
    state["physical_contract"] = copy.deepcopy(env.physical_contract)
    state["training_semantics"] = {
        "reward": skill_course.LANDING_RECOVERY_REWARD
        if practice
        else skill_course.MECHANICAL_STOPS_REWARD
    }
    env.training_semantics = {"reward": skill_course.LANDING_RECOVERY_REWARD}
    for i, (course, prior) in enumerate(zip(env.courses, state["courses"], strict=True)):
        prior["level"] = i
        course.plant_id = prior["plant_id"]
        old = dict(prior["config"], takeoff_landing_every=2) if practice else prior["config"]
        prior["config"] = old
        course.config = type(course.config)(
            **dict(
                asdict(course.config),
                takeoff_landing_every=2,
                landing_complete_every=4 if practice else 0,
            )
        )
    transition = env.job.assets["jump_physics_transition"]
    transition.update(
        source_physical_contract=state["physical_contract"],
        source_training_semantics=state["training_semantics"],
        target_training_semantics=env.training_semantics,
        force_new_cohort=True,
        course_restart=skill_course.COMPLETE_PRACTICE_RESTART
        if practice
        else skill_course.LANDING_RESTART,
    )
    env.initialize_from_training_state(state)
    assert [c.level for c in env.courses] == [0, 1]
    assert [c.generation for c in env.courses] == [1, 1]
    for course, prior in zip(env.courses, state["courses"], strict=True):
        assert course.episodes == prior["episodes"] and course.serial == prior["serial"]
        assert course.rng.bit_generator.state == prior["rng"]
        assert not any(course.buffers.values()) and not any(course.windows.values())
        assert course.generation == prior["generation"] + 1
        assert not any(course.windows.values()) and not course.pending
    transition["source_checkpoint_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="full-state Jump physics transition"):
        env.initialize_from_training_state(state)


@pytest.mark.parametrize(
    "old_profile,new_profile", [(None, CLOSURE_SOLVER), (CLOSURE_SOLVER, IMPACT_SOLVER)]
)
def test_solver_only_transition_retains_current_stage_but_drops_old_evidence(
    tmp_path, old_profile, new_profile
):
    env, state = transition_env(tmp_path)
    inputs = dict(ground="native_plane_v1", mechanical_stops={"asset_sha256": "fixture"})
    old_physics = physical_contract(2, solver_profile=old_profile, **inputs)
    new_physics = physical_contract(2, solver_profile=new_profile, **inputs)
    state.update(physical_contract=old_physics, training_semantics={"reward": "same"})
    state["courses"][0]["level"] = 1
    env.training_semantics = state["training_semantics"]
    env.physical_contract = new_physics
    env.job.assets["jump_isaac"] = dict(solver_profile=new_profile)
    env.job.assets["jump_physics_transition"].update(
        source_physical_contract=old_physics,
        target_physical_contract=new_physics,
        course_restart="preserve_stage_new_solver",
    )
    env.initialize_from_training_state(state)
    assert [c.level for c in env.courses] == [1, 0]
    assert not any(env.courses[0].buffers.values())
    assert env.courses[0].episodes == state["courses"][0]["episodes"]
    assert env.courses[0].rng.bit_generator.state == state["courses"][0]["rng"]
    with pytest.raises(ValueError, match="full-state Jump physics transition"):
        new_physics["solver"]["position_iterations"] -= 1
        env.initialize_from_training_state(state)
    new_physics["solver"]["position_iterations"] += 1
    new_physics["maximum_closure_residual_m"] = 0.003
    with pytest.raises(ValueError, match="full-state Jump physics transition"):
        env.initialize_from_training_state(state)


@pytest.mark.parametrize("bad", ["sha", "target", "source", "mode", "course", "envs"])
def test_transition_does_not_loosen_same_run_or_implicit_initialization(tmp_path, bad):
    env, state = transition_env(tmp_path)
    transition = env.job.assets["jump_physics_transition"]
    if bad == "sha":
        transition["source_checkpoint_sha256"] = "b" * 64
    elif bad == "target":
        transition["target_physical_contract"] = {}
    elif bad == "source":
        transition["source_execution_identity"] = "other"
    elif bad == "mode":
        env.job.initialization.mode = "actor_only"
    elif bad == "envs":
        env.num_envs = 1
    else:
        transition.pop("course_evidence")
    with pytest.raises(ValueError, match="full-state Jump physics transition"):
        env.initialize_from_training_state(state)
    assert env.reset_calls == 0
    assert not (tmp_path / "physics_transition.json").exists()


@pytest.mark.parametrize("declared", [False, True])
def test_expanding_envs_requires_explicit_mapping_and_preserves_existing_course_rng(
    tmp_path, declared
):
    env, state = transition_env(tmp_path)
    env.num_envs = 4
    env.job.runtime = SimpleNamespace(seed=19)
    env.courses = [AdaptiveCourse(seed=19 + i, plant_id="new", DR_id="nominal") for i in range(4)]
    initial_new_rng = [copy.deepcopy(c.rng.bit_generator.state) for c in env.courses[2:]]
    if not declared:
        with pytest.raises(ValueError, match="full-state Jump physics transition"):
            env.initialize_from_training_state(state)
        assert env.reset_calls == 0
        return
    env.job.assets["jump_physics_transition"]["environment_expansion"] = dict(
        source_envs=2,
        target_envs=4,
        existing_rows="preserve_course_rng_and_counters",
        added_rows="job_seed_plus_row_index",
        seed=19,
    )
    env.initialize_from_training_state(state)
    for i, c in enumerate(env.courses):
        assert c.level == 0 and not c.pending and not any(c.windows.values())
        if i < 2:
            assert c.rng.bit_generator.state == state["courses"][i]["rng"]
            assert c.episodes == state["courses"][i]["episodes"]
        else:
            assert c.rng.bit_generator.state == initial_new_rng[i - 2]
            assert c.episodes == c.serial == 0
    with pytest.raises(ValueError, match="restore identity"):
        env.load_runtime_state(state)


@pytest.mark.parametrize("mapping", ["absent", "wrong_count", "wrong_rows", "explicit"])
def test_contracting_envs_preserves_selected_course_rng_without_mutating_source(tmp_path, mapping):
    env, state = transition_env(tmp_path)
    original = copy.deepcopy(state)
    env.num_envs = 1
    env.courses = env.courses[:1]
    if mapping != "absent":
        declaration = dict(
            source_envs=2,
            target_envs=1,
            retained_rows="first_target_rows_preserve_course_rng_and_counters",
            other_rows="retained_in_source_checkpoint_not_simulated",
        )
        if mapping == "wrong_count":
            declaration["target_envs"] = 2
        if mapping == "wrong_rows":
            declaration["retained_rows"] = "arbitrary_rows"
        env.job.assets["jump_physics_transition"]["environment_contraction"] = declaration
    if mapping != "explicit":
        with pytest.raises(ValueError, match="full-state Jump physics transition"):
            env.initialize_from_training_state(state)
        assert env.reset_calls == 0
    else:
        env.initialize_from_training_state(state)
        c, prior = env.courses[0], state["courses"][0]
        assert c.rng.bit_generator.state == prior["rng"]
        assert (c.episodes, c.serial) == (prior["episodes"], prior["serial"])
        assert c.generation == prior["generation"] + 1
        assert not c.pending and not any(c.windows.values())
        assert env.reset_calls == 1 and env.serial == 0 and not env.completed
        with pytest.raises(ValueError, match="restore identity"):
            env.load_runtime_state(state)
    assert state == original


def test_supported_entry_transition_requires_source_and_target_control_semantics(tmp_path):
    env, state = transition_env(tmp_path)
    env.supported_attempt = True
    env.training_semantics = dict(controller="supported_attempt")
    state["training_semantics"] = dict(controller="previous")
    transition = env.job.assets["jump_physics_transition"]
    with pytest.raises(ValueError, match="entry semantics required"):
        env.initialize_from_training_state(state)
    transition.update(
        source_training_semantics=state["training_semantics"],
        target_training_semantics=env.training_semantics,
    )
    env.initialize_from_training_state(state)
    assert env.reset_calls == 1
    transition["target_training_semantics"] = dict(controller="other")
    with pytest.raises(ValueError, match="entry semantics required"):
        env.initialize_from_training_state(state)
