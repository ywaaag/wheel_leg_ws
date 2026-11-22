"""The equivalent-V4 motor request is opt-in and has its own learning identity."""

from dataclasses import replace
from pathlib import Path

import pytest
from test_jump_landing_recovery import job as landing_job
from test_jump_skill_policy import sample
from test_jump_unified import job as mujoco_job

from native_stand.artifacts.io import read_json
from native_stand.learning.policies.factory import build_policy
from native_stand.simulation.dispatch import execution_service
from native_stand.simulation.jump_unified import job_controller_config
from native_stand.tasks.jump.outcome import V4_PD_ONLY, controller_record, reward_config
from native_stand.tasks.jump.spec import build_task

FROZEN_TEST_SCOPE = "PORTABLE"


def variants():
    old = landing_job()
    overlay = read_json(
        Path(__file__).resolve().parents[1] / "configs/jobs/jump_v4_pd_only_isaac_overrides.json"
    )
    new = replace(old, assets=dict(old.assets, **overlay["assets"]))
    return old, new


def test_pd_only_changes_the_simulated_motor_identity_without_changing_firmware_or_task():
    old, new = variants()
    assert execution_service(new)["module"] == "native_stand.simulation.jump_backend"
    assert build_task(old).contract == build_task(new).contract
    assert bytes(job_controller_config(old)) == bytes(job_controller_config(new))
    assert controller_record(new) == dict(controller_record(old), sim_motor_request=V4_PD_ONLY)
    assert reward_config(old) == reward_config(new)
    assert new.assets["jump_course"] == old.assets["jump_course"]


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"jump_motor_request": "unknown"}, "Unknown Jump motor request"),
        ({"jump_contact_feedback": None}, "measured-contact Isaac PPO"),
        ({"jump_balance_collection": {}}, "measured-contact Isaac PPO"),
        ({"jump_physics_transition": {}}, "no legacy full migration"),
    ],
)
def test_incompatible_jobs_do_not_silently_use_another_motor_boundary(overrides, message):
    _, new = variants()
    with pytest.raises(ValueError, match=message):
        build_task(replace(new, assets=dict(new.assets, **overrides)))


def test_pd_only_is_not_a_mujoco_or_firmware_contract():
    old = mujoco_job()
    with pytest.raises(ValueError, match="measured-contact Isaac PPO"):
        build_task(replace(old, assets=dict(old.assets, jump_motor_request=V4_PD_ONLY)))


def test_full_restore_does_not_mix_compensated_and_pd_only_even_with_same_critic():
    old, new = variants()
    source = build_policy(old, sample())
    target = build_policy(new, sample())
    previous = source["capture"]({"updates": 0})
    current = target["capture"]({"updates": 0})
    assert previous["critic_schema"] == current["critic_schema"]
    with pytest.raises(ValueError, match="cannot change the simulated motor request"):
        target["restore"](previous)
    with pytest.raises(ValueError, match="cannot change the simulated motor request"):
        source["restore"](current)
    target["restore"](current)
