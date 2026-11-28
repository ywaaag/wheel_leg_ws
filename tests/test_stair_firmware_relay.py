"""Portable curriculum admission and evidence gates; no engine or run access."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from native_stand.experiments.config import job_from_record, load_job_config
from native_stand.experiments.plan import build_plan
from native_stand.simulation.isaac import stair_backend
from native_stand.tasks.stair import firmware_relay as relay
from native_stand.tasks.stair.course import Course

FROZEN_TEST_SCOPE = "PORTABLE"
CONFIG = Path(__file__).resolve().parents[1] / "configs/jobs/stair020_firmware_relay_prepared.json"


def test_relay_plan_resolves_through_stair_but_cannot_submit_legacy_control():
    job = load_job_config(CONFIG)
    stair_backend.validate_job(job)
    stair_backend.validate_job(job_from_record(json.loads(json.dumps(job.as_run_record()))))
    assert build_plan(job)["stages"] == []
    assert not stair_backend.available(job)[0]
    with pytest.raises(ValueError, match="preparation must have zero updates"):
        stair_backend.validate_job(replace(job, limits=replace(job.limits, formal_updates=1)))
    with pytest.raises(ValueError, match="declared live paired execution"):
        stair_backend.validate_job(replace(job, assets={"preparation_only": True}))
    with pytest.raises(ValueError, match="declared live paired execution"):
        stair_backend.validate_job(
            replace(
                job,
                assets={
                    **job.assets,
                    relay.ASSET: {**relay.recipe(), "firmware_min_loaded_ms": 50},
                },
            )
        )


def test_short_tread_progress_requires_actual_relay_and_flat_control_evidence():
    assert [(s.risers, s.first_tread_m) for s in relay.STAGES] == [
        (1, 5.0),
        (2, 5.0),
        (2, 1.5),
        (2, 0.9),
        (2, 0.5),
    ]
    outcomes = dict(
        ended=132,
        first_impacts=80,
        returned_and_raised=68,
        complete_relays=0,
        unsafe=2,
        flat_ended=32,
        flat_false_detections=0,
    )
    assert relay.review(0, **outcomes) == "PASSED"
    assert relay.review(1, **outcomes) == "FAILED"
    assert relay.review(4, **{**outcomes, "complete_relays": 56}) == "PASSED"
    assert relay.review(4, **{**outcomes, "complete_relays": 56, "unsafe": 7}) == "FAILED"
    assert relay.review(0, **{**outcomes, "flat_false_detections": 1}) == "FAILED"
    assert relay.review(0, **{**outcomes, "ended": 200}) == "UNKNOWN"
    assert relay.review(0, **{**outcomes, "flat_ended": 31}) == "UNKNOWN"
    with pytest.raises(ValueError, match="Inconsistent"):
        relay.review(4, **{**outcomes, "complete_relays": 70})


def test_course_resumes_confirmation_but_previous_level_cannot_qualify_for_shorter_tread():
    course = Course(relay.COURSE)
    blank = (0,) * len(relay.FIELDS)
    pass_first = (132, 80, 78, 76, 68, 0, 0, 32, 0)
    course.record([pass_first, blank, blank, blank, blank])
    assert course.review(50)["decision"] == "PASSED" and course.level == 0
    assert course.review(50) is None
    restored = Course(relay.COURSE)
    restored.restore(course.state_dict())
    restored.record([pass_first, blank, blank, blank, blank])
    assert restored.review(100)["next_level"] == 1
    restored.record([pass_first, pass_first, blank, blank, blank])
    assert restored.review(150)["decision"] == "FAILED" and restored.level == 1
    full = (*pass_first[:5], 58, *pass_first[6:])
    for update in (200, 250):
        restored.record([blank, full, blank, blank, blank])
        restored.review(update)
    assert restored.level == 2


def test_raise_command_waits_for_actual_motion_adoption_and_bilateral_feedback():
    operator = relay.RaiseGate(2, device="cpu")
    values = dict(
        first_motion_adoption=torch.tensor([True, False]),
        motion_owns=torch.tensor([True, True]),
        feedback_fresh=torch.tensor([True, True]),
        adopted_height_m=torch.tensor([0.25, 0.40]),
        wheel_to_root_m=torch.tensor([[0.40, 0.40], [0.40, 0.40]]),
        estimated_wheel_N=torch.tensor([[90.0, 0.0], [90.0, 90.0]]),
        estimated_vx=torch.zeros(2),
        tilt_rad=torch.zeros(2, 2),
        angular_rate_rad_s=torch.zeros(2, 3),
        nominal_weight_N=190.0,
        approach_command_mps=torch.full((2,), 2.0),
    )
    h, vx, released = operator.step(1000, **values)
    assert h.tolist() == [0.25, 0.25] and not vx.any() and not released.any()
    values["first_motion_adoption"].fill_(False)
    h, vx, released = operator.step(1125, **values)
    assert h.tolist() == pytest.approx([0.325, 0.25]) and not vx.any() and not released.any()
    values["adopted_height_m"].fill_(0.40)
    h, vx, released = operator.step(1250, **values)
    assert h.tolist() == pytest.approx([0.40, 0.25]) and not released.any() and not vx.any()
    values["estimated_wheel_N"][0, 1] = 90
    for tick in range(1255, 1320, 5):
        _, vx, released = operator.step(tick, **values)
        assert released.tolist() == [tick == 1315, False] and not vx.any()
    _, vx, released = operator.step(1320, **values)
    assert vx.tolist() == pytest.approx([2.0 / 60, 0.0]) and not released.any()
    _, vx, released = operator.step(1615, **values)
    assert vx.tolist() == [2.0, 0.0] and not released.any()
    operator.reset(torch.tensor([0]))
    assert not operator.step(1620, **values)[1].any()


def test_true_support_requires_both_wheels_and_discounts_front_push_on_first_tread():
    n = 4
    wheels = torch.tensor([[90.0, 90.0], [90.0, 90.0], [180.0, 0.0], [90.0, 90.0]])
    other = torch.tensor([0.0, 0.0, 0.0, 110.0])
    weight = torch.full((n,), 190.0)
    height_error = torch.zeros(n)
    tilt = torch.zeros(n, 2)
    velocity = torch.tensor([0.0, 0.7, 0.0, 0.0])
    has_support, first_quality = relay.support_quality(
        wheels, other, weight, height_error, tilt, velocity, first=True
    )
    _, final_quality = relay.support_quality(
        wheels, other, weight, height_error, tilt, velocity, first=False
    )
    assert has_support.tolist() == [True, True, False, False]
    assert first_quality[0] > first_quality[1] > 0 and first_quality[2] == 0
    assert final_quality[0] == final_quality[1] > final_quality[3]
