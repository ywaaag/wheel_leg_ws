"""Portable CPU tests for Motion050 v4 contract, dynamic tracking, H1 terrains, and 10-step descending stairs."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from native_stand.artifacts.io import file_sha256, json_digest, write_json
from native_stand.simulation.isaac.motion_unified_assets import (
    DEFAULT,
    physical_identity,
    require_physical_evidence,
)
from native_stand.simulation.isaac.stair_down_scene import FAMILY_ID, DescendingStairSurface
from native_stand.tasks.motion import unified_level as v3
from native_stand.tasks.motion import unified_v4 as v4
from native_stand.tasks.motion.split_course import SplitCourse
from native_stand.tasks.motion.unified_progress import METRICS, V4_EXTRA_METRICS, Progress, report
from native_stand.tasks.motion.unified_reward import configuration_v4, stair_down_masks

FROZEN_TEST_SCOPE = "PORTABLE"


def _course_config(sha="a" * 64):
    return {
        "version": v4.COURSE,
        "branch": "motion",
        "initial_DR_level": 1,
        "DR_amplitudes": list(v4.DR_AMPLITUDES),
        "DR_enabled": True,
        "confirmations": 2,
        "regression_confirmations": 3,
        "regression_pass_fraction": 0.35,
        "minimum_ended": 16,
        "minimum_complete_fraction": 0.9,
        "task_pass_fraction": 0.7,
        "review_every_updates": 100,
        "command_program_version": v4.PROGRAM,
        "fractions": dict(v4.FRACTIONS),
        "anchors": copy.deepcopy(v4.ANCHORS),
        "targets": copy.deepcopy(v4.TARGETS),
        "initial_levels": {
            "relay_brake025": 0,
            "relay_brake_rise_launch": 1,
            "drop_catch": 0,
            "level_turn": 1,
            "straight_micro_yaw": 1,
            "dynamic_speed": 0,
            "stair_down_10": 0,
            "rough_h1": 0,
            "multi_height": 0,
        },
        "focus_weights": dict(v4.WEIGHTS),
        "minimum_signed_yaw_gain": 0.75,
        "retention_gate": {
            "nominal_pass": 0.95,
            "nominal_complete": 0.95,
            "DR_pass": 0.5,
            "DR_complete": 0.85,
        },
        "DR_progression": "shared_strength_independent_of_task_axes",
        "confirmation_execution_sha256": sha,
        "height_range_m": [0.20, 0.40],
        "terrain_by_axis": {"stair_down_10": "stair_down_10"},
    }


def test_v4_course_layout_terrains_and_budget():
    course = SplitCourse(v4.COURSE)
    state = course.initial_state(_course_config())
    stage = course.stage_config(0, 2048, state=state)
    assert len(stage["commands"]) <= 128
    assert sum(stage["slot_counts"]) == 2048
    assert stage["stair_down_drop_m"] == 0.12
    assert len(stage["dynamic_kinds"]) == len(stage["commands"])
    terrains = set(stage["terrain_families"])
    assert terrains == {
        "flat",
        "stair_down_10",
        "steep_waves_H1",
        "cobblestones_H1",
        "broken_rubble_H1",
        "pitted_road_H1",
    }
    # Moderate DR cap: [0.25, 0.50] at frontier 1.
    assert state["general_DR_frontier"] == 1
    assert state["configuration"]["DR_amplitudes"] == [0.25, 0.5]


def test_v4_symmetry_and_attitude_modes():
    cmds = torch.tensor(
        [
            [0.0, 0.0, 0.34],  # flat stand -> symmetric
            [2.0, 0.0, 0.34],  # flat straight -> symmetric
            [2.0, 0.0, 0.25],  # flat multi-height straight -> symmetric
            [0.0, 1.5, 0.34],  # in-place spin -> asymmetric allowed
            [1.8, 0.5, 0.34],  # flat level turn -> asymmetric allowed
            [1.4, 0.35, 0.25],  # multi-height turn -> asymmetric allowed
            [1.4, 0.0, 0.34],  # rough H1 -> asymmetric allowed
            [1.0, 0.0, 0.34],  # 10-step descending stair -> asymmetric allowed
        ]
    )
    axes = torch.tensor(
        [
            0,
            v4.DYNAMIC,
            v4.MULTI_HEIGHT,
            0,
            v4.TURN,
            v4.MULTI_HEIGHT,
            v4.ROUGH,
            v4.STAIR_DOWN,
        ]
    )
    is_flat = torch.tensor([True, True, True, True, True, True, False, False])
    asym = torch.zeros(len(cmds), dtype=torch.bool)
    out = v4.modes(cmds, axes, asymmetric=asym, is_flat=is_flat)
    assert out["symmetry_required"].tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert torch.equal(v4.roll_target(cmds), torch.zeros(len(cmds)))


def test_v4_dynamic_step_ramp_burst_waveforms():
    target = torch.tensor([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
    goals = torch.tensor([0.25, 0.34, 0.34])
    kinds = torch.tensor([v4.DYNAMIC_KIND_STEP, v4.DYNAMIC_KIND_RAMP, v4.DYNAMIC_KIND_BURST])
    # At t = 0.4 s: step_025 is ramping height toward 0.25 m, velocity = 0.
    cmd0, rate0, _ = v4.dynamic_profile(torch.full((3,), 0.4), target, goals, kinds)
    assert cmd0[0, 2].item() == pytest.approx(0.295, abs=1e-5)
    assert rate0[0].item() < 0
    assert torch.allclose(cmd0[:, 0], torch.zeros(3))
    # At t = 2.0 s: step = +2.0, ramp = +0.8, burst = +2.0
    cmd1, _, _ = v4.dynamic_profile(torch.full((3,), 2.0), target, goals, kinds)
    assert cmd1[0, 0].item() == pytest.approx(2.0)
    assert cmd1[1, 0].item() == pytest.approx(0.8)
    assert cmd1[2, 0].item() == pytest.approx(2.0)
    # At t = 7.0 s: ramp is crossing zero (5.0 -> 9.0 linearly from +2 to -2 => 0 at 7.0 s)
    cmd2, _, _ = v4.dynamic_profile(torch.full((3,), 7.0), target, goals, kinds)
    assert cmd2[1, 0].item() == pytest.approx(0.0, abs=1e-5)
    assert cmd2[0, 0].item() == pytest.approx(-2.0)
    assert cmd2[2, 0].item() == pytest.approx(-2.0)
    # At t = 4.0 s: burst is in emergency stop (0 m/s)
    cmd3, _, _ = v4.dynamic_profile(torch.full((3,), 4.0), target, goals, kinds)
    assert cmd3[2, 0].item() == pytest.approx(0.0)


def test_descending_stair_surface_exact_height_and_steps():
    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    rows = torch.tensor([True, False])
    edges = origins[:, 1] + v4.STAIR_DOWN_EDGE_M
    drops = torch.tensor([0.20, 0.20])
    surface = DescendingStairSurface(None, rows, edges, drops, origins=origins)
    assert surface.family_ids.tolist() == [FAMILY_ID, 0]
    # Check upper runway (y=1.0), step 1 (y=2.2), step 5 (y=4.4), step 10 (y=7.2), lower (y=10.0)
    for y, expected_step, expected_z in (
        (1.0, 0, 0.0),
        (2.2, 1, -0.20),
        (4.4, 5, -1.00),
        (7.2, 10, -2.00),
        (10.0, 10, -2.00),
    ):
        xy = torch.tensor([[0.0, y], [10.0, y]])
        assert bool(surface.contains(xy)[0])
        z, grad = surface.sample(xy, check=False)
        assert z[0].item() == pytest.approx(expected_z, abs=1e-6)
        assert grad[0].abs().max().item() == 0.0
        assert surface.step_index(xy[:, 1])[0].item() == expected_step


def test_v4_progress_stair_down_drop_and_dr_brake_gates():
    p = Progress(4, device=torch.device("cpu"), is_v4=True)
    ids = torch.arange(4)
    p.reset(ids, 0, torch.zeros(4))
    # Row 0: DR relay_brake025 passes at 0.90 s (90 ticks <= 100 DR limit, would fail v3 80-tick limit)
    # Row 1: static drop_catch (v=0) passes at 1.25 s (1250 ms <= 1400 ms static limit)
    # Row 2: stair_down_10 reaches all 10 steps, no body hit, settles -> passes
    # Row 3: stair_down_10 reaches all 10 steps, but body_hit -> fails
    axes = torch.tensor([v4.BRAKE, v4.DROP, v4.STAIR_DOWN, v4.STAIR_DOWN])
    targets = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    is_dr = torch.tensor([True, True, False, False])

    p.brake_tick[0] = 90
    p.tail_count[0] = 50
    p.tail_good[0] = 50
    p.travel[0] = 0.09

    p.touch_ms[1] = 100
    p.settle_ms[1] = 1250
    p.leg_min[1] = 0.22

    p.stair_max_step[2] = 10
    p.stair_done_tick[2] = 950
    p.stair_settled[2] = True

    p.stair_max_step[3] = 10
    p.stair_done_tick[3] = 950
    p.stair_settled[3] = True
    p.body_hit[3] = True

    passed, packed, _ = p.summary(
        ids, axes, torch.full((4,), 100.0), targets, torch.zeros(4, dtype=torch.bool), is_dr=is_dr
    )
    assert packed.shape == (4, len(METRICS) + len(V4_EXTRA_METRICS))
    assert passed.tolist() == [True, True, True, False]

    stair_rep = report(1, packed[2].tolist(), "stair_down_10", is_v4=True)
    assert stair_rep["mean_max_step_reached"] == 10.0
    assert stair_rep["all_10_steps_fraction"] == 1.0
    assert stair_rep["no_body_contact_fraction"] == 1.0

    # Stair down cushion mask activates on airborne and 200 ms post-touchdown.
    air, buf = stair_down_masks(
        torch.tensor([v4.STAIR_DOWN, v4.STAIR_DOWN]),
        torch.tensor([True, False]),
        torch.tensor([-1, 500]),
        600,
    )
    assert air.tolist() == [True, False]
    assert buf.tolist() == [False, True]
    assert configuration_v4()["version"] == v4.REWARD


def test_v4_require_physical_evidence_checks_new_gates(tmp_path):
    ev_path = tmp_path / "gate_v4.json"
    job = SimpleNamespace(
        curriculum=SimpleNamespace(version=v4.COURSE),
        initialization=SimpleNamespace(sha256="b" * 64),
        control={"policy_dt_s": 0.01},
        observation={"actor_dim": 31},
        action={"dim": 6},
        reward={"version": v4.REWARD},
        assets={},
    )
    job.as_run_record = lambda: {
        "control": job.control,
        "observation": job.observation,
        "action": job.action,
        "reward": job.reward,
        "assets": job.assets,
    }
    job.assets = {
        "output_contract_sha256": "1" * 64,
        "runtime_template_sha256": "2" * 64,
        "delayed_execution": {},
        "motor_limits": {},
        "center_definition_canonical_json_sha256": "3" * 64,
        v4.ASSET_KEY: {
            "receive": {"path": "/tmp/r.json", "sha256": "4" * 64},
            "drop": {"path": "/tmp/d.json", "sha256": "5" * 64},
            "solver": DEFAULT,
            "physical_evidence": None,
        },
    }
    plant_sha = physical_identity(job)
    ev = {
        "version": "motion_v4_physical_gate_v1",
        "status": "PASSED",
        "ppo_updates": 0,
        "plant_sha256": plant_sha,
        "source_sha256": "b" * 64,
        "solver_request": DEFAULT,
        "grid_sha256": json_digest(
            [[h, v] for h in (0.05, 0.10, 0.15, 0.25, 0.35) for v in (0.0, 1.0, 2.0)]
        ),
        "has_both_modes_all_grid_points": True,
        "all_high_rows_touched": True,
        "high_closure_m": 0.0005,
        "high_wheel_penetration_m": 0.0001,
        "stair_down_verified": True,
        "stair_down_steps": 10,
        "rough_h1_verified": True,
        "dynamic_schedule_verified": True,
    }
    write_json(ev_path, ev)
    job.assets[v4.ASSET_KEY]["physical_evidence"] = {
        "path": str(ev_path),
        "sha256": file_sha256(ev_path),
    }
    assert require_physical_evidence(job)["status"] == "PASSED"

    ev_bad = dict(ev, stair_down_verified=False)
    write_json(ev_path, ev_bad)
    job.assets[v4.ASSET_KEY]["physical_evidence"]["sha256"] = file_sha256(ev_path)
    with pytest.raises(ValueError, match="stair_down_10"):
        require_physical_evidence(job)
    assert v3.COURSE != v4.COURSE
