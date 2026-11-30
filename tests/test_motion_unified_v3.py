"""CPU contracts for unified horizontal Motion050 v3 (brake, rise-launch, drop_catch, level turns)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from native_stand.artifacts.io import file_sha256, json_digest, write_json
from native_stand.artifacts.motion_relay_transfer import (
    RESOURCE_FAILURE_PREFIX,
    allocation_path,
    check_motion_replacement,
    replacement_path,
)
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.simulation.isaac.motion_unified_assets import (
    DEFAULT as DEFAULT_SOLVER,
)
from native_stand.simulation.isaac.motion_unified_assets import (
    TGS128,
    read_banks,
    require_physical_evidence,
)
from native_stand.simulation.isaac.motion_unified_poses import DROP_BANK, RECEIVE_BANK
from native_stand.simulation.isaac.motion_unified_runtime import UnifiedRuntime
from native_stand.tasks.motion import maneuver_targets
from native_stand.tasks.motion import unified_level as u
from native_stand.tasks.motion.split_course import SplitCourse, validate_configuration
from native_stand.tasks.motion.unified_progress import Progress
from native_stand.tasks.motion.unified_progress import report as unified_report
from native_stand.tasks.motion.unified_reward import (
    configuration as reward_configuration,
)
from native_stand.tasks.motion.unified_reward import (
    drop_masks,
    linear_density,
    vertical_columns,
)

FROZEN_TEST_SCOPE = "PORTABLE"


def _v3_course_cfg(execution_sha="a" * 64):
    return {
        "version": u.COURSE,
        "branch": "motion",
        "initial_DR_level": 1,
        "DR_amplitudes": [0.25, 0.5, 0.75, 1.0],
        "DR_enabled": True,
        "confirmations": 2,
        "regression_confirmations": 3,
        "regression_pass_fraction": 0.35,
        "minimum_ended": 16,
        "minimum_complete_fraction": 0.9,
        "task_pass_fraction": 0.7,
        "review_every_updates": 100,
        "command_program_version": u.PROGRAM,
        "teacher_prefix_fraction": 0.0,
        "old_confirmations_are_history": True,
        "rough_terrain": "FOUR_STATIC_H1",
        "symmetry": "flat standing and straight only; zero roll reference",
        "height_range_m": [0.2, 0.4],
        "height_020_decoder": "EXPLICIT_BC_LOADED_CENTER",
        "evidence": "normal ended on-policy episodes only; no independent certificate",
        "source_retention_scope": "unchanged qualified .34 nominal [zero,+3.6,-3.6] bank",
        "fractions": copy.deepcopy(u.FRACTIONS),
        "anchors": copy.deepcopy(u.ANCHORS),
        "targets": copy.deepcopy(u.TARGETS),
        "initial_levels": {a: 0 for a in u.AXES},
        "focus_weights": copy.deepcopy(u.WEIGHTS),
        "straight_limit_mps": 3.6,
        "pure_spin_limit_rad_s": 2.0,
        "minimum_signed_yaw_gain": 0.75,
        "retention_gate": {
            "nominal_pass": 0.95,
            "nominal_complete": 0.95,
            "DR_pass": 0.5,
            "DR_complete": 0.85,
        },
        "DR_progression": "shared_strength_independent_of_task_axes",
        "confirmation_execution_sha256": execution_sha,
        "terrain_by_axis": {},
        "basis": "test unified v3",
    }


def test_v3_course_layout_variants_and_drop_energy_conservation():
    cfg = validate_configuration(_v3_course_cfg())
    course = SplitCourse(u.COURSE)
    state = course.initial_state(cfg)
    stage = course.stage_config(0, 2048, state=state)
    assert sum(stage["slot_counts"]) == 2048
    assert len(stage["commands"]) <= 128
    assert len(stage["unified_levels"]) == len(stage["commands"])
    axes = set(stage["maneuver_tasks"])
    assert set(u.AXES) <= axes
    assert "low_stand025" in axes
    # Drop release conserves equivalent mechanical energy across freefall and injected modes.
    h = torch.tensor([0.05, 0.15, 0.25, 0.35, 0.05, 0.15, 0.25, 0.35])
    gap = torch.tensor([0.03] * 8)
    injected = torch.tensor([False, False, False, False, True, True, True, True])
    clearance, vz = u.drop_release(h, gap, injected)
    torch.testing.assert_close(clearance[:4], h[:4])
    torch.testing.assert_close(vz[:4], torch.zeros(4))
    torch.testing.assert_close(clearance[4:], gap[4:])
    energy_height = clearance + vz.square() / (2 * 9.81)
    torch.testing.assert_close(energy_height, h, atol=1e-6, rtol=0)
    assert (vz[4:] < 0).all()


def test_v3_modes_zero_roll_and_command_program_boundaries():
    cmd = torch.tensor(
        [
            [0.0, 0.0, 0.34],
            [2.0, 0.0, 0.34],
            [0.0, 1.5, 0.34],
            [2.0, 0.6, 0.34],
            [2.0, 0.15, 0.34],
            [0.0, 0.0, 0.25],
        ]
    )
    torch.testing.assert_close(u.roll_target(cmd), torch.zeros(6))
    axis = torch.tensor([0, 0, 0, u.TURN, u.MICRO, u.BRAKE])
    asym = torch.tensor([False, False, False, False, False, True])
    modes = u.modes(cmd, axis, asymmetric=asym, is_flat=torch.ones(6, dtype=torch.bool))
    assert modes["standing"].tolist() == [True, False, False, False, False, True]
    assert modes["straight"].tolist() == [False, True, False, False, True, False]
    assert modes["spin"].tolist() == [False, False, True, False, False, False]
    assert modes["travel_turn"].tolist() == [False, False, False, True, False, False]
    assert modes["straight_micro_yaw"].tolist() == [False, False, False, False, True, False]
    assert modes["symmetry_required"].tolist() == [True, True, False, False, True, False]
    # maneuver_targets allows ordinary anchors/level_turn, rejects state/wave-dependent axes.
    out = maneuver_targets.command_program(
        2.0,
        {"command_program_version": u.PROGRAM, "command": [2.0, 0.4, 0.34], "axis": "level_turn"},
    )
    assert out.shape == (3,)
    for transient in (
        "relay_brake025",
        "relay_brake_rise_launch",
        "drop_catch",
        "straight_micro_yaw",
    ):
        with pytest.raises(ValueError, match="runtime schedule"):
            maneuver_targets.command_program(
                2.0,
                {"command_program_version": u.PROGRAM, "command": [0, 0, 0.34], "axis": transient},
            )


def test_v3_reward_vertical_forgiveness_and_deadband():
    scale = {
        "linear_wide_mps": 0.8,
        "linear_narrow_mps": 0.1,
        "linear_weight": 4.0,
        "linear_tail_scale_mps": 0.3,
        "linear_tail_weight": -1.0,
        "narrow_mix": 0.25,
    }
    vel = torch.tensor([0.02, 0.02])
    cmd = torch.tensor([0.0, 0.0])
    track_stand, tail_stand = linear_density(vel, cmd, scale, full_zero_tracking=False)
    track_brake, tail_brake = linear_density(vel, cmd, scale, full_zero_tracking=True)
    # Within 0.03 m/s standing deadband, standing gets full peak tracking while braking tracks exact 0.
    assert track_stand[0] > track_brake[0]
    assert tail_stand[0] == pytest.approx(0.0)
    assert tail_brake[0] < 0.0

    axis = torch.tensor([u.DROP, u.DROP, u.DROP, 0])
    touch_ms = torch.tensor([-1, 100, 100, -1])
    air, buf = drop_masks(axis, touch_ms, 250)
    assert air.tolist() == [True, False, False, False]
    assert buf.tolist() == [False, True, True, False]
    air2, buf2 = drop_masks(axis, touch_ms, 500)
    assert air2.tolist() == [True, False, False, False]
    assert buf2.tolist() == [False, False, False, False]

    cols = vertical_columns(
        height_error=torch.full((4,), 0.10),
        vz=torch.full((4,), -1.5),
        height_rate=torch.zeros(4),
        deficit=torch.full((4,), 0.5),
        air=torch.tensor([True, False, False, False]),
        buffer=torch.tensor([False, True, False, False]),
    )
    assert cols["height"][:2].tolist() == [0.0, 0.0]
    assert cols["height"][2] > 0.0
    assert cols["support_force_deficit"][0].item() == 0.0
    assert cols["support_force_deficit"][1].item() == pytest.approx(-1.25)
    assert cols["support_force_deficit"][2].item() == pytest.approx(-0.5)
    assert reward_configuration()["drop_absorption_ms"] == 350


def test_v3_progress_brake_launch_and_drop_catch_causal_outcomes():
    prog = Progress(4, device="cpu")
    ids = torch.arange(4)
    prog.reset(ids, 0, torch.zeros(4))
    axis = torch.tensor([u.BRAKE, u.LAUNCH, u.DROP, u.DROP])
    target = torch.tensor([[0.0, 0.0], [1.6, 0.0], [1.0, 0.0], [1.0, 0.0]])
    goals = torch.tensor([0.25, 0.40, 0.34, 0.34])
    weight = torch.full((4,), 100.0)
    prog.release_height[2:] = 0.25
    prog.injected[2] = False
    prog.injected[3] = True
    valid = torch.ones(4, dtype=torch.bool)
    ended_bad = torch.zeros(4, dtype=torch.bool)
    pos = torch.zeros(4)
    for step in range(1, u.SHORT_STEPS + 1):
        tick = step * 10
        # Drop rows touch down at tick=100; row 3 hits body at tick=120.
        if tick >= 100:
            loads = torch.tensor([[40.0, 40.0], [40.0, 40.0], [50.0, 50.0], [50.0, 50.0]])
            body = torch.tensor([False, False, False, tick == 120])
            prog.native(torch.tensor([2, 3]), tick, loads[2:], body[2:])
        else:
            loads = torch.tensor([[40.0, 40.0], [40.0, 40.0], [0.0, 0.0], [0.0, 0.0]])
            prog.native(torch.tensor([2, 3]), tick, loads[2:], torch.zeros(2, dtype=torch.bool))
        # Row 0 brakes smoothly within 0.05m and stays quiet; row 1 brakes -> rises -> launches to 1.6 m/s.
        vx = torch.tensor([0.02, 0.02, 1.0, 1.0])
        h = torch.tensor([0.25, 0.25, 0.34, 0.34])
        if prog.rise_tick[1] >= 0:
            h[1] = 0.40
        if prog.launch_tick[1] >= 0:
            vx[1] = 1.65
        pos = pos + vx * 0.01
        posture = torch.zeros(4, 10)
        posture[:, 2:4] = 0.22 if tick == 150 else 0.30
        cmd = torch.stack((vx, torch.zeros(4), h), -1)
        cmd[0, 0] = 0.0
        cmd[1, 0] = 1.6 if prog.launch_tick[1] >= 0 else 0.0
        prog.observe(
            tick=tick,
            step=torch.full((4,), step, dtype=torch.long),
            axis=axis,
            command=cmd,
            target=target,
            goals=goals,
            valid=valid,
            ended_bad=ended_bad,
            score_window=torch.full((4,), step >= 225),
            posture=posture,
            height=h,
            clearance=torch.full((4,), 0.15),
            linear=torch.stack((vx, torch.zeros(4)), -1),
            yaw_rate=torch.zeros(4),
            position=pos,
            weight=weight,
            load=loads,
        )
    passed, packed, _pose = prog.summary(
        ids, axis, torch.full((4,), 75.0), target, torch.zeros(4, dtype=torch.bool)
    )
    assert passed.tolist() == [True, True, True, False]
    drop_rep = unified_report(2, packed[2:].sum(0).tolist(), "drop_catch")
    assert drop_rep["contacted_episodes"] == 2
    assert drop_rep["no_body_contact_fraction"] == pytest.approx(0.5)
    assert drop_rep["settled_within_1s_fraction"] == pytest.approx(0.5)
    assert drop_rep["freefall_within_1s_fraction"] == pytest.approx(1.0)
    assert drop_rep["injected_within_1s_fraction"] == pytest.approx(0.0)
    assert drop_rep["mean_episode_minimum_leg_length_m"] == pytest.approx(0.22)
    launch_rep = unified_report(1, packed[1].tolist(), "relay_brake_rise_launch")
    assert launch_rep["brake_acquired_episodes"] == 1
    assert launch_rep["release_episodes"] == 1
    assert launch_rep["speed_thresholds"][1]["reached_episodes"] == 1


def test_v3_assets_bank_and_physical_evidence_gate(tmp_path):
    names = ["j0", "j1", "j2", "j3", "j4", "j5"]
    asset_sha = "1" * 64

    def receive_row(h):
        return dict(
            height_m=h + 0.001,
            quaternion=[0.0, 0.0, 0.0, 1.0],
            q=[0.0] * 6,
            dq=[0.0] * 6,
            wheel_gain=[-16.0, -16.0],
            angular_w=[0.0, 0.0, 0.0],
            wheel_gaps_m=[0.001, 0.001],
            min_gap_m=0.001,
            chassis_gap_m=0.10,
            closure_m=1e-6,
            nominal_height_m=h,
            geometry_envelope_fraction=1.0,
            vertical_mps=0.0,
        )

    def drop_row(length):
        return dict(
            height_m=length + 0.06,
            quaternion=[0.0, 0.0, 0.0, 1.0],
            q=[0.0] * 6,
            dq=[0.0] * 6,
            wheel_gain=[-16.0, -16.0],
            angular_w=[0.0, 0.0, 0.0],
            wheel_gaps_m=[0.0, 0.0],
            min_gap_m=0.0,
            chassis_gap_m=0.12,
            closure_m=1e-6,
            nominal_leg_length_m=length,
            hip_to_wheel_lengths_m=[length, length],
        )

    rec_path = write_json(
        tmp_path / "receive.json",
        dict(
            version=RECEIVE_BANK,
            asset_sha256=asset_sha,
            joint_names=names,
            levels=[
                [receive_row(h) for h in u.RECEIVE_HEIGHTS for _ in range(4)]
                for _ in u.RECEIVE_LEVELS
            ],
        ),
    )
    drp_path = write_json(
        tmp_path / "drop.json",
        dict(
            version=DROP_BANK,
            asset_sha256=asset_sha,
            joint_names=names,
            levels=[
                [drop_row(length) for length in u.DROP_LENGTHS for _ in range(5)]
                for _ in u.DROP_LEVELS
            ],
        ),
    )
    source_sha = "2" * 64
    plant_sha = "3" * 64
    ev_payload = dict(
        version="motion_v3_drop_physical_gate_v1",
        status="PASSED",
        ppo_updates=0,
        plant_sha256=plant_sha,
        source_sha256=source_sha,
        solver_request=DEFAULT_SOLVER,
        grid_sha256=json_digest(
            [[h, v] for h in (0.05, 0.10, 0.15, 0.25, 0.35) for v in (0.0, 1.0, 2.0)]
        ),
        has_both_modes_all_grid_points=True,
        all_high_rows_touched=True,
        high_closure_m=0.0012,
        high_wheel_penetration_m=0.0005,
    )
    ev_path = write_json(tmp_path / "evidence.json", ev_payload)
    job = SimpleNamespace(
        curriculum=SimpleNamespace(version=u.COURSE),
        model=SimpleNamespace(actor_input=31, critic_input=881),
        action=SimpleNamespace(
            version="motion_multiheight020_support_center_050_80_v1",
            leg_scale_rad=0.5,
            wheel_scale_rad_s=80.0,
        ),
        control=SimpleNamespace(effort_limits_nm=[40.0, 40.0, 4.8, 40.0, 40.0, 4.8]),
        initialization=SimpleNamespace(sha256=source_sha),
        assets={
            u.ASSET_KEY: {
                "receive": {"path": str(rec_path), "sha256": file_sha256(rec_path)},
                "drop": {"path": str(drp_path), "sha256": file_sha256(drp_path)},
                "solver": DEFAULT_SOLVER,
                "physical_evidence": {"path": str(ev_path), "sha256": file_sha256(ev_path)},
            }
        },
    )
    banks = read_banks(job, expected_asset_sha256=asset_sha)
    assert len(banks) == 2
    # Patch physical_identity to verify strict matching against solver, closure, penetration.
    import native_stand.simulation.isaac.motion_unified_assets as mua

    orig_identity = mua.physical_identity
    try:
        mua.physical_identity = lambda _j: plant_sha
        assert require_physical_evidence(job)["status"] == "PASSED"
        job.assets[u.ASSET_KEY]["solver"] = TGS128
        with pytest.raises(ValueError, match="physical qualification differs"):
            require_physical_evidence(job)
        job.assets[u.ASSET_KEY]["solver"] = DEFAULT_SOLVER
        bad = write_json(tmp_path / "bad_ev.json", {**ev_payload, "high_closure_m": 0.0025})
        job.assets[u.ASSET_KEY]["physical_evidence"] = {
            "path": str(bad),
            "sha256": file_sha256(bad),
        }
        with pytest.raises(ValueError, match="physical qualification differs"):
            require_physical_evidence(job)
        job.assets[u.ASSET_KEY]["physical_evidence"] = None
        with pytest.raises(ValueError, match="zero-PPO 25–35 cm"):
            require_physical_evidence(job)
    finally:
        mua.physical_identity = orig_identity


def test_v3_runtime_probe_and_zero_update_replacement_for_new_contract(tmp_path, monkeypatch):
    # Replacement may update execution_sha256 when retiring an uncharged zero-update allocation.
    donor, old, new = (tmp_path / n for n in ("donor", "old_v2", "new_v3"))
    failure = RESOURCE_FAILURE_PREFIX + "99: /opt/isaac/python')"

    def ref(path, value):
        write_json(path, value)
        return dict(path=str(path), sha256=file_sha256(path))

    prior = dict(
        paired_run=str(donor),
        policy="motion",
        stair_credit_transferred=False,
        settlement_sha256="a" * 64,
        already_consumed_updates=1060,
        remaining_before_allocation=8940,
        allocations=[
            dict(
                run_id=old.name,
                run_path=str(old),
                branch="motion",
                formal_updates=8940,
                smoke_updates=0,
                source_sha256="b" * 64,
                output_contract_sha256="c" * 64,
                execution_sha256="d" * 64,
            )
        ],
    )
    before = ref(allocation_path(donor), prior)
    state = ref(
        old / "state.json",
        dict(
            run_id=old.name,
            status="FAILED",
            updates_used=0,
            samples_used=0,
            latest_model=None,
            failure=failure,
        ),
    )
    budget = ref(
        old / "budget.json",
        dict(
            limits=dict(formal=8940, smoke=0),
            used=dict(formal=0, smoke=0),
            attempts=dict(a=dict(stage="formal", status="FAILED", updates=0, reason=failure)),
        ),
    )
    now = dict(
        **{k: v for k, v in prior.items() if k != "allocations"},
        replaces_allocation=before,
        allocations=[
            {
                **prior["allocations"][0],
                "run_id": new.name,
                "run_path": str(new),
                "execution_sha256": "e" * 64,
            }
        ],
        retired_unstarted_runs=[dict(state=state, budget=budget)],
    )
    ref(replacement_path(donor), now)
    check_motion_replacement(RuntimePaths(), donor, replacement_path(donor), now)

    # UnifiedRuntime reset_pose honors probe_cases and warms adopted wheel target.
    sdk = ModuleType("isaaclab.utils.math")
    sdk.quat_mul = lambda _r, q: q
    noise = ModuleType("runtime_support")
    noise.noise = lambda ep, ids, width, seed: torch.zeros(len(ids), width)
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", sdk)
    monkeypatch.setitem(sys.modules, "runtime_support", noise)
    n = 2
    z = lambda *d: torch.zeros(n, *d)  # noqa: E731
    names = [f"j{i}" for i in range(6)]
    written = {}
    robot = SimpleNamespace(
        joint_names=names,
        data=SimpleNamespace(
            body_mass=SimpleNamespace(torch=z(4).fill_(2.0)),
            root_pos_w=SimpleNamespace(torch=z(3)),
        ),
    )
    for name, field in (
        ("root_pose", "root_pose"),
        ("root_velocity", "root_velocity"),
        ("joint_position", "position"),
        ("joint_velocity", "velocity"),
    ):
        setattr(
            robot,
            f"write_{name}_to_sim_index",
            lambda *, _n=name, _f=field, env_ids, **kw: written.__setitem__(
                _n, (env_ids.tolist(), kw[_f].clone())
            ),
        )
    buffers = SimpleNamespace(
        episodes=z().long(),
        adopted=z(6),
        requested=z(6),
        targets=z(16, 6).transpose(0, 1),
        prev_target=z(6),
        older_target=z(6),
    )
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        stage_spec={
            "command_program_version": u.PROGRAM,
            "maneuver_tasks": ["standing", "drop_catch"],
            "unified_levels": [-1, 0],
            "sampling_slots": [0, 1],
        },
        command_index=torch.tensor([0, 1]),
        ids=list(range(6)),
        robot=robot,
        sensor=SimpleNamespace(
            body_names=["robot", "left_wheel", "right_wheel", "guide_wheel_0"],
            data=SimpleNamespace(net_forces_w=SimpleNamespace(torch=torch.zeros(n, 4, 3))),
        ),
        wheel_sensor_ids=[1, 2],
        motion_timing=SimpleNamespace(tick=0, base=buffers),
        scene=SimpleNamespace(env_origins=z(3)),
        DR_static_ground_angle=z(),
        initial_leg_targets=z(4),
        leg_target=z(4),
        wheel_target=z(2),
        executed_leg=z(4),
        executed_wheel=z(2),
        student_previous_physical=z(6),
        student_h0=z(),
        target_xy=torch.tensor([[0.0, 0.0], [2.0, 0.0]]),
        _motion_reset_epoch=0,
    )
    rec_bank = dict(
        joint_names=names,
        levels=[
            [
                dict(
                    height_m=0.251,
                    quaternion=[0, 0, 0, 1],
                    q=[0.1] * 6,
                    dq=[0.0] * 6,
                    wheel_gain=[-16.0, -16.0],
                    angular_w=[0, 0, 0],
                    vertical_mps=0.0,
                )
            ]
        ],
    )
    drop_bank = dict(
        joint_names=names,
        levels=[
            [
                dict(
                    height_m=0.30,
                    quaternion=[0, 0, 0, 1],
                    q=[0.2] * 6,
                    dq=[0.0] * 6,
                    wheel_gain=[-16.0, -16.0],
                    angular_w=[0, 0, 0],
                )
            ]
        ],
    )
    rt = UnifiedRuntime(env, [rec_bank, drop_bank])
    assert rt.nonwheels.tolist() == [0]
    rt.probe_cases = torch.tensor([[0, 0, 0.0, 0, 0.03], [0, 0, 0.35, 1, 0.03]])
    seeded = rt.reset_pose(torch.tensor([0, 1]))
    assert seeded.tolist() == [1]
    assert written["root_pose"][1][0, 2].item() == pytest.approx(0.33)
    assert written["root_velocity"][1][0, 1].item() == pytest.approx(2.0)
    assert written["root_velocity"][1][0, 2].item() == pytest.approx(-math.sqrt(2 * 9.81 * 0.32))
    assert written["joint_velocity"][1][0, 2].item() == pytest.approx(-32.0)
    rt.after_execution_reset(torch.tensor([0, 1]), seeded)
    torch.testing.assert_close(buffers.adopted[1, [2, 5]], env.executed_wheel[1])


def test_explicit_model_index_allows_hdd_run_root_with_existing_registry(tmp_path):
    from native_stand.artifacts.io import read_json
    from native_stand.experiments.config import load_job_config
    from native_stand.experiments.owner import create_run

    ssd = tmp_path / "ssd"
    hdd = tmp_path / "hdd"
    ssd.mkdir()
    hdd.mkdir()
    registry = write_json(ssd / "models.json", {"schema_version": 1, "models": {}})
    cfg_path = write_json(
        hdd / "job.json",
        {
            "preset": "motion48_supported_v1",
            "name": "hdd_index_check",
            "assets": {"model_index": str(registry)},
        },
    )
    job = load_job_config(cfg_path)
    run_dir = create_run(job, runs_root=hdd, run_id="hdd_index_check")
    record = read_json(run_dir / "run.json")
    assert Path(record["model_index"]) == registry.resolve()
    assert run_dir.parent == hdd.resolve()
    assert not (hdd / "models.json").exists()


def test_v4_downhill_layout_and_progression_keep_v3_anchors():
    from native_stand.artifacts.io import read_json
    from native_stand.tasks.motion import downhill

    delta = read_json(
        Path(__file__).resolve().parents[1] / "configs/jobs/motion050_downhill_v4_overrides.json"
    )
    cfg = _v3_course_cfg()
    for key, value in delta["assets"]["branch_course"].items():
        if isinstance(value, dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    assert delta["assets"][downhill.SCENE_KEY] == downhill.geometry_configuration()
    assert delta["reward"]["fields"]["downhill"] == downhill.reward_configuration()
    course = SplitCourse(u.DOWNHILL_COURSE)
    state = course.initial_state(cfg)
    stage = course.stage_config(0, 2048, state=state)
    assert sum(stage["slot_counts"]) == 2048
    assert sum(
        n for n, riser in zip(stage["slot_counts"], stage["downhill_risers"], strict=True) if riser
    ) / 2048 == pytest.approx(0.091, abs=0.001)
    assert [step for step in stage["downhill_risers"] if step] == [1, 1]
    assert [
        (ax, cmd)
        for ax, cmd, count in zip(
            stage["maneuver_tasks"], stage["commands"], stage["downhill_risers"], strict=True
        )
        if count
    ] == [(downhill.AXIS, [1, 0]), (downhill.AXIS, [1, 0])]
    before = SplitCourse(u.COURSE).initial_state(_v3_course_cfg())
    old_stage = SplitCourse(u.COURSE).stage_config(0, 2048, state=before)
    for key, number in zip(old_stage["cohort_keys"], old_stage["slot_counts"], strict=True):
        if "focus_drop_catch" not in key[-1]:
            assert stage["slot_counts"][stage["cohort_keys"].index(key)] == number

    from native_stand.tasks.motion.maneuver_statistics import RESPONSE_VERSION

    def review():
        rows = []
        for key, slot, p, axis, purpose in zip(
            stage["cohort_keys"],
            stage["slot_counts"],
            stage["identified_profiles"],
            stage["maneuver_tasks"],
            stage["cohort_purposes"],
            strict=True,
        ):
            success = axis == downhill.AXIS or not purpose.startswith("focus_")
            rows.append(
                dict(
                    key=key,
                    slot_count=slot,
                    profile=p,
                    purpose=purpose,
                    axis=axis,
                    ended_episodes=32,
                    completed_episodes=32,
                    pass_fraction=1.0 if success else 0.45,
                )
            )
        return dict(version=RESPONSE_VERSION, stage_revision=stage["id"], rows=rows)

    state, first = course.advance(state, review(), 100, envs=2048)
    state, second = course.advance(state, review(), 200, envs=2048)
    assert not first["decisions"][downhill.AXIS]["promoted"]
    assert second["decisions"][downhill.AXIS]["promoted"]
    assert state["levels"]["drop_catch"] == 0
    rebuilt = course.stage_config(state["stage"], 2048, state=state)
    assert [riser for riser in rebuilt["downhill_risers"] if riser] == [3, 3]


def test_v4_visible_command_does_not_change_with_descent_phase():
    age = torch.tensor([0.0, 1.0, 1.3, 1.6, 4.3, 6.2])
    n = len(age)
    xy = torch.tensor([[1.0, 0]]).expand(n, -1)
    height = torch.full((n,), 0.34)
    axis = torch.full((n,), u.DOWNHILL)
    scheduled, rate = u.schedule(
        age, xy, height, axis, torch.full_like(age, -1), torch.full_like(age, -1), torch.zeros(n, 4)
    )
    assert torch.equal(scheduled, torch.cat((xy, height[:, None]), -1))
    assert torch.equal(rate, torch.zeros_like(rate))
    assert not u.modes(scheduled, axis, asymmetric=torch.zeros(n, dtype=torch.bool), is_flat=None)[
        "symmetry_required"
    ].any()


def test_v5_course_routes_all_terrains_and_protects_the_relay_and_base_quotas():
    from native_stand.artifacts.io import read_json

    root = Path(__file__).resolve().parents[1] / "configs/jobs"
    cfg = _v3_course_cfg()
    for name in ("motion050_downhill_v4_overrides", "motion050_downhill_matrix_v5_overrides"):
        for key, value in read_json(root / f"{name}.json")["assets"]["branch_course"].items():
            if isinstance(value, dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    course = SplitCourse(u.MIXED_COURSE)
    state = course.initial_state(cfg)
    envs = 2048
    stage = course.stage_config(0, envs, state=state)
    counts = dict.fromkeys(cfg["targets"], 0)
    base = 0
    for count, axis, purpose, terrain, steps in zip(
        stage["slot_counts"],
        stage["maneuver_tasks"],
        stage["cohort_purposes"],
        stage["terrain_families"],
        stage["downhill_risers"],
        strict=True,
    ):
        if not purpose.startswith("focus_"):
            base += count
        else:
            counts[axis] += count
        if steps:
            assert terrain == u.DOWNHILL_AXIS and steps == 1
    assert base / envs == pytest.approx(0.35, abs=0.001)
    assert (counts["relay_brake025"] + counts["relay_brake_rise_launch"]) / envs == pytest.approx(
        0.20, abs=0.003
    )
    assert 0.10 <= counts[u.DOWNHILL_AXIS] / envs <= 0.13
    assert all(counts.values())
    assert set(stage["terrain_families"]) == {"flat", u.DOWNHILL_AXIS, *u.ROUGH_FAMILIES.values()}
    assert all(
        stage["slot_counts"][i]
        for i, t in enumerate(stage["terrain_families"])
        if t in u.ROUGH_FAMILIES.values()
    )
    p = torch.tensor([[2.0, 0.0]] * 9)
    age = torch.tensor([2.0, 6.0, 8.0] * 3)
    kind = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert u.dynamic_speed(age, p, kind).tolist() == pytest.approx([2, 0, -2, 0.8, 1, -1, 2, 0, -2])


def test_v6_course_advances_geometry_speed_and_start_surfaces_as_one_condition():
    from native_stand.artifacts.io import read_json
    from native_stand.tasks.motion import downhill as d

    root = Path(__file__).resolve().parents[1] / "configs/jobs"
    cfg = _v3_course_cfg()
    for name in (
        "motion050_downhill_v4_overrides",
        "motion050_downhill_matrix_v5_overrides",
        "motion050_progressive_downhill_v6_overrides",
    ):
        raw = read_json(root / f"{name}.json")
        for key, value in raw["assets"]["branch_course"].items():
            if isinstance(value, dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    assert raw["reward"]["fields"]["downhill"] == d.reward_configuration(progressive=True)
    course = SplitCourse(u.PROGRESSIVE_COURSE)
    identities = set()
    for level, (risers, speed) in enumerate(d.PROGRESSIVE_STAGES):
        cfg["initial_levels"][d.AXIS] = level
        state = course.initial_state(cfg)
        stage = course.stage_config(0, 2048, state=state)
        condition = course._conditions(state, 2048)[d.AXIS]
        identities.add(condition["sha256"])
        assert condition["conditions"]["descending_speed_mps"] == speed
        assert condition["conditions"]["descending_risers"] == risers
        counts = dict.fromkeys((0, 1, 2), 0)
        for n, actual, command, first in zip(
            stage["slot_counts"],
            stage["downhill_risers"],
            stage["commands"],
            stage["downhill_start_treads"],
            strict=True,
        ):
            if actual:
                assert actual == risers and command == [speed, 0.0]
                counts[first] += n
            else:
                assert first == 0
        assert sum(counts.values()) / 2048 == pytest.approx(0.117, abs=0.002)
        if risers == 1:
            assert counts[1] == counts[2] == 0
        else:
            assert counts[0] / sum(counts.values()) == pytest.approx(0.70, abs=0.02)
            assert min(counts.values()) >= 16
        assert state["general_DR_frontier"] == 1
    assert len(identities) == len(d.PROGRESSIVE_STAGES)
    with pytest.raises(ValueError, match="capped"):
        course.initial_state(dict(cfg, DR_amplitudes=[0.25, 0.50, 0.75]))


def test_v6_modes_keep_small_yaw_height_turns_asymmetric_without_tilting():
    cmd = torch.tensor(
        [
            [1, 0.12, 0.25],
            [1, 0.01, 0.40],
            [1, 0, 0.25],
            [0, 2, 0.34],
            [1, 0.20, 0.34],
            [1, 0, 0.34],
            [0, 0, 0.25],
            [1, 0, 0.34],
            [0.5, 0, 0.34],
            [0, 0, 0.34],
            [1, 0, 0.34],
        ]
    )
    axes = torch.tensor(
        [
            u.MULTI_HEIGHT,
            u.MULTI_HEIGHT,
            u.MULTI_HEIGHT,
            0,
            u.MICRO,
            u.DYNAMIC,
            u.BRAKE,
            u.ROUGH,
            u.DOWNHILL,
            u.DROP,
            u.DROP,
        ]
    )
    out = u.modes(
        cmd,
        axes,
        progressive=True,
        turning_height=torch.tensor([True, True] + [False] * 9),
        asymmetric=torch.tensor([False] * 6 + [True, False, False, True, False]),
        is_flat=torch.tensor([True] * 7 + [False, False, True, True]),
    )
    assert out["symmetry_required"].tolist() == [
        False,
        False,
        True,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    assert torch.equal(u.roll_target(cmd), torch.zeros(len(cmd)))


def test_v6_relaxes_only_dr_brake_and_static_drop_scoring_deadlines():
    from native_stand.tasks.motion.unified_progress import Progress

    p = Progress(8, device="cpu", progressive=True)
    p.brake_tick[:4] = 90
    p.tail_count[:4] = p.tail_good[:4] = 50
    p.launch_tick[2:4] = 140
    p.hit_tick[2:4, 0] = 180
    p.settle_ms[4:] = torch.tensor([1390, 1410, 990, 1010])
    axis = torch.tensor([u.BRAKE, u.BRAKE, u.LAUNCH, u.LAUNCH] + [u.DROP] * 4)
    target = torch.tensor([[v, 0.0] for v in (0, 0, 1.4, 1.4, 0, 0, 1, 1)])
    passed, _, _ = p.summary(
        torch.arange(8),
        axis,
        torch.ones(8),
        target,
        torch.zeros(8, dtype=torch.bool),
        is_dr=torch.tensor([False, True] * 4),
    )
    assert passed.tolist() == [False, True, False, True, True, False, True, False]
