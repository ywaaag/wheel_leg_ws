"""CPU contracts on the route to independent Motion's actual V4 worker."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from native_stand.artifacts.io import file_sha256, write_json
from native_stand.artifacts.motion_relay_transfer import (
    allocation_path,
    check_motion_replacement,
    check_paired_resume,
    replacement_path,
    settled_motion_credit,
)
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.simulation.isaac.motion_backend import check_receive_compute_admission
from native_stand.simulation.isaac.motion_relay_runtime import RelayRuntime
from native_stand.tasks.motion.maneuver_program import receive_tensor_program
from native_stand.tasks.motion.relay_receive import Response, quality, report

FROZEN_TEST_SCOPE = "PORTABLE"


def test_one_replacement_retires_old_motion_path_only_after_zero_charge(tmp_path):
    from native_stand.artifacts.motion_relay_transfer import RESOURCE_FAILURE_PREFIX

    donor, old, new = (tmp_path / n for n in ("donor", "old_motion", "new_motion"))
    failure = RESOURCE_FAILURE_PREFIX + "11: /opt/isaac/python')"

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
    check_motion_replacement(RuntimePaths(), donor, allocation_path(donor), prior)
    previous_budget = dict(
        limits=dict(formal=8940, smoke=0),
        used=dict(formal=0, smoke=0),
        attempts=dict(a=dict(stage="formal", status="FAILED", updates=0, reason=failure)),
    )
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
    budget = ref(old / "budget.json", previous_budget)
    now = dict(
        **{k: v for k, v in prior.items() if k != "allocations"},
        replaces_allocation=before,
        allocations=[{**prior["allocations"][0], "run_id": new.name, "run_path": str(new)}],
        retired_unstarted_runs=[dict(state=state, budget=budget)],
    )
    ref(replacement_path(donor), now)
    check_motion_replacement(RuntimePaths(), donor, replacement_path(donor), now)
    assert file_sha256(allocation_path(donor)) == before["sha256"]
    with pytest.raises(ValueError, match="retired"):
        check_motion_replacement(RuntimePaths(), donor, allocation_path(donor), prior)
    previous_budget["used"]["formal"] = 1
    now["retired_unstarted_runs"][0]["budget"] = ref(old / "budget.json", previous_budget)
    with pytest.raises(ValueError, match="before learning"):
        check_motion_replacement(RuntimePaths(), donor, replacement_path(donor), now)


def test_zero_update_resource_refusal_retries_original_worker_handoff_and_preserves_ledger(
    tmp_path, monkeypatch
):
    from native_stand.artifacts.checkpoint import save_full
    from native_stand.artifacts.motion_relay_transfer import RESOURCE_FAILURE_PREFIX
    from native_stand.experiments import owner
    from native_stand.experiments.state import RunStateStore

    directory = tmp_path / "motion_receive"
    start = save_full(
        tmp_path / "initial.pt",
        dict(actor={}, critic={}, optimizer={}, std={}, rng={}, counters={}),
    )
    (directory / "checkpoints").mkdir(parents=True)
    attempt = directory / "formal_previous"
    attempt.mkdir()
    record = dict(
        config=dict(
            task="motion",
            backend="isaac",
            algorithm="ppo",
            assets={"motion_relay_receive_bank": {"path": "bound"}},
            initialization=dict(mode="full", checkpoint=str(start), sha256=file_sha256(start)),
        )
    )
    store = RunStateStore(directory)
    store.create(run_id=directory.name, owner={"pid": 1}, stage="formal")
    store.claim(attempt_id="a", stage="formal")
    fault = RESOURCE_FAILURE_PREFIX + "2: /opt/isaac/python')"
    state = store.terminal("FAILED", failure=fault)
    book = {
        "authorized": True,
        "used": {"smoke": 0, "formal": 0},
        "limits": {"smoke": 0, "formal": 8940},
        "attempts": {
            "a": dict(
                stage="formal", status="FAILED", reason=fault, updates=0, output_dir=str(attempt)
            )
        },
    }
    budget = write_json(directory / "budget.json", book)
    sealed_budget = file_sha256(budget)
    monkeypatch.setattr(owner, "process_state", lambda pid: {"alive": False})
    plan = owner.plan_initialization_retry(directory, record)
    assert plan["checkpoint_sha256"] == file_sha256(start)
    owner._arm_initialization_retry(directory, plan, "formal")
    assert store.read()["status"] == "SUBMITTED"
    archive = attempt / "terminal_before_initialization_retry.json"
    assert store.read()["previous_failures"][0]["terminal_record"] == str(archive)
    assert archive.is_file() and file_sha256(budget) == sealed_budget
    with pytest.raises(ValueError, match="settled state/ledger"):
        owner._arm_initialization_retry(directory, plan, "formal")
    store.claim(attempt_id="b", stage="formal")
    assert store.read()["updates_used"] == 0
    assert store.read()["attempt_id"] != state["attempt_id"]


def test_preflight_blocks_a_stair_or_foreign_compute_owner_even_with_free_memory(monkeypatch):
    from native_stand.simulation.isaac import motion_backend

    job = SimpleNamespace(assets={"physical_gpu_uuid": "GPU-4080"})
    display = "GPU-4080, 9230, /usr/NX/bin/nxnode.bin\n"
    other_gpu = "GPU-other, 111, /usr/bin/python\n"
    monkeypatch.setattr(
        motion_backend.subprocess, "check_output", lambda *a, **k: display + other_gpu
    )
    assert check_receive_compute_admission(job)["compute_blockers"] == []
    monkeypatch.setattr(
        motion_backend.subprocess,
        "check_output",
        lambda *a, **k: display + "GPU-4080, 2626991, /isaac/bin/python\n",
    )
    with pytest.raises(RuntimeError, match="2626991"):
        check_receive_compute_admission(job)


def test_shared_admission_keeps_reserved_session_exclusion(monkeypatch):
    from native_stand.simulation.isaac import motion_backend

    session = "00000000-0000-0000-0000-000000000111"
    job = SimpleNamespace(
        assets={
            "physical_gpu_uuid": "GPU-4080",
            "motion_relay_gpu_sharing": {"mode": "shared", "excluded_sessions": [session]},
        }
    )
    monkeypatch.setattr(
        motion_backend.subprocess, "check_output", lambda *a, **k: "GPU-4080, 267, /bin/python\n"
    )
    monkeypatch.setattr(
        motion_backend.Path, "read_bytes", lambda p: b"viewer.py" if p.name == "cmdline" else b""
    )
    assert check_receive_compute_admission(job)["allowed"][0]["pid"] == 267
    monkeypatch.setattr(
        motion_backend.Path,
        "read_bytes",
        lambda p: b"viewer.py" if p.name == "cmdline" else b"HAPI_SESSION_ID=" + session.encode(),
    )
    with pytest.raises(RuntimeError, match="reserved simulation"):
        check_receive_compute_admission(job)


def test_shared_admission_can_name_one_formal_stair_run_without_admitting_probes(
    tmp_path, monkeypatch
):
    from native_stand.simulation.isaac import motion_backend

    run = write_json(
        tmp_path / "run.json",
        dict(
            run_id=tmp_path.name,
            config=dict(task="stair", backend="isaac", algorithm="ppo", assets={}),
        ),
    )
    state = write_json(
        tmp_path / "state.json",
        dict(run_id=tmp_path.name, worker_pid=267, status="RUNNING", stage="formal"),
    )
    session = "00000000-0000-0000-0000-000000000111"
    tag = b"HAPI_SESSION_ID=" + session.encode()
    job = SimpleNamespace(
        assets={
            "physical_gpu_uuid": "GPU-4080",
            "motion_relay_gpu_sharing": {
                "mode": "shared",
                "excluded_sessions": [session],
                "approved_stair_runs": [
                    dict(path=str(tmp_path), session=session, run_sha256=file_sha256(run))
                ],
            },
        }
    )
    args = b"/bin/python\0-m\0native_stand.experiments.worker\0--run-dir\0" + str(tmp_path).encode()
    monkeypatch.setattr(
        motion_backend.subprocess, "check_output", lambda *a, **k: "GPU-4080, 267, /bin/python\n"
    )
    monkeypatch.setattr(
        motion_backend.Path, "read_bytes", lambda p: args if p.name == "cmdline" else tag
    )
    # File SHA verification uses an independent open/read, not just a process name.
    assert check_receive_compute_admission(job)["allowed"][0]["pid"] == 267
    write_json(state, dict(run_id=tmp_path.name, worker_pid=269, status="RUNNING", stage="formal"))
    with pytest.raises(RuntimeError, match="reserved simulation"):
        check_receive_compute_admission(job)
    args = b"/bin/python\0/opt/capture_stair_zero_ppo.py\0--run-dir\0" + str(tmp_path).encode()
    with pytest.raises(RuntimeError, match="reserved simulation"):
        check_receive_compute_admission(job)


def test_window_waits_for_real_support_tracks_velocity_from_both_origins_and_counts_failures():
    r = Response(3, "cpu")
    r.height.fill_(0.25)
    r.speed.fill_(0.75)
    r.last_position.fill_(0)
    cohort = torch.full((3,), 4)
    endpoint = torch.tensor([2.2, 2.2, 1.6])
    state, post = torch.zeros(3, 14), torch.zeros(3, 10)
    vel, forward = torch.zeros(3, 2), torch.zeros(3)
    weight = torch.full((3,), 100.0)
    alive = torch.ones(3, dtype=torch.bool)
    state[:, 13] = 0.10
    for n in range(1, 121):
        age = torch.full((3,), n / 100)
        state[:, 6] = 0.25 if n < 30 else 0.40
        vel[:, 0] = 0.75 if n < 40 else (1.6 if n < 60 else 2.05)
        forward += vel[:, 0] * 0.01
        stable, _ = quality(
            torch.tensor([[35.0, 35.0], [70.0, 0.0], [35.0, 35.0]]),
            weight,
            post,
            state[:, 13],
            vel,
        )
        r.observe(
            age,
            cohort,
            alive=alive,
            ended=~alive,
            state=state,
            healthy=stable,
            planar_velocity=vel,
            forward_position=forward,
            command=endpoint,
        )
        if n == 34:
            assert r.high[0] < 0  # five stable .40 steps are not six.
        if n == 39:
            targets, _ = receive_tensor_program(
                age,
                torch.stack((endpoint, endpoint * 0), -1),
                torch.full_like(endpoint, 0.4),
                cohort,
                r.height,
                r.speed,
                r.rise,
                r.launch,
            )
            assert targets[1].tolist() == pytest.approx([0.75, 0.0, 0.25])
    passed, packed = r.end(torch.arange(3), cohort, endpoint)
    result = report(3, packed.sum(0), receive=True)
    assert passed.tolist() == [True, False, True]
    assert result["catch_fraction"] == pytest.approx(2 / 3)
    assert result["actual_raise_time_s"] == pytest.approx(0.35)
    one5, two = result["speed_thresholds"][1:]
    assert (one5["attempted_episodes"], one5["reached_episodes"]) == (3, 2)
    assert (two["attempted_episodes"], two["reached_episodes"]) == (2, 1)
    assert two["time_from_entry_s"] == pytest.approx(0.64)
    assert two["forward_travel_from_entry_m"] > 0.65
    assert two["forward_travel_from_launch_m"] < two["forward_travel_from_entry_m"]
    r.reset(torch.tensor([0]))
    assert r.catch.tolist() == pytest.approx([-1, -1, 0.06])
    assert (r.first_hit_s[0] == -1).all()


def test_receive_reset_keeps_flat_rows_and_warms_execution_from_real_seeded_state(monkeypatch):
    sdk = ModuleType("isaaclab.utils.math")
    sdk.quat_mul = lambda _rotation, quats: quats
    noise = ModuleType("runtime_support")
    noise.noise = lambda ep, ids, width, seed: torch.zeros(len(ids), width)
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", sdk)
    monkeypatch.setitem(sys.modules, "runtime_support", noise)
    n = 3
    z = lambda *dims: torch.zeros(n, *dims)  # noqa: E731
    names = [f"j{i}" for i in range(6)]
    robot = SimpleNamespace(
        joint_names=names, data=SimpleNamespace(body_mass=SimpleNamespace(torch=z(4).fill_(2)))
    )
    written = {}
    for name, field in (
        ("root_pose", "root_pose"),
        ("root_velocity", "root_velocity"),
        ("joint_position", "position"),
        ("joint_velocity", "velocity"),
    ):

        def capture(*, label=name, key=field, env_ids, **kw):
            written[label] = (env_ids.tolist(), kw[key].clone())

        setattr(robot, f"write_{name}_to_sim_index", capture)
    buffers = SimpleNamespace(
        episodes=z().long(),
        adopted=z(6),
        requested=z(6),
        targets=z(32, 6).transpose(0, 1),
        prev_target=z(6),
        older_target=z(6),
    )
    e = SimpleNamespace(
        num_envs=n,
        device="cpu",
        stage_spec={"relay_receive_levels": [-1, 0]},
        command_index=torch.tensor([0, 1, 0]),
        maneuver_relay_cohort=torch.tensor([0, 4]),
        ids=list(range(6)),
        robot=robot,
        motion_timing=SimpleNamespace(base=buffers),
        scene=SimpleNamespace(env_origins=z(3)),
        DR_static_ground_angle=z(),
        initial_leg_targets=z(4),
        leg_target=z(4),
        wheel_target=z(2),
        executed_leg=z(4),
        executed_wheel=z(2),
        student_previous_physical=z(6),
        student_h0=z(),
        target_xy=torch.tensor([[3.6, 0], [1.6, 0], [-3.6, 0]]),
        _motion_reset_epoch=0,
    )
    poses = [
        [
            dict(
                height_m=0.251,
                quaternion=[0.7, 0, 0, 0.7],
                q=[0.4, 0.5, 0, -0.5, 0.6, 0],
                dq=[0.28, 0.34, 0, -0.28, 0.34, 0],
                angular_w=[0.2, 0.1, 0],
                vertical_mps=-0.05,
                wheel_gain=[-16.0, -16.0],
            )
        ]
    ]
    r = RelayRuntime(e, dict(joint_names=names, levels=poses))
    ids = torch.tensor([0, 1, 2])
    affected = r.reset_pose(ids)
    buffers.adopted[1] = e.student_previous_physical[1]
    buffers.adopted[1, [2, 5]] = 0.0  # V4's default reset path, before receive warm-fill.
    r.after_execution_reset(ids, affected)
    assert all(indices == [1] for indices, _ in written.values())
    assert written["root_velocity"][1][0, 1].item() == pytest.approx(0.72)
    assert written["joint_velocity"][1][0, 0].item() == pytest.approx(0.28)
    torch.testing.assert_close(buffers.adopted[1], e.student_previous_physical[1])
    torch.testing.assert_close(buffers.targets[:, 1], buffers.adopted[1].expand(32, 6))
    assert not buffers.targets[:, [0, 2]].any()
    commands, _ = r.command(z(), e.target_xy, torch.tensor([0.34, 0.4, 0.34]))
    assert commands[1].tolist() == pytest.approx([0.72, 0.0, 0.251])
    assert commands[[0, 2], 2].tolist() == pytest.approx([0.34, 0.34])


def test_sealed_shared_budget_credit_checks_both_ledgers_and_blocks_paired_resume(tmp_path):
    def ref(path, payload):
        write_json(path, payload)
        return dict(path=str(path), sha256=file_sha256(path))

    run = tmp_path / "paired"
    save = run / "checkpoints/full.pt"
    save.parent.mkdir(parents=True)
    save.write_bytes(b"test terminal envelope (real weight loading has separate tests)")
    latest = dict(
        checkpoint=str(save),
        sha256=file_sha256(save),
        update=7,
        bytes=save.stat().st_size,
    )
    history = dict(
        original_grant_per_policy=100,
        charged_before_restart_per_policy=23,
        charged_in_immediate_predecessor_per_policy=3,
        remaining_per_policy=77,
        run=str(run),
        budget_refreshed=False,
        source_run=dict(path="old_run"),
        source_state=dict(path="old_state"),
        source_budget=ref(tmp_path / "previous_budget.json", {"used": {"formal": 3}}),
        previous_settlement=ref(
            tmp_path / "previous.json",
            dict(
                original_grant_per_policy=100,
                charged_before_restart_per_policy=20,
                remaining_per_policy=80,
            ),
        ),
    )
    shared_run = dict(
        run_id="paired",
        config=dict(
            task="stair",
            limits=dict(chain_wall_s=None),
            assets=dict(
                stair_firmware_runtime=dict(paired={"mode": "test"}),
                stair_tread_continuation=dict(
                    target_run=str(run),
                    **{k: v for k, v in history.items() if k.startswith("source_")},
                ),
            ),
        ),
    )
    ledger = dict(
        authorized=True,
        limits=dict(formal=77, smoke=0),
        used=dict(formal=7, smoke=0),
        ppo_learner_updates=dict(motion=7, stair=7),
        attempts=dict(
            a=dict(
                stage="formal",
                updates=7,
                status="STOPPED_BOUNDED",
                ppo_learner_updates=dict(motion=7, stair=7),
            )
        ),
    )
    refs = dict(
        run=ref(run / "run.json", shared_run),
        state=ref(
            run / "state.json",
            dict(
                run_id="paired",
                stage="formal",
                status="STOPPED_BOUNDED",
                failure=None,
                updates_used=7,
                continuation_model=latest,
                latest_model=latest,
            ),
        ),
        budget=ref(run / "budget.json", ledger),
    )
    terminal = dict(
        status="STOPPED_BOUNDED",
        failure=None,
        worker_exited=True,
        latest_checkpoint=latest,
        both_full_learners_loaded_cpu=True,
        budget_refreshed=False,
        original_grant_per_policy=100,
        charged_cumulative_per_policy=30,
        remaining_per_policy=70,
        records={k + ".json": v for k, v in refs.items()},
    )
    refs["settlement"] = ref(tmp_path / "settlement.json", history)
    refs["terminal_receipt"] = ref(tmp_path / "terminal.json", terminal)
    assert settled_motion_credit(RuntimePaths(), refs) == (30, 70, 100)
    check_paired_resume(run, shared_run)
    ref(allocation_path(run), dict(paired_run=str(run)))
    with pytest.raises(ValueError, match="Paired run retired"):
        check_paired_resume(run, shared_run)
    ledger["attempts"]["a"]["ppo_learner_updates"]["stair"] = 6
    refs["budget"] = terminal["records"]["budget.json"] = ref(run / "budget.json", ledger)
    refs["terminal_receipt"] = ref(tmp_path / "terminal.json", terminal)
    with pytest.raises(ValueError, match="final settled paired budget"):
        settled_motion_credit(RuntimePaths(), refs)
