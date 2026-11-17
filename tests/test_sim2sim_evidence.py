"""Public sim2sim protocol consumers with scripted I/O, without physical execution."""

import copy
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_migration_finalization import protocol

from native_stand.artifacts.io import read_json, write_json
from native_stand.simulation import sim2sim

FROZEN_TEST_SCOPE = "PORTABLE"


def install_io(monkeypatch, *, owners=(0, 0, 0), end_at=None, close_hook=None, fault_at=None):
    events = []

    class IO:
        physics_dt = 0.001

        def __init__(self, endpoint, config, directory):
            self.tick = 0
            self.name = endpoint["engine"]
            self.actual = {k: copy.deepcopy(config[k]) for k in sim2sim.REQUIRED[1:-1]}
            self.actual.update(
                {k: endpoint[k] for k in ("engine", "integration", "contact_sampling")}
            )
            events.append("open " + self.name)

        def observations(self):
            return torch.zeros(1, 31)

        def step(self, mean):
            self.tick += 1
            if self.tick == fault_at:
                error = RuntimeError("physical I/O after two substeps")
                error.actual_physics_steps = [2]
                raise error
            return dict(
                terminated=[self.tick == end_at],
                truncated=[False],
                extras=dict(
                    actual_physics_steps=[10],
                    control_owner=[owners[self.tick - 1]],
                    diagnostic={
                        k: torch.ones(1, 13 if k == "state" else 3 if k == "command" else 6)
                        for k in (
                            "q",
                            "dq",
                            "motor",
                            "NET",
                            "state",
                            "adopted",
                            "requested",
                            "command",
                        )
                    },
                ),
            )

        def close(self):
            events.append("close " + self.name)
            if close_hook:
                close_hook()

    monkeypatch.setattr(sim2sim, "make_diagnostic_session", IO)
    return events


def test_live_keeps_loaded_actor_after_source_path_is_replaced(tmp_path, monkeypatch):
    config = protocol(tmp_path)
    from pathlib import Path

    source = Path(config["model"]["path"])
    events = install_io(monkeypatch, close_hook=lambda: source.write_bytes(b"changed after load"))
    result = sim2sim.run_live(config, tmp_path / "result.json")
    assert result["loaded_model"]["sha256"] == config["model"]["sha256"]
    assert result["status"] == "COMPLETE"
    assert result["protocol_sha256"] == result["execution_identity"]["protocol_sha256"]
    assert result["execution_identity"]["source"]["module_count"] > 0
    assert all(
        row["metrics"]["policy_mean_replay_max_abs_error"] < 1e-7 for row in result["engines"]
    )
    assert events == ["open PhysX", "close PhysX", "open MuJoCo", "close MuJoCo"]


def test_only_actual_student_owner_contributes_to_scoring(tmp_path, monkeypatch):
    config = protocol(tmp_path)
    config["scoring_window_s"] = [0, 0.03]
    install_io(monkeypatch, owners=(1, 2, 0))
    result = sim2sim.run_live(config, tmp_path / "result.json")
    assert result["status"] == "UNKNOWN"
    for row in result["engines"]:
        assert row["actual_active_time_s"] == pytest.approx(0.03)
        assert row["student_scoring_time_s"] == pytest.approx(0.01)
        assert row["samples"] == 1
    with np.load(tmp_path / "result_traces/backend_0.npz") as trace:
        assert np.isnan(trace["raw_action"][:2]).all()
        assert np.isfinite(trace["policy_mean"]).all()
        np.testing.assert_array_equal(trace["control_owner"], [1, 2, 0])
        assert "adopted" in trace and "requested" in trace


def test_natural_early_end_is_not_a_full_requested_window(tmp_path, monkeypatch):
    config = protocol(tmp_path)
    config["scoring_window_s"] = [0, 0.03]
    install_io(monkeypatch, end_at=1)
    result = sim2sim.run_live(config, tmp_path / "result.json")
    assert result["status"] == "UNKNOWN"
    assert result["extra_simulation_steps"] == 20
    assert all(r["task_outcome"] == "UNKNOWN" for r in result["engines"])
    assert all(
        r["outcome"] == "TASK_ENDED" and not r["fixed_window_complete"] for r in result["engines"]
    )
    assert all(r["student_scoring_time_s"] == pytest.approx(0.01) for r in result["engines"])


def test_raised_fault_retains_partial_trajectory_and_loaded_identity(tmp_path, monkeypatch):
    config = protocol(tmp_path)
    events = install_io(monkeypatch, fault_at=2)
    with pytest.raises(RuntimeError, match="two substeps"):
        sim2sim.run_live(config, tmp_path / "result.json")
    report = read_json(tmp_path / "result_traces/backend_0_failure.json")
    assert report["actual_physics_steps"] == 12 and report["samples"] == 1
    assert report["identity"]["model"]["sha256"] == config["model"]["sha256"]
    assert report["partial_trace"]["sha256"]
    assert (tmp_path / "result_traces/backend_0_partial.npz").is_file()
    assert events == ["open PhysX", "close PhysX"]


def test_playback_missing_observation_retains_real_substeps():
    data = NS(time=0.0)

    def step(controls):
        data.time += 0.001

    diagnostic = sim2sim.PlaybackDiagnostic.__new__(sim2sim.PlaybackDiagnostic)
    diagnostic.plant = NS(data=data, step=step, records=[], last_record=None)
    diagnostic.physics_dt = 0.001
    diagnostic.policy_substeps = 2
    diagnostic.controls = None
    with pytest.raises(RuntimeError, match="before any diagnostic") as failure:
        diagnostic.step(None)
    assert failure.value.actual_physics_steps == [2]


def test_unsupported_collection_is_rejected_by_formal_cli_dry_run(tmp_path, capsys):
    from native_stand.cli import main

    config = protocol(tmp_path)
    path = config["backends"][0]["config"]
    job = read_json(path)
    job["backend"] = "cpu"
    write_json(path, job)
    write_json(tmp_path / "protocol.json", config)
    assert (
        main(["sim2sim", "--config", str(tmp_path / "protocol.json"), "--dry-run", "--json"]) != 0
    )
    assert "only for production Motion" in capsys.readouterr().err
    assert not (tmp_path / "protocol_traces").exists()


@pytest.mark.parametrize("task", ["recovery", "jump"])
def test_unsupported_playback_task_is_rejected_without_player(tmp_path, monkeypatch, task):
    from native_stand.simulation import playback

    config = protocol(tmp_path)
    config["backends"] = [
        dict(
            adapter="mujoco_playback",
            run="run",
            checkpoint="model",
            engine="MuJoCo",
            integration={},
            contact_sampling={},
        )
    ] * 2
    monkeypatch.setattr(playback, "plan", lambda *a, **kw: NS(job=NS(task=task)))
    monkeypatch.setattr(playback, "create_player", lambda *a, **kw: pytest.fail("engine created"))
    with pytest.raises(ValueError, match="no sim2sim diagnostic"):
        sim2sim.live_plan(config)


def test_playback_plan_forwards_mapping_solver_and_loaded_sha(monkeypatch):
    from native_stand.simulation import playback

    seen = {}

    def plan(*args, **kwargs):
        seen.update(kwargs)
        return "prepared"

    monkeypatch.setattr(playback, "plan", plan)
    endpoint = dict(
        run="run",
        checkpoint="model",
        path_mapping="paths.json",
        solver_profile="closure_contact_tight_v1",
    )
    assert sim2sim._playback_plan(endpoint, {"model": {"sha256": "a" * 64}}) == "prepared"
    assert seen == dict(
        path_mapping="paths.json",
        checkpoint_sha256="a" * 64,
        solver_profile="closure_contact_tight_v1",
        terrain_map=False,
    )


@pytest.mark.parametrize("window", [[1, 0], [0, float("nan")], [-1, 1]])
def test_invalid_scoring_window_rejected_before_execution(tmp_path, window):
    config = protocol(tmp_path)
    config["scoring_window_s"] = window
    with pytest.raises(ValueError, match="scoring_window"):
        sim2sim.live_plan(config)


def test_collection_preflight_reuses_actual_critic_support(tmp_path):
    config = protocol(tmp_path)
    path = config["backends"][0]["config"]
    job = read_json(path)
    job["model"]["critic_input"] = job["observation"]["critic_dim"] = 909
    write_json(path, job)
    with pytest.raises(ValueError, match="Critic877/881"):
        sim2sim.live_plan(config)


@pytest.mark.parametrize("task,backend", [("recovery", "isaac_recovery"), ("jump", "mujoco")])
def test_unsupported_collection_task_rejected_before_factory(tmp_path, monkeypatch, task, backend):
    from dataclasses import replace
    from native_stand.experiments import config as job_config

    config = protocol(tmp_path)
    job = job_config.load_job_config(config["backends"][0]["config"])
    monkeypatch.setattr(
        job_config, "load_job_config", lambda path: replace(job, task=task, backend=backend)
    )
    with pytest.raises(ValueError, match="only for production Motion"):
        sim2sim.live_plan(config)


def test_recorded_unknown_owner_does_not_certify_full_scoring(tmp_path, monkeypatch):
    config = protocol(tmp_path)
    install_io(monkeypatch)
    result = sim2sim.run_live(config, tmp_path / "live.json")
    for trace in result["protocol"]["traces"]:
        with np.load(trace["path"]) as source:
            arrays = {k: source[k].copy() for k in source.files if k != "control_owner"}
        from native_stand.artifacts.io import file_sha256, write_npz

        write_npz(trace["path"], arrays)
        trace["sha256"] = file_sha256(trace["path"])
    replay = sim2sim.diagnose(result["protocol"], tmp_path / "replayed.json")
    assert replay["status"] == "UNKNOWN"
    assert all(r["student_scoring_time_s"] is None for r in replay["engines"])
