"""Real default notify path with subprocess substituted; no hub messages in tests."""

import subprocess
from types import SimpleNamespace

import pytest

from native_stand.artifacts.io import write_json
from native_stand.integrations import hapi

FROZEN_TEST_SCOPE = "PORTABLE"


def test_default_sender_delivers_one_terminal_json_on_stdin(tmp_path, monkeypatch):
    write_json(
        tmp_path / "state.json", dict(status="FAILED", updates_used=7, failure="a; $(x)\n坏")
    )
    monkeypatch.setenv("HAPI_CLI_EXECUTABLE", "/fake path/hapi")
    calls = []
    monkeypatch.setattr(
        hapi.subprocess,
        "run",
        lambda argv, **kw: calls.append((argv, kw)) or SimpleNamespace(returncode=0),
    )
    result = hapi.notify(tmp_path, enabled=True, target="bound-session")
    assert result == dict(status="sent", sent=True, target="bound-session")
    argv, kw = calls[0]
    assert argv == ["/fake path/hapi", "ping-peer", "bound-session", "--message-file", "-"]
    assert len(calls) == 1 and "shell" not in kw and kw["timeout"] == 90
    assert '"updates_used": 7' in kw["input"] and '"status": "FAILED"' in kw["input"]


@pytest.mark.parametrize("enabled,target", [(False, "session"), (True, None)])
def test_disabled_or_missing_target_never_invokes_cli(tmp_path, monkeypatch, enabled, target):
    monkeypatch.setattr(hapi.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected send"))
    assert not hapi.notify(tmp_path, enabled=enabled, target=target)["sent"]


@pytest.mark.parametrize("failure", ["exit", "timeout", "missing"])
def test_transport_failure_preserves_training_terminal(tmp_path, monkeypatch, failure):
    p = write_json(tmp_path / "state.json", dict(status="COMPLETED", updates_used=10000))
    original = p.read_bytes()
    monkeypatch.setenv("HAPI_CLI_EXECUTABLE", "/fake/hapi")
    if failure == "timeout":

        def run(*a, **kw):
            raise subprocess.TimeoutExpired(a[0], 90)

        monkeypatch.setattr(hapi.subprocess, "run", run)
    elif failure == "missing":
        monkeypatch.delenv("HAPI_CLI_EXECUTABLE")
        monkeypatch.setattr(hapi.shutil, "which", lambda value: None)
    else:
        monkeypatch.setattr(hapi.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    result = hapi.notify(tmp_path, enabled=True, target="session")
    assert result["status"] == "failed" and not result["sent"]
    assert p.read_bytes() == original


@pytest.mark.parametrize("status", ["STOPPED_BOUNDED", "COMPLETED", "RUNNING", "FAILED"])
def test_failure_subscription_wakes_only_for_settled_failure(tmp_path, status):
    write_json(tmp_path / "state.json", dict(status=status, attempt_id="known"))
    received = []
    result = hapi.notify(
        tmp_path,
        enabled=True,
        target="bound",
        when="failed",
        sender=lambda payload, target: received.append((payload, target)),
    )
    if status == "FAILED":
        assert result["sent"] and received[0][0]["attempt_id"] == "known"
    else:
        assert result == {"status": "filtered", "sent": False} and not received


def test_checkpoint_notice_reports_the_completed_boundary_once(tmp_path, monkeypatch):
    from native_stand.experiments.worker import RunContext

    state = write_json(tmp_path / "state.json", dict(updates_used=201, status="RUNNING"))
    original = state.read_bytes()
    context = RunContext.__new__(RunContext)
    context.job = SimpleNamespace(
        notifications=SimpleNamespace(enabled=True, target="bound", checkpoint_updates=(200,))
    )
    context.run_dir = tmp_path
    context._checkpoint_progress = {}
    context.metrics = SimpleNamespace(write=lambda row: True)
    context.record(dict(update=200, seconds_per_update=117.0))
    checkpoint = dict(update=200, checkpoint="/verified/model_update_200.pt", sha256="c" * 64)
    monkeypatch.setenv("HAPI_CLI_EXECUTABLE", "/fake/hapi")
    sent = []
    monkeypatch.setattr(
        hapi.subprocess,
        "run",
        lambda argv, **kw: sent.append((argv, kw)) or SimpleNamespace(returncode=0),
    )
    assert context.checkpoint_progress_delivery({**checkpoint, "update": 199}) is None
    context.checkpoint_progress_delivery(checkpoint)()
    context.checkpoint_progress_delivery(checkpoint)()
    assert state.read_bytes() == original and len(sent) == 1
    argv, kwargs = sent[0]
    assert "bound" in argv and kwargs["timeout"] == 20
    assert '"checkpoint_update": 200' in kwargs["input"]
    assert '"seconds_per_update": 117.0' in kwargs["input"]
