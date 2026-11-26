"""Committed source publication through the real owner; scripted CPU training only."""

import dataclasses
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from native_stand.artifacts import source_identity, source_release
from native_stand.artifacts.io import file_sha256, read_json, write_json
from native_stand.artifacts.model_refs import ModelIndex
from native_stand.artifacts.runtime_paths import RuntimePaths, execution_job
from native_stand.experiments.config import load_job_config
from native_stand.experiments.owner import resume_run, submit

FROZEN_TEST_SCOPE = "PORTABLE"
PROJECT = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def committed(root, files):
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    git(root, "add", "--", *files)
    git(
        root,
        "-c",
        "user.name=CPU Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "fixture runtime",
    )
    return root


@pytest.fixture
def repo(tmp_path):
    return committed(
        tmp_path / "repo",
        {
            "src/native_stand/experiments/worker.py": "ANSWER = 42\n",
            "src/native_stand/core.c": "int answer(void) { return 42; }\n",
            "src/native_stand/core.h": "int answer(void);\n",
            "src/native_stand/data.json": '{"contract": 1}\n',
            "configs/local.json": '{"contract": 1}\n',
            "AGENTS.md": "fixture notes\n",
        },
    )


def options(root, mount="/"):
    return SimpleNamespace(
        runtime=SimpleNamespace(
            source_release_root=str(root),
            source_release_mount=mount,
            source_release_mount_uuid=None,
        )
    )


def test_publication_reuse_identity_and_developer_independence(repo, tmp_path):
    info = source_release.inventory(repo / "src")
    root = tmp_path / "releases"
    target = source_release.publish(info, root)
    manifest = source_release.verify(target)
    assert {".py", ".c", ".h", ".json"} <= {Path(p).suffix for p in manifest["files"]}
    assert source_release.publish(info, root) == target
    (repo / "src/native_stand/data.json").write_text('{"contract": 2}')
    assert read_json(target / "src/native_stand/data.json") == {"contract": 1}
    assert source_release.verify(target) == manifest
    assert (
        source_identity.record(repo / "src")["modules_sha256"]
        == source_identity.record(target / "src")["modules_sha256"]
    )
    assert "release" in source_identity.record(target / "src")
    assert not list(target.rglob("__pycache__"))


@pytest.mark.parametrize(
    "name", ["src/native_stand/core.c", "configs/local.json", "src/native_stand/new.py"]
)
def test_dirty_runtime_rejected_but_unrelated_notes_allowed(repo, name):
    (repo / "AGENTS.md").write_text("unrelated documentation")
    (repo / "notes.md").write_text("untracked research")
    assert source_release.inventory(repo / "src")
    (repo / name).write_text("not committed")
    with pytest.raises(ValueError, match="尚未提交"):
        source_release.inventory(repo / "src")


def test_source_links_and_submodule_not_frozen_as_content(repo):
    file = repo / "src/native_stand/core.c"
    file.unlink()
    file.symlink_to("core.h")
    git(repo, "add", "--", str(file))
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=f@example.invalid",
        "commit",
        "-qm",
        "unsafe link",
    )
    with pytest.raises(ValueError, match="软链接"):
        source_release.inventory(repo / "src")


def test_interruption_and_corruption_never_reused(repo, tmp_path, monkeypatch):
    info = source_release.inventory(repo / "src")
    root = tmp_path / "releases"
    original = source_release.shutil.copyfileobj

    def interrupted(*args, **kwargs):
        raise OSError("fixture copy interruption")

    monkeypatch.setattr(source_release.shutil, "copyfileobj", interrupted)
    with pytest.raises(OSError, match="interruption"):
        source_release.publish(info, root)
    assert not (root / info["content_sha256"]).exists()
    monkeypatch.setattr(source_release.shutil, "copyfileobj", original)
    target = source_release.publish(info, root)
    file = target / "src/native_stand/core.h"
    file.chmod(0o644)
    file.write_text("corrupt")
    with pytest.raises(ValueError, match="身份不符"):
        source_release.publish(info, root)


def test_mount_validation_missing_wrong_target_and_uuid(tmp_path, monkeypatch):
    monkeypatch.delenv("WHEEL_LEG_SOURCE_RELEASE_UUID", raising=False)
    with pytest.raises(ValueError, match="挂载不可用"):
        source_release.storage(options(tmp_path / "releases", str(tmp_path)))
    with pytest.raises(ValueError, match="目标越界"):
        source_release.storage(options(Path("/tmp/outside"), "/proc"))
    job = options(tmp_path / "new")
    job.runtime.source_release_mount_uuid = "missing-fixture-uuid"
    with pytest.raises(ValueError, match="UUID"):
        source_release.storage(job)
    assert not (tmp_path / "new").exists()


def test_runtime_mapping_is_exact_and_manifest_identity_required(repo, tmp_path):
    info = source_release.inventory(repo / "src")
    target = source_release.publish(info, tmp_path / "releases")
    ref = dict(
        path=str(target / source_release.MANIFEST),
        sha256=file_sha256(target / source_release.MANIFEST),
        content_sha256=info["content_sha256"],
        project_root=str(repo),
    )
    paths = RuntimePaths.from_assets({"source_release": ref})
    assert paths.resolve(repo / "configs/local.json") == str(target / "configs/local.json")
    assert paths.resolve(repo / "src") == str(target / "src")
    assert paths.resolve(repo / "artifacts/large.pt") == str(repo / "artifacts/large.pt")
    assert paths.resolve("/World/ground") == "/World/ground"
    ref["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA"):
        RuntimePaths.from_assets({"source_release": ref})


def wait_worker(run):
    """Wait only for disposable CPU fixtures, including actual child exit."""
    for _ in range(600):
        state = read_json(run / "state.json", {})
        pid = state.get("worker_pid")
        if state.get("status") in ("COMPLETED", "STOPPED_BOUNDED", "FAILED"):
            if pid:
                try:
                    found, _ = os.waitpid(pid, os.WNOHANG)
                    if not found:
                        time.sleep(0.05)
                        continue
                except ChildProcessError:
                    pass
            return state
        time.sleep(0.05)
    raise AssertionError(read_json(run / "state.json"))


@pytest.fixture
def real_repo(tmp_path):
    # Committed actual package, not a fake worker. No models/assets or whole-tree copy.
    root = tmp_path / "runtime-source"
    root.mkdir()
    archive = subprocess.check_output(
        ["git", "-C", str(PROJECT), "archive", "HEAD", *source_release.RUNTIME_PATHS]
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        stream.extractall(root, filter="data")
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    git(root, "add", "--", *source_release.RUNTIME_PATHS)
    git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=f@example.invalid",
        "commit",
        "-qm",
        "actual runtime",
    )
    return root


def fixture_job(root, tmp_path):
    payload = json.loads((PROJECT / "tests/fixtures/cpu_motion_job.json").read_text())
    payload["source_root"] = str(root / "src")
    payload["limits"].update(smoke_updates=0, formal_updates=3)
    payload["storage"].update(checkpoint_every_updates=1)
    payload["runtime"].update(
        envs=2,
        steps_per_env=2,
        source_release_root=str(tmp_path / "releases"),
        source_release_mount="/",
    )
    config = tmp_path / "job.json"
    write_json(config, payload)
    return load_job_config(config)


def test_owner_ppo_release_bounded_save_resume_without_developer_source(
    real_repo, tmp_path, monkeypatch
):
    from native_stand.artifacts.checkpoint import load_full

    job = fixture_job(real_repo, tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(real_repo / "dangerous-relative-src"))
    receipt = submit(job, runs_root=tmp_path / "runs", run_id="ppo", max_updates=1, wait_s=30)
    run = Path(receipt["run"])
    first = wait_worker(run)
    assert first["status"] == "STOPPED_BOUNDED", first
    record = read_json(run / "run.json")
    released = Path(record["config"]["source_root"])
    assert released != real_repo / "src"
    expected = released.parent
    assert record["source"]["release"]["content_sha256"] == expected.name
    checkpoint = load_full(first["latest_model"]["checkpoint"])
    assert checkpoint["source_identity"]["release"]["content_sha256"] == expected.name
    index = ModelIndex(tmp_path / "runs/models.json")
    source = next(row for row in index.rows() if row["kind"] == "source_release")
    outputs = [row for row in index.rows() if row.get("kind") == "checkpoint"]
    assert any(source["key"] in row.get("dependencies", []) for row in outputs)
    from native_stand.simulation.control_core import build

    built = build(
        tmp_path / "core.so", source=released / "native_stand/simulation/control_core_source"
    )
    assert built["path"] == str(tmp_path / "core.so")
    assert source_release.verify(expected)
    # Break the original checkout completely before the same-run full resume.
    (real_repo / "src/native_stand/experiments/worker.py").write_text(
        "raise RuntimeError('developer source must not run')"
    )
    moved = tmp_path / "unavailable-checkout"
    real_repo.rename(moved)
    resumed = resume_run(run, max_updates=1, wait_s=30, wait_first_update=True)
    assert resumed["resumed"]
    assert resumed["first_update_verified"]
    first_update = next(m for m in resumed["worker_messages"] if m["first_update_verified"])
    assert first_update["actual_updates"] == 2
    second = wait_worker(run)
    assert second["status"] == "STOPPED_BOUNDED", second
    assert read_json(run / "budget.json")["used"]["formal"] == 2
    assert not list(expected.rglob("__pycache__"))
    assert source_release.verify(expected)
    assert execution_job(job).source_root == job.source_root


def test_owner_bc_uses_same_publication_and_preserves_resume(real_repo, tmp_path):
    from test_public_migration import supervision_job

    job = fixture_job(real_repo, tmp_path)
    source = supervision_job(tmp_path)
    job = dataclasses.replace(job, algorithm="distillation", supervision=source.supervision)
    receipt = submit(
        job,
        runs_root=tmp_path / "runs",
        run_id="bc",
        distill_rounds=3,
        stop_request={"after_round": 1},
        wait_s=30,
    )
    run = Path(receipt["run"])
    first = wait_worker(run)
    assert first["status"] == "STOPPED_BOUNDED", first
    record = read_json(run / "run.json")
    assert (
        Path(record["config"]["source_root"]).parent.name
        == record["source"]["release"]["content_sha256"]
    )
    real_repo.rename(tmp_path / "source-not-available")
    assert resume_run(run, wait_s=30)["resumed"]
    final = wait_worker(run)
    assert final["status"] == "COMPLETED", read_json(run / "worker_failure.json")
    assert read_json(run / "budget.json")["used"]["distill"] == 3
    assert read_json(run / "budget.json")["used"]["formal"] == 0


def test_dry_plan_no_writes_and_no_configuration_fallback(repo, tmp_path, monkeypatch):
    from native_stand.experiments.plan import build_plan

    job = fixture_job(repo, tmp_path)
    before = set(tmp_path.iterdir())
    plan = build_plan(job)
    assert plan["source_release"]["status"] == "READY"
    assert not plan["writes"] and not plan["starts_engine"]
    assert set(tmp_path.iterdir()) == before
    monkeypatch.delenv("WHEEL_LEG_SOURCE_RELEASE_ROOT", raising=False)
    monkeypatch.delenv("WHEEL_LEG_SOURCE_RELEASE_MOUNT", raising=False)
    job = dataclasses.replace(
        job,
        runtime=dataclasses.replace(
            job.runtime, source_release_root=None, source_release_mount=None
        ),
    )
    assert build_plan(job)["source_release"]["status"] == "UNAVAILABLE"
    with pytest.raises(ValueError, match="未配置"):
        submit(job, runs_root=tmp_path / "runs", wait_s=0)
    assert not (tmp_path / "runs").exists()


def test_worker_environment_removes_inherited_checkout_paths(repo, tmp_path):
    info = source_release.inventory(repo / "src")
    target = source_release.publish(info, tmp_path / "releases")
    ref = dict(
        path=str(target / source_release.MANIFEST),
        sha256=file_sha256(target / source_release.MANIFEST),
        content_sha256=info["content_sha256"],
        project_root=str(repo),
    )
    job = SimpleNamespace(source_root=target / "src", assets={"source_release": ref})
    env, cwd = source_release.worker_environment(
        job,
        run_dir=tmp_path / "run",
        environment={"PYTHONPATH": "src:/mutable/dev", "PYTHONHOME": "/mutable/python"},
    )
    assert env["PYTHONPATH"] == str(target / "src")
    assert cwd == str(target)
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "PYTHONHOME" not in env
    assert env["TORCH_EXTENSIONS_DIR"].startswith(str(tmp_path / "run"))
    assert not (tmp_path / "run").exists()
    job.source_root = repo / "src"
    with pytest.raises(ValueError, match="源码根"):
        source_release.worker_environment(job, run_dir=tmp_path / "run", environment={})


def test_changed_config_rejected_before_publication_or_run(repo, tmp_path):
    job = fixture_job(repo, tmp_path)
    job.config_path.write_text("{}")
    with pytest.raises(ValueError, match="配置在解析后变化"):
        submit(job, runs_root=tmp_path / "runs", wait_s=0)
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "releases").exists()


def test_formal_cli_dry_run_does_not_publish_or_create_run(repo, tmp_path, capsys):
    from native_stand.cli import main

    job = fixture_job(repo, tmp_path)
    assert (
        main(
            [
                "train",
                "--config",
                str(job.config_path),
                "--runs-root",
                str(tmp_path / "runs"),
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["source_release"]["status"] == "READY"
    assert result["writes"] is False and result["starts_engine"] is False
    assert not (tmp_path / "releases").exists()
    assert not (tmp_path / "runs").exists()
