"""Content-addressed, committed runtime source. No models, Git tree or training service."""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from .io import file_sha256, json_digest, read_json, write_json

VERSION = "source_release_v1"
# Only tracked runtime material. Historical runs, ignored assets and documents stay outside.
RUNTIME_PATHS = ("src", "configs", "deployment_protocol", "pyproject.toml")
MANIFEST = "source_release.json"


def _git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if result.returncode:
        raise ValueError("源码发布需要有效的已提交Git工作区: " + str(root))
    return result.stdout


def storage(job):
    """Explicit execution settings; no mkdir and no machine path defaults."""
    root = job.runtime.source_release_root or os.environ.get("WHEEL_LEG_SOURCE_RELEASE_ROOT")
    mount = job.runtime.source_release_mount or os.environ.get("WHEEL_LEG_SOURCE_RELEASE_MOUNT")
    uuid = job.runtime.source_release_mount_uuid or os.environ.get("WHEEL_LEG_SOURCE_RELEASE_UUID")
    if not root or not mount:
        raise ValueError(
            "源码发布未配置：设置runtime.source_release_root/source_release_mount或"
            "WHEEL_LEG_SOURCE_RELEASE_ROOT/WHEEL_LEG_SOURCE_RELEASE_MOUNT"
        )
    root, mount = Path(root).expanduser(), Path(mount).expanduser()
    if not root.is_absolute() or not mount.is_absolute():
        raise ValueError("源码发布根和挂载点必须为绝对路径")
    if not mount.is_mount() or not root.resolve().is_relative_to(mount.resolve()):
        raise ValueError("源码发布挂载不可用或目标越界；拒绝回落系统盘")
    existing = root
    while not existing.exists():
        existing = existing.parent
    if existing.stat().st_dev != mount.stat().st_dev:
        raise ValueError("源码发布目标与声明挂载不是同一文件系统")
    if uuid:
        device = Path("/dev/disk/by-uuid") / uuid
        if not device.exists() or device.stat().st_rdev != mount.stat().st_dev:
            raise ValueError("源码发布挂载UUID不符")
    return root.resolve()


def inventory(source_root):
    """Read committed bytes and reject required dirty/untracked runtime inputs."""
    source_root = Path(source_root).resolve()
    project = Path(_git(source_root, "rev-parse", "--show-toplevel").decode().strip())
    source_relative = source_root.relative_to(project).as_posix()
    if source_relative != "src":
        raise ValueError("源码发布需要项目src根；外部冻结依赖通过RuntimePaths显式绑定")
    changed = _git(
        project, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", *RUNTIME_PATHS
    )
    if changed:
        paths = [value.decode(errors="replace") for value in changed.split(b"\0") if value]
        raise ValueError("运行源码或配置尚未提交，请先处理本任务提交: " + "; ".join(paths))
    object_format = _git(project, "rev-parse", "--show-object-format").decode().strip()
    rows = _git(project, "ls-tree", "-rz", "HEAD", "--", *RUNTIME_PATHS)
    files = {}
    for row in rows.split(b"\0"):
        if not row:
            continue
        metadata, encoded_name = row.split(b"\t", 1)
        mode, kind, object_id = metadata.decode().split()
        name = encoded_name.decode()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError("源码发布拒绝软链接或嵌套Git依赖: " + name)
        path = project / name
        if path.is_symlink() or any(
            parent.is_symlink() for parent in path.parents if parent != project.parent
        ):
            raise ValueError("源码发布拒绝指向可变目录的软链接: " + name)
        data = path.read_bytes()
        blob = b"blob " + str(len(data)).encode() + b"\0" + data
        if hashlib.new(object_format, blob).hexdigest() != object_id:
            raise ValueError("源码在发布检查期间变化: " + name)
        if len(data) > 8 * 1024 * 1024 or path.suffix in (".pt", ".onnx", ".npz", ".usd", ".so"):
            raise ValueError("大型资产或二进制不能进入源码发布: " + name)
        files[name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "executable": mode == "100755",
        }
    if "src/native_stand/experiments/worker.py" not in files:
        raise ValueError("源码发布缺少正式worker")
    manifest = {"version": VERSION, "files": files}
    return {
        "project": str(project),
        "commit": _git(project, "rev-parse", "HEAD").decode().strip(),
        "manifest": manifest,
        "content_sha256": json_digest(manifest),
    }


def plan(job):
    """Dry-run: report missing/dirty material without creating partial publications."""
    try:
        if job.assets.get("source_release"):
            ref = job.assets["source_release"]
            runtime_paths(ref)
            return {"status": "PUBLISHED", **ref, "writes": False}
        root = storage(job)
        info = inventory(job.source_root)
        return {
            "status": "READY",
            "path": str(root / info["content_sha256"]),
            "content_sha256": info["content_sha256"],
            "git_commit": info["commit"],
            "files": len(info["manifest"]["files"]),
            "writes": False,
        }
    except (ValueError, OSError) as exc:
        return {"status": "UNAVAILABLE", "reason": str(exc), "writes": False}


def verify(root, *, expected=None):
    root = Path(root)
    if root.is_symlink():
        raise ValueError("源码发布目录不能是软链接")
    manifest = read_json(root / MANIFEST)
    if not manifest or manifest.get("version") != VERSION:
        raise ValueError("源码发布缺少完整manifest")
    content = json_digest(manifest)
    if root.name != content or expected is not None and content != expected:
        raise ValueError("源码发布清单SHA不符")
    files = manifest["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(files) | {MANIFEST}:
        raise ValueError("源码发布文件集合不同（禁止缓存、编译输出或漏件）")
    for name, identity in files.items():
        path = root / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("源码发布文件路径越界")
        if (
            path.is_symlink()
            or bool(path.stat().st_mode & stat.S_IXUSR) != identity["executable"]
            or path.stat().st_size != identity["size"]
            or file_sha256(path) != identity["sha256"]
        ):
            raise ValueError("源码发布文件身份不符: " + name)
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("源码发布不能包含软链接")
    return manifest


def publish(info, root):
    """Build privately, verify, atomically publish; crash debris is never runnable."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / info["content_sha256"]
    with (root / ".source_releases.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            verify(target, expected=info["content_sha256"])
            return target
        temporary = Path(tempfile.mkdtemp(prefix=".building-", dir=root))
        try:
            for name, identity in info["manifest"]["files"].items():
                source, dest = Path(info["project"]) / name, temporary / name
                if source.is_symlink() or file_sha256(source) != identity["sha256"]:
                    raise ValueError("发布期间源码变化: " + name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Never hardlink mutable checkout files into an immutable release.
                with source.open("rb") as reader, dest.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                    writer.flush()
                    os.fsync(writer.fileno())
                dest.chmod(0o555 if identity["executable"] else 0o444)
            write_json(temporary / MANIFEST, info["manifest"])
            # Verify bytes before publication; target basename participates in validation.
            for name, identity in info["manifest"]["files"].items():
                if file_sha256(temporary / name) != identity["sha256"]:
                    raise ValueError("源码发布复制后SHA不符: " + name)
            (temporary / MANIFEST).chmod(0o444)
            for directory in sorted(temporary.rglob("*"), reverse=True):
                if directory.is_dir():
                    directory.chmod(0o555)
            temporary.chmod(0o555)
            temporary.rename(target)
            descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            if temporary.exists():
                temporary.chmod(0o755)
                for path in temporary.rglob("*"):
                    if path.is_dir():
                        path.chmod(0o755)
                shutil.rmtree(temporary)
    verify(target, expected=info["content_sha256"])
    return target


def prepare(job):
    """Common new-run boundary for both PPO and BC; old runs never enter here."""
    root = storage(job)
    if not job.config_path.is_file() or file_sha256(job.config_path) != job.config_sha256:
        raise ValueError("运行配置在解析后变化或缺失；请重新解析并提交")
    info = inventory(job.source_root)
    target = publish(info, root)
    ref = {
        "path": str(target / MANIFEST),
        "sha256": file_sha256(target / MANIFEST),
        "content_sha256": info["content_sha256"],
        "project_root": info["project"],
        "git_commit": info["commit"],
    }
    return replace(job, source_root=target / "src", assets={**job.assets, "source_release": ref})


def runtime_paths(ref):
    """Map only published files, never all of /home or untracked large assets."""
    path = Path(ref["path"])
    if file_sha256(path) != ref["sha256"]:
        raise ValueError("源码发布manifest SHA不同")
    manifest = read_json(path)
    if (
        manifest.get("version") != VERSION
        or json_digest(manifest) != ref["content_sha256"]
        or path.parent.name != ref["content_sha256"]
    ):
        raise ValueError("源码发布内容身份不同")
    project = Path(ref["project_root"])
    if not project.is_absolute():
        raise ValueError("源码发布来源项目根必须为绝对路径")
    return tuple((str(project / name), str(path.parent / name)) for name in manifest["files"])


def runtime_prefixes(ref):
    """Only confirmed published source roots; no blanket home/project prefix."""
    root, project = Path(ref["path"]).parent, Path(ref["project_root"])
    return tuple(
        (str(project / name), str(root / name))
        for name in ("src", "deployment_protocol")
        if (root / name).is_dir()
    )


def worker_environment(job, *, run_dir, environment):
    """Release workers have no inherited developer cwd/PYTHONPATH or bytecode writes."""
    env = dict(environment)
    ref = job.assets.get("source_release")
    if not ref:
        # Legacy runs preserve their original import protocol.
        env["PYTHONPATH"] = str(job.source_root) + os.pathsep + env.get("PYTHONPATH", "")
        return env, None
    verify(Path(ref["path"]).parent, expected=ref["content_sha256"])
    if Path(job.source_root) != Path(ref["path"]).parent / "src":
        raise ValueError("worker源码根与发布身份不同")
    env["PYTHONPATH"] = str(job.source_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONSTARTUP", None)
    # Torch/extension/JIT outputs belong to the run, not the release tree.
    env["TORCH_EXTENSIONS_DIR"] = str(Path(run_dir) / "cache" / "torch_extensions")
    env["NUMBA_CACHE_DIR"] = str(Path(run_dir) / "cache" / "numba")
    return env, str(Path(ref["path"]).parent)
