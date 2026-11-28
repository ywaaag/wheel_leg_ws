"""Durable bounded diagnostic IO inside one existing owner-managed run."""

from pathlib import Path

from native_stand.artifacts.io import file_sha256, json_digest, read_json, write_json


def reference(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=file_sha256(path))


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if json_digest(read_json(path)) != json_digest(value):
            raise ValueError("Existing workflow artifact differs: " + str(path))
    else:
        write_json(path, value)
    return reference(path)


def unfinished_process(config):
    from .owner import process_identity

    record = read_json(Path(config).with_suffix(".process.json"), {})
    return (
        record.get("pid")
        and not record.get("finished")
        and process_identity(
            record["pid"],
            record.get("command_token", "spawn_main"),
            start_ticks=record["start_ticks"],
        )["status"]
        == "OK"
    )


def plan_attempt(root, key, protocol, *, account):
    """Reuse committed complete work; keep partial attempts and charge their evidence."""
    folder = Path(root) / key
    folder.mkdir(parents=True, exist_ok=True)
    number = 0
    while True:
        path = folder / f"attempt_{number:03d}.json"
        output = path.with_suffix("")
        cfg = {**protocol, "output": str(output.resolve())}
        if path.exists():
            if json_digest(read_json(path)) != json_digest(cfg):
                raise ValueError("Diagnostic identity changed on resume")
            if unfinished_process(path):
                raise ValueError("Diagnostic child still owns this episode: " + str(path))
        else:
            immutable_json(path, cfg)
        result = read_json(output / "result.json")
        progress = read_json(output / "progress.json", {})
        if result is not None or progress:
            steps = max(
                int((result or {}).get("physics_steps", 0)), int(progress.get("physics_steps", 0))
            )
            account(str(path.resolve()), steps)
        if result is not None:
            if result["protocol_sha256"] != file_sha256(path):
                raise ValueError("Diagnostic receipt SHA differs")
            if result["all_cases_executed"] and all(
                r.get("termination") not in ("stop_requested", "wall_limit")
                for r in result["results"]
            ):
                return path, result
        if not output.exists():
            return path, None
        process = read_json(path.with_suffix(".process.json"), {})
        if process and not process.get("finished"):
            raise ValueError(
                "Abrupt diagnostic exit lacks an exact final physical counter; audit before replay"
            )
        # No state is reconstructed from an interrupted physics episode.
        if not progress and result is None:
            raise ValueError("Interrupted diagnostic has no physical counter evidence")
        number += 1
