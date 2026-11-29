"""Explicit operator telemetry in a new output directory, separate from pose capture."""

from .io import append_jsonl, new_dir, write_json_new


class PlaybackJournal:
    def __init__(self, path, metadata):
        self.path = new_dir(path)
        self.rows = []
        self.count = 0
        self.events = 0
        write_json_new(self.path / "session.json", metadata)

    def event(self, row):
        append_jsonl(self.path / "events.jsonl", [row])
        self.events += 1

    def sample(self, row):
        self.rows.append(row)
        self.count += 1
        if len(self.rows) >= 25:
            self.flush()

    def flush(self):
        if self.rows:
            append_jsonl(self.path / "telemetry.jsonl", self.rows)
            self.rows.clear()

    def close(self):
        self.flush()
        write_json_new(self.path / "closed.json", dict(samples=self.count, events=self.events))
