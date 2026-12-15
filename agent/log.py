"""One JSON line per event, written as it happens, so a crash still leaves a record."""

import json
from datetime import datetime, timezone
from pathlib import Path


class Log:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.events: list[dict] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: str, **details) -> None:
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "event": event, **details}
        self.events.append(entry)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as out:
                out.write(json.dumps(entry, default=str) + "\n")

    def named(self, event: str) -> list[dict]:
        return [entry for entry in self.events if entry["event"] == event]
