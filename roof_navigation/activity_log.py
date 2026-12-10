"""Append-only, human-readable activity log for the Gradio application."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent
ACTIVITY_LOG = Path(os.environ.get("SONEXA_ACTIVITY_LOG", ROOT / "experiment_history" / "user_activity.log"))
_LOCK = Lock()


def append_activity(action: str, **details) -> None:
    """Append one timestamped action. Values are JSON encoded to keep each action on one line."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    fields = " ".join(f"{key}={json.dumps(value, ensure_ascii=False, sort_keys=True)}"
                      for key, value in details.items() if value is not None)
    line = f"[{timestamp}] {action}" + (f" {fields}" if fields else "") + "\n"
    with _LOCK:
        ACTIVITY_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ACTIVITY_LOG.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()


def read_activity(limit: int = 1000) -> str:
    """Return the newest activity rows for the in-app view."""
    with _LOCK:
        if not ACTIVITY_LOG.exists():
            return "עדיין אין פעולות ביומן."
        lines = ACTIVITY_LOG.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[-limit:]) or "יומן הפעילות ריק."


def clear_activity() -> str:
    """Clear the file, then record the clear action as the first row of the new log."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with _LOCK:
        ACTIVITY_LOG.parent.mkdir(parents=True, exist_ok=True)
        ACTIVITY_LOG.write_text(f"[{timestamp}] ACTIVITY_LOG_CLEARED\n", encoding="utf-8")
    return read_activity()
