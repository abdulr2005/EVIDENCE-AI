"""Secret-free, structured request tracing for the Research Assistant workflow.

Every trace record carries a build marker plus an optional question-scoped
``request_id`` so one request can be followed end to end across Streamlit
reruns, external provider searches, and LLM synthesis. Records are appended as
JSON Lines to ``artifacts/research_trace.jsonl`` by default (ignored by git) or
to ``RESEARCH_TRACE_PATH`` when set. Tracing must never break a request.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BUILD_MARKER = "evidence-ai-2.0-2026-12-20-two-phase-external-trace"

_ROOT = Path(__file__).resolve().parents[2]
_LOCK = threading.Lock()
_SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]{4,}")


def trace_path() -> Path:
    """Return the active trace file path (environment override supported)."""
    override = (os.getenv("RESEARCH_TRACE_PATH") or "").strip()
    if override:
        path = Path(override)
        return path if path.is_absolute() else _ROOT / path
    return _ROOT / "artifacts" / "research_trace.jsonl"


def _scrub(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        cleaned = _SECRET_RE.sub("sk-***REDACTED***", value)
        return cleaned[:600]
    if isinstance(value, dict):
        return {
            str(key)[:60]: _scrub(item)
            for key, item in list(value.items())[:30]
        }
    if isinstance(value, (list, tuple, set)):
        return [_scrub(item) for item in list(value)[:40]]
    cleaned = _SECRET_RE.sub("sk-***REDACTED***", str(value))
    return cleaned[:600]


def trace_event(event: str, *, request_id: str | None = None, **fields: Any) -> dict:
    """Append one structured trace record and return it.

    Never raises: tracing failures are swallowed so the research workflow is
    unaffected. Secret-looking values are redacted and strings are clipped.
    """
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "build": BUILD_MARKER,
        "event": str(event),
        "request_id": str(request_id) if request_id else None,
    }
    for key, value in fields.items():
        if key in {"ts", "build", "event", "request_id"}:
            continue
        if value is not None:
            record[str(key)] = _scrub(value)
    try:
        path = trace_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except Exception:
        pass
    return record


def read_trace_events(
    path: str | Path | None = None,
    *,
    request_id: str | None = None,
) -> list[dict]:
    """Read trace records, optionally filtered to one request ID."""
    target = Path(path) if path is not None else trace_path()
    events: list[dict] = []
    try:
        with target.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(item, dict):
                    continue
                if request_id and item.get("request_id") != request_id:
                    continue
                events.append(item)
    except OSError:
        return []
    return events


__all__ = ["BUILD_MARKER", "read_trace_events", "trace_event", "trace_path"]
