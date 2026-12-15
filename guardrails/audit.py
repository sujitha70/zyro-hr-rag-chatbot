"""Audit log for blocked attempts.

Every blocked message, rejected tool call and redaction is appended to
``logs/guardrail_audit.jsonl`` as one JSON object per line. The text is
masked with guardrails.pii.mask_for_log() first, so the log itself never
holds personal data.

The last 50 events are also kept in memory, which is what the Streamlit demo
panel reads. That keeps the demo working even on a host with a read-only
filesystem.
"""

from __future__ import annotations

import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .pii import mask_for_log

LOG_DIR = Path(os.getenv("GUARDRAIL_LOG_DIR", Path(__file__).resolve().parent.parent / "logs"))
LOG_PATH = LOG_DIR / "guardrail_audit.jsonl"
_RECENT = deque(maxlen=50)


def log_event(kind: str, reason: str, text: str = "", **extra) -> dict:
    """Append one event to the in-memory list and to the log file."""
    event = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,  # "injection" | "tool_call" | "pii"
        "reason": reason,
        "text": mask_for_log(text),
    }
    event.update(extra)
    _RECENT.append(event)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        # A read-only filesystem must not break the chat: the in-memory copy
        # is enough for the demo.
        pass
    return event


def log_blocked_message(reasons, text) -> dict:
    return log_event("injection", "; ".join(reasons), text)


def log_redaction(findings, text) -> dict:
    summary = ", ".join(f"{f['type']} x{f['count']}" for f in findings)
    return log_event("pii", f"masked {summary}", text)


def log_rejected_tool_call(tool_name, reason, arguments=None) -> dict:
    return log_event(
        "tool_call",
        f"{tool_name}: {reason}",
        json.dumps(arguments or {}, ensure_ascii=False),
        tool=tool_name,
    )


def recent(limit: int = 20) -> list:
    """Newest first, for the demo panel."""
    return list(_RECENT)[::-1][:limit]


def clear() -> None:
    """Empty the in-memory list and the log file (used by the demo button)."""
    _RECENT.clear()
    try:
        LOG_PATH.unlink(missing_ok=True)
    except OSError:
        pass
