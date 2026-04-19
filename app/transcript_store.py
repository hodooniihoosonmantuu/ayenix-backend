from __future__ import annotations

from datetime import datetime, timezone
from threading import Lock
from typing import Any


class TranscriptStore:
    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = Lock()

    def create_session(self, session_id: str) -> dict[str, Any]:
        payload = {
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "entries": [],
        }
        with self._lock:
            self._sessions[session_id] = payload
        return payload

    def add_entry(self, session_id: str, entry: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            session["entries"].append(entry)
            return session

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            return {
                "session_id": session["session_id"],
                "created_at": session["created_at"],
                "entries": list(session["entries"]),
            }

    def as_text(self, session_id: str) -> str | None:
        session = self.get_session(session_id)
        if session is None:
            return None

        lines = [
            f"Session: {session['session_id']}",
            f"Created: {session['created_at']}",
            "",
        ]
        for entry in session["entries"]:
            start_ms = entry.get("start_ms", 0)
            end_ms = entry.get("end_ms", 0)
            lines.append(f"[{start_ms:>6}ms - {end_ms:>6}ms] Japanese: {entry['japanese']}")
            lines.append(f"[{start_ms:>6}ms - {end_ms:>6}ms] English:  {entry['english']}")
            lines.append("")
        return "\n".join(lines).strip() + "\n"

