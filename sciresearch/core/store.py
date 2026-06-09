"""SQLite-backed persistence for session conversations (the hand-written engine's memory).

We persist only the clean Q&A turns (question + final answer + confidence) per ``session_id``.
That is exactly the memory a session replays into its transcript on the next turn, so a server
restart (or reopening the browser with the same session id) restores the conversation. Raw tool
exchanges are NOT persisted — they are re-derived each turn and would only bloat the store.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Turn:
    question: str
    answer: str
    confidence: float = 0.0


class SessionStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT NOT NULL,
                seq        INTEGER NOT NULL,
                question   TEXT NOT NULL,
                answer     TEXT NOT NULL,
                confidence REAL NOT NULL,
                PRIMARY KEY (session_id, seq)
            )"""
        )
        self._conn.commit()

    def get(self, session_id: str) -> list[Turn]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT question, answer, confidence FROM turns WHERE session_id=? ORDER BY seq",
                (session_id,),
            ).fetchall()
        return [Turn(q, a, c) for q, a, c in rows]

    def append(self, session_id: str, turn: Turn) -> None:
        with self._lock:
            (next_seq,) = self._conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM turns WHERE session_id=?", (session_id,)
            ).fetchone()
            self._conn.execute(
                "INSERT INTO turns (session_id, seq, question, answer, confidence) VALUES (?,?,?,?,?)",
                (session_id, next_seq, turn.question, turn.answer, turn.confidence),
            )
            self._conn.commit()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
            self._conn.commit()

    def session_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT DISTINCT session_id FROM turns").fetchall()
        return [r[0] for r in rows]

    def summaries(self) -> list[dict[str, object]]:
        """One row per saved conversation: id, title (its first question), and turn count.
        Ordered most-recently-active first — for a conversation picker."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT t.session_id, t.question, c.n FROM turns t "
                "JOIN (SELECT session_id, COUNT(*) AS n, MIN(seq) AS m, MAX(rowid) AS r "
                "      FROM turns GROUP BY session_id) c "
                "ON t.session_id = c.session_id AND t.seq = c.m "
                "ORDER BY c.r DESC"
            ).fetchall()
        return [{"session_id": sid, "title": title, "turns": n} for sid, title, n in rows]
