"""SessionStore persistence + Session replay across instances (the 'restart remembers' proof)."""

from types import SimpleNamespace

import pytest
from sciresearch.core.session import Session
from sciresearch.core.store import SessionStore, Turn
from sciresearch.schemas.report import Report


def test_store_roundtrip(tmp_path):
    s = SessionStore(tmp_path / "s.sqlite")
    assert s.get("a") == []
    s.append("a", Turn("q1", "a1", 0.9))
    s.append("a", Turn("q2", "a2", 0.8))
    s.append("b", Turn("qb", "ab", 0.5))
    turns = s.get("a")
    assert [t.question for t in turns] == ["q1", "q2"]  # ordered by insertion
    assert turns[1].confidence == 0.8
    assert set(s.session_ids()) == {"a", "b"}
    s.clear("a")
    assert s.get("a") == [] and s.get("b")[0].question == "qb"


def test_store_summaries(tmp_path):
    s = SessionStore(tmp_path / "s.sqlite")
    s.append("a", Turn("first A", "ans", 0.9))
    s.append("a", Turn("second A", "ans", 0.8))
    s.append("b", Turn("first B", "ans", 0.5))
    sums = s.summaries()
    assert sums[0]["session_id"] == "b"  # most-recently-active first
    by_id = {x["session_id"]: x for x in sums}
    assert by_id["a"]["title"] == "first A" and by_id["a"]["turns"] == 2
    assert by_id["b"]["title"] == "first B" and by_id["b"]["turns"] == 1


def test_store_persists_across_instances(tmp_path):
    db = tmp_path / "s.sqlite"
    SessionStore(db).append("x", Turn("q", "a", 1.0))
    reopened = SessionStore(db)  # simulates a process/server restart
    assert [t.question for t in reopened.get("x")] == ["q"]


class _FakeAgent:
    def __init__(self) -> None:
        self.cfg = SimpleNamespace(agent=SimpleNamespace(repeat_limit=2))
        self.store = SimpleNamespace(doc_ids=lambda: ["d1"])
        self.registry = SimpleNamespace(names=lambda: ["search_literature", "finish"])
        self.embedder = None
        self.llm = None
        self.web = None
        self.vision = None
        self.reranker = None
        self.verify_llm = None
        self.seen: list[list[dict]] = []

    async def run_turn(self, goal, messages, ctx, emit=None):  # type: ignore[no-untyped-def]
        self.seen.append([dict(m) for m in messages])
        return Report(question=goal, summary=f"answer to {goal}", confidence=0.7)


@pytest.mark.asyncio
async def test_session_replays_persisted_memory(tmp_path):
    store = SessionStore(tmp_path / "s.sqlite")

    s1 = Session(_FakeAgent(), store=store, session_id="conv1")  # type: ignore[arg-type]
    await s1.ask("q1")

    # New Session over the same store+id (as if the server restarted): memory is restored.
    a2 = _FakeAgent()
    s2 = Session(a2, store=store, session_id="conv1")  # type: ignore[arg-type]
    assert [t.question for t in s2.history] == ["q1"]

    await s2.ask("q2")
    seen = a2.seen[0]  # what the agent saw on the first call of the "restarted" session
    assert any("answer to q1" in m.get("content", "") for m in seen)  # prior turn replayed
