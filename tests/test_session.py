"""Session memory: each turn must see prior Q&A; reset must clear it. No LLM needed."""

from types import SimpleNamespace

import pytest
from sciresearch.core.session import Session
from sciresearch.schemas.report import Report


class _FakeAgent:
    def __init__(self) -> None:
        self.cfg = SimpleNamespace(agent=SimpleNamespace(repeat_limit=2))
        self.store = SimpleNamespace(doc_ids=lambda: ["d1", "d2"])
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
        return Report(question=goal, summary=f"answer to {goal}")


@pytest.mark.asyncio
async def test_session_carries_memory_across_turns():
    agent = _FakeAgent()
    s = Session(agent)  # type: ignore[arg-type]
    assert len(s.transcript) == 1 and s.transcript[0]["role"] == "system"

    await s.ask("q1")
    t1 = agent.seen[0]
    assert t1[0]["role"] == "system"
    assert t1[-1] == {"role": "user", "content": "q1"}

    await s.ask("q2")
    t2 = agent.seen[1]
    # turn 2 must include the prior question AND its answer, then the new question last.
    assert [m["role"] for m in t2] == ["system", "user", "assistant", "user"]
    assert any("answer to q1" in m.get("content", "") for m in t2)
    assert t2[-1] == {"role": "user", "content": "q2"}

    assert [t.question for t in s.history] == ["q1", "q2"]


@pytest.mark.asyncio
async def test_session_reset_clears_memory():
    agent = _FakeAgent()
    s = Session(agent)  # type: ignore[arg-type]
    await s.ask("q1")
    assert len(s.transcript) == 3  # system + user + assistant
    s.reset()
    assert len(s.transcript) == 1 and s.history == []


class _FakeMulti:
    def __init__(self) -> None:
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.seen: list[list[dict]] = []

    async def run_turn(self, goal, history, emit=None):  # type: ignore[no-untyped-def]
        self.seen.append([dict(m) for m in history])
        return Report(question=goal, summary=f"multi answer to {goal}")


@pytest.mark.asyncio
async def test_multisession_carries_memory_and_resets():
    from sciresearch.core.session import MultiSession

    m = _FakeMulti()
    s = MultiSession(m)  # type: ignore[arg-type]
    await s.ask("q1")
    assert m.seen[0] == []  # first turn sees no prior history

    await s.ask("q2")
    hist = m.seen[1]  # second turn sees q1 + its answer
    assert [x["role"] for x in hist] == ["user", "assistant"]
    assert "multi answer to q1" in hist[1]["content"]

    assert [t.question for t in s.history] == ["q1", "q2"]
    s.reset()
    assert s.memory == [] and s.history == []
