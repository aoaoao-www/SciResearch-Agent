"""LangGraph variant — skipped unless the optional ``langgraph`` extra is installed.

The full behavior is covered by a live smoke; here we only assert that LangGraphAgent presents
the same surface (``run`` / ``llm`` / token props) the CLI and eval rely on, so it is a drop-in
for the hand-written Agent."""

from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from sciresearch.graph.agent import LangGraphAgent


def test_langgraph_agent_exposes_agent_surface():
    llm = SimpleNamespace(total_usage=SimpleNamespace(total_tokens=42), total_cost_usd=0.5)
    agent = SimpleNamespace(llm=llm)
    lg = LangGraphAgent(agent)  # type: ignore[arg-type]
    assert lg.llm is llm
    assert lg.total_tokens == 42
    assert lg.total_cost_usd == 0.5
    assert hasattr(lg, "run")
