from sciresearch.core.state import AgentState, Budget
from sciresearch.infra.llm import ToolCall


def _call(name="search_literature", args=None):
    args = args or {"query": "x"}
    return ToolCall(id="1", name=name, arguments=args, raw_arguments="{}")


def test_budget_step_limit():
    b = Budget(max_steps=2, max_tokens=0, max_usd=0)
    assert b.ok()
    b.tick_step()
    assert b.ok()
    b.tick_step()
    assert not b.ok()
    assert "step limit" in b.stop_reason()


def test_budget_token_and_cost_limits():
    b = Budget(max_steps=0, max_tokens=100, max_usd=0.5)
    b.charge(150, 0.0)
    assert not b.ok() and "token limit" in b.stop_reason()
    b2 = Budget(max_steps=0, max_tokens=0, max_usd=0.5)
    b2.charge(0, 0.6)
    assert not b2.ok() and "cost limit" in b2.stop_reason()


def test_budget_disabled_dimensions():
    # All limits <= 0 means unbounded.
    b = Budget(max_steps=0, max_tokens=0, max_usd=0)
    b.tick_step()
    b.charge(10_000, 100.0)
    assert b.ok()


def test_per_tool_limit():
    b = Budget(max_steps=10, max_tokens=0, max_usd=0, tool_call_limits={"web_search": 1})
    assert b.tool_allowed("web_search")
    b.charge_tool("web_search")
    assert not b.tool_allowed("web_search")
    assert b.tool_allowed("search_literature")  # no limit set


def test_repeat_detection():
    st = AgentState("goal", repeat_limit=2)
    c = _call(args={"query": "same"})
    assert not st.is_repeating(c)
    st.register_call(c)
    assert not st.is_repeating(c)  # count 1 < 2
    st.register_call(c)
    assert st.is_repeating(c)  # count 2 >= 2
    # different args are tracked separately
    assert not st.is_repeating(_call(args={"query": "different"}))
