"""Error recovery: every failure path must return a structured ToolResult, never raise."""

import pytest
from pydantic import BaseModel
from sciresearch.core.state import AgentState
from sciresearch.core.verify import judge_claim
from sciresearch.tools.base import Tool, ToolContext, ToolRegistry, ToolResult


class _Args(BaseModel):
    x: int


class _Boom(Tool):
    name = "boom"
    description = "always raises"
    args_model = _Args

    async def run(self, args: _Args, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        raise RuntimeError("kaboom")


def _ctx() -> ToolContext:
    return ToolContext(cfg=None, store=None, embedder=None, llm=None, state=AgentState("g"))  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_unknown_tool_is_structured():
    reg = ToolRegistry([_Boom()])
    r = await reg.dispatch("nope", {}, _ctx())
    assert not r.ok and "UnknownTool" in r.observation


@pytest.mark.asyncio
async def test_invalid_args_is_structured():
    reg = ToolRegistry([_Boom()])
    r = await reg.dispatch("boom", {"x": "not-an-int"}, _ctx())
    assert not r.ok and "InvalidArguments" in r.observation


@pytest.mark.asyncio
async def test_parse_error_is_structured():
    reg = ToolRegistry([_Boom()])
    r = await reg.dispatch("boom", {}, _ctx(), parse_error="invalid JSON")
    assert not r.ok and "BadArguments" in r.observation


@pytest.mark.asyncio
async def test_tool_exception_becomes_structured_error():
    reg = ToolRegistry([_Boom()])
    r = await reg.dispatch("boom", {"x": 1}, _ctx())
    assert not r.ok
    assert "RuntimeError" in r.observation and "kaboom" in r.observation


@pytest.mark.asyncio
async def test_judge_no_evidence_is_unsupported():
    # No evidence -> unsupported with zero score, without calling the LLM.
    r = await judge_claim(None, "some claim", [])  # type: ignore[arg-type]
    assert r.supported is False and r.score == 0.0
