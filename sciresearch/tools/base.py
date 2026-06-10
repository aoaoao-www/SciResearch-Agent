"""Tool abstraction, OpenAI schema export, and a fail-safe dispatcher.

The dispatcher is where reliability lives: bad arguments and tool exceptions are
turned into *structured error text* and returned to the model, never raised out of
the loop. That is what lets the agent re-route or retry instead of crashing (§5 #2).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from sciresearch.config import Config
    from sciresearch.core.state import AgentState
    from sciresearch.infra.embeddings import Embedder
    from sciresearch.infra.llm import LLMProvider
    from sciresearch.infra.reranker import Reranker
    from sciresearch.infra.vectorstore import VectorStore
    from sciresearch.infra.vision import VisionProvider
    from sciresearch.tools.web import WebSearcher


@dataclass
class ToolContext:
    """Shared resources handed to every tool invocation."""

    cfg: Config
    store: VectorStore
    embedder: Embedder
    llm: LLMProvider
    state: AgentState
    web: WebSearcher | None = None
    vision: VisionProvider | None = None
    reranker: Reranker | None = None
    verify_llm: LLMProvider | None = None  # independent judge for verify_claim; None => use llm


@dataclass
class ToolResult:
    ok: bool
    observation: str  # text fed back to the model
    summary: str  # short line for traces + context compaction
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def error_result(etype: str, message: str, hint: str) -> ToolResult:
    """A structured, model-readable error the agent can act on."""
    obs = f"ERROR [{etype}]: {message}\nSuggestion: {hint}"
    return ToolResult(ok=False, observation=obs, summary=f"error: {etype}", error=message)


def _strip_titles(node: Any) -> Any:
    """Remove pydantic's verbose 'title' keys from JSON schema (cosmetic, smaller prompt)."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


class Tool(ABC):
    name: str
    description: str
    args_model: type[BaseModel]

    @abstractmethod
    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult: ...

    def openai_schema(self) -> dict[str, Any]:
        params = _strip_titles(self.args_model.model_json_schema())
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools: dict[str, Tool] = {t.name: t for t in tools}

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.openai_schema() for t in self._tools.values()]

    async def dispatch(
        self, name: str, raw_args: dict[str, Any], ctx: ToolContext, parse_error: str | None = None
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return error_result(
                "UnknownTool",
                f"no tool named '{name}'",
                f"choose one of: {', '.join(self._tools)}",
            )
        if parse_error is not None:
            return error_result(
                "BadArguments",
                f"could not parse tool arguments: {parse_error}",
                "re-issue the call with valid JSON matching the tool schema",
            )
        try:
            args = tool.args_model.model_validate(raw_args)
        except ValidationError as e:
            return error_result(
                "InvalidArguments",
                f"arguments did not match schema for '{name}': {e.errors(include_url=False)}",
                "fix the arguments to match the tool's parameter schema and try again",
            )
        try:
            return await tool.run(args, ctx)
        except Exception as e:
            return error_result(
                type(e).__name__,
                str(e) or "tool raised an exception",
                "the tool failed; try a different approach, different inputs, or another tool",
            )
