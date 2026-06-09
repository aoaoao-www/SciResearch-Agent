"""LLMProvider: async, OpenAI-compatible, tool-calling chat with usage tracking.

The orchestrator talks only to this class. It normalizes the OpenAI response into a
small dataclass so the rest of the codebase never touches raw SDK objects, and it
accumulates token usage + estimated USD for the Budget guard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from sciresearch.config import ModelConfig
from sciresearch.infra.tokens import count_tokens


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    parse_error: str | None = None


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    finish_reason: str
    cost_usd: float
    message: dict[str, Any]  # assistant message to append to the transcript

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


def tool_result_message(call_id: str, content: str) -> dict[str, Any]:
    """Build a ``role=tool`` message that answers a specific tool_call."""
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class LLMProvider:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = AsyncOpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            timeout=cfg.request_timeout_s,
            max_retries=cfg.max_retries,
        )
        self.total_usage = Usage()
        self.total_cost_usd = 0.0

    def _cost(self, usage: Usage) -> float:
        return (
            usage.prompt_tokens / 1_000_000 * self.cfg.price_per_1m_input
            + usage.completion_tokens / 1_000_000 * self.cfg.price_per_1m_output
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.cfg.name,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message

        # Normalize tool calls.
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or "{}"
            parsed: dict[str, Any] = {}
            err: str | None = None
            try:
                loaded = json.loads(raw) if raw.strip() else {}
                parsed = loaded if isinstance(loaded, dict) else {"_value": loaded}
            except json.JSONDecodeError as e:
                err = f"invalid JSON arguments: {e}"
            calls.append(
                ToolCall(id=tc.id, name=tc.function.name, arguments=parsed, raw_arguments=raw, parse_error=err)
            )

        # Usage: prefer server-reported; fall back to a local estimate.
        if resp.usage is not None:
            usage = Usage(
                prompt_tokens=resp.usage.prompt_tokens or 0,
                completion_tokens=resp.usage.completion_tokens or 0,
                total_tokens=resp.usage.total_tokens or 0,
            )
        else:
            pt = sum(count_tokens(str(m.get("content") or "")) for m in messages)
            ct = count_tokens(msg.content or "")
            usage = Usage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct)

        cost = self._cost(usage)
        self.total_usage.add(usage)
        self.total_cost_usd += cost

        # Rebuild the assistant message dict for the transcript (preserve tool_calls).
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.raw_arguments},
                }
                for c in calls
            ]

        return LLMResponse(
            text=msg.content or "",
            tool_calls=calls,
            usage=usage,
            finish_reason=choice.finish_reason or "",
            cost_usd=cost,
            message=assistant_msg,
        )
