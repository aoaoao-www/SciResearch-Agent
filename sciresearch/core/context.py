"""Context-window management.

Long research runs overflow the model's context. We never DROP messages (that would
break the assistant↔tool_call pairing the API requires); instead we SHRINK the content
of older tool observations and assistant musings, while preserving the system prompt,
the recent turns, and—crucially—the structural tool_call metadata.

The plan and findings are preserved separately by the orchestrator (re-injected each
step), so compaction can safely compress raw observations (§9).
"""

from __future__ import annotations

from typing import Any

from sciresearch.infra.tokens import count_tokens

_SHRINK_TO = 280  # chars to keep when compressing an old observation


def _message_tokens(m: dict[str, Any]) -> int:
    total = count_tokens(str(m.get("content") or ""))
    for tc in m.get("tool_calls") or []:
        total += count_tokens(tc.get("function", {}).get("arguments", ""))
    return total


def transcript_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(_message_tokens(m) for m in messages)


def _shrink(m: dict[str, Any]) -> dict[str, Any]:
    content = str(m.get("content") or "")
    if len(content) <= _SHRINK_TO:
        return m
    shrunk = dict(m)
    head = content[:_SHRINK_TO].rstrip()
    shrunk["content"] = f"{head}\n…[older observation truncated to save context]"
    return shrunk


def compact(
    messages: list[dict[str, Any]], ctx_token_budget: int, keep_recent: int = 6
) -> list[dict[str, Any]]:
    """Compress old observations if the transcript exceeds the budget.

    System message (index 0) and the last ``keep_recent`` messages are kept verbatim.
    """
    if ctx_token_budget <= 0 or transcript_tokens(messages) <= ctx_token_budget:
        return messages
    if len(messages) <= keep_recent + 1:
        return messages

    head = messages[:1]
    tail = messages[-keep_recent:]
    middle = messages[1:-keep_recent]
    compacted = head + [_shrink(m) for m in middle] + tail
    return compacted
