from sciresearch.core.context import compact, transcript_tokens
from sciresearch.tools.document import _parse_pages


def test_parse_pages():
    assert _parse_pages(None) is None
    assert _parse_pages("3") == [3]
    assert _parse_pages("3-5") == [3, 4, 5]
    assert _parse_pages("2,4,6") == [2, 4, 6]
    assert _parse_pages("1-2,5") == [1, 2, 5]


def test_compact_preserves_structure_and_shrinks():
    big = "x" * 5000
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "search", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "a", "content": big},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "b", "type": "function", "function": {"name": "search", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "b", "content": big},
        {"role": "assistant", "content": "thinking"},
        {"role": "user", "content": "recent"},
    ]
    before = transcript_tokens(messages)
    out = compact(messages, ctx_token_budget=200, keep_recent=2)
    after = transcript_tokens(out)
    # same count of messages, same roles & tool_call structure preserved
    assert len(out) == len(messages)
    assert [m["role"] for m in out] == [m["role"] for m in messages]
    assert out[1]["tool_calls"][0]["id"] == "a"
    # the last keep_recent messages are untouched
    assert out[-1]["content"] == "recent"
    # older big observations were shrunk
    assert after < before


def test_compact_noop_under_budget():
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert compact(messages, ctx_token_budget=10_000) == messages
