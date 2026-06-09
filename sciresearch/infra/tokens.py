"""Token counting and token-level chunking.

We use ``cl100k_base`` as a model-agnostic proxy tokenizer. Exact token counts for
DeepSeek/Qwen differ slightly, but this is consistent and good enough for chunking
boundaries and budget estimation (and far better than character counting).
"""

from __future__ import annotations

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENC.encode(text))


def encode(text: str) -> list[int]:
    return _ENC.encode(text)


def decode(token_ids: list[int]) -> str:
    return _ENC.decode(token_ids)


def chunk_by_tokens(text: str, chunk_tokens: int, overlap: int) -> list[str]:
    """Split text into token windows with overlap. Returns decoded text chunks."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    overlap = max(0, min(overlap, chunk_tokens - 1))
    ids = _ENC.encode(text)
    if not ids:
        return []
    step = chunk_tokens - overlap
    chunks: list[str] = []
    for start in range(0, len(ids), step):
        window = ids[start : start + chunk_tokens]
        if not window:
            break
        chunks.append(_ENC.decode(window))
        if start + chunk_tokens >= len(ids):
            break
    return chunks
