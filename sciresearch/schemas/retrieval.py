"""Retrieval data contracts. Every chunk carries a stable ``chunk_id`` so claims
can be traced back to evidence at verification time."""

from __future__ import annotations

from pydantic import BaseModel


class StoredChunk(BaseModel):
    """A chunk persisted in the index alongside its vector."""

    chunk_id: str
    doc_id: str
    title: str
    page: int
    text: str
    section: str = ""  # section heading the chunk starts under (position-accurate, from the outline)


class RetrievedChunk(BaseModel):
    """A chunk returned by a retrieval tool, with its relevance score."""

    chunk_id: str
    doc_id: str
    page: int
    text: str
    score: float

    def preview(self, max_chars: int = 320) -> str:
        t = self.text.strip().replace("\n", " ")
        return t if len(t) <= max_chars else t[: max_chars - 1] + "…"
