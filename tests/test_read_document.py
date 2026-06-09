"""read_document modes: targeted (pages/section) · overview (full|outline). No LLM/MinerU."""

import numpy as np
import pytest
from sciresearch.core.state import AgentState
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.retrieval import StoredChunk
from sciresearch.tools import document as docmod
from sciresearch.tools.base import ToolContext
from sciresearch.tools.document import (
    ReadDocArgs,
    ReadDocumentTool,
    _parse_pages,
    _section_to_pages,
)


def _store() -> VectorStore:
    vs = VectorStore(dim=2)
    chunks = [
        StoredChunk(chunk_id=f"d::p{p}::c0", doc_id="d", title="T", page=p, text=f"page {p} content")
        for p in (1, 2, 3)
    ]
    vs.add(chunks, np.eye(3, 2, dtype=np.float32))
    vs.set_document(
        "d", "My Paper", {1: "page 1 content", 2: "page 2 content", 3: "page 3 content"},
        outline=[
            {"level": 1, "heading": "My Paper", "page": 1},
            {"level": 2, "heading": "Introduction", "page": 1},
            {"level": 2, "heading": "Method", "page": 2},
            {"level": 2, "heading": "Experiments", "page": 3},
        ],
        figures=[{"fig_id": "fig1", "kind": "figure", "page": 2, "caption": "F1", "image_path": "/x/fig1.jpg"}],
    )
    return vs


def _ctx(vs: VectorStore) -> ToolContext:
    return ToolContext(cfg=None, store=vs, embedder=None, llm=None, state=AgentState("g"), web=None)  # type: ignore[arg-type]


def test_parse_pages():
    assert _parse_pages(None) is None
    assert _parse_pages("3-5") == [3, 4, 5]
    assert _parse_pages("2,4,6") == [2, 4, 6]
    assert _parse_pages(7) == [7]  # bare integer
    assert _parse_pages("7") == [7]


@pytest.mark.asyncio
async def test_targeted_pages_integer():
    r = await ReadDocumentTool().run(ReadDocArgs(doc_id="d", pages=2), _ctx(_store()))
    assert r.ok and "page 2 content" in r.observation and r.data["pages"] == [2]


def test_section_to_pages():
    outline = _store().get_outline("d")
    assert 2 in _section_to_pages(outline, "Method", [1, 2, 3])
    assert _section_to_pages(outline, "Nonexistent", [1, 2, 3]) == []


@pytest.mark.asyncio
async def test_overview_small_doc_returns_full():
    r = await ReadDocumentTool().run(ReadDocArgs(doc_id="d"), _ctx(_store()))
    assert r.ok
    assert "page 1 content" in r.observation and "page 3 content" in r.observation
    assert "OUTLINE" not in r.observation


@pytest.mark.asyncio
async def test_overview_large_doc_returns_outline(monkeypatch):
    monkeypatch.setattr(docmod, "_MAX_OBS_TOKENS", 1)  # force the long-doc path
    r = await ReadDocumentTool().run(ReadDocArgs(doc_id="d"), _ctx(_store()))
    assert "OUTLINE" in r.observation
    assert "Method" in r.observation and "fig1" in r.observation


@pytest.mark.asyncio
async def test_targeted_pages():
    r = await ReadDocumentTool().run(ReadDocArgs(doc_id="d", pages="2"), _ctx(_store()))
    assert "page 2 content" in r.observation
    assert "page 1 content" not in r.observation
    assert r.data["pages"] == [2]


@pytest.mark.asyncio
async def test_section_targeted():
    r = await ReadDocumentTool().run(ReadDocArgs(doc_id="d", section="Method"), _ctx(_store()))
    assert r.ok and "page 2 content" in r.observation


@pytest.mark.asyncio
async def test_unknown_doc():
    r = await ReadDocumentTool().run(ReadDocArgs(doc_id="nope"), _ctx(_store()))
    assert not r.ok and "DocNotFound" in r.observation
