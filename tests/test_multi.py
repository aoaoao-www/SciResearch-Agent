"""Deterministic tests for the multi-agent merge (no LLM/network)."""

from sciresearch.core.multi import MultiAgent
from sciresearch.schemas.report import Citation, Claim, Report


def _report(qid, claims, citations, limitations=""):
    return Report(
        question=qid, summary=qid.upper(), claims=claims, citations=citations, limitations=limitations
    )


def test_merge_maps_citations_and_filters_fallback():
    m = MultiAgent.__new__(MultiAgent)  # bypass __init__ (no LLM needed for _merge)

    rep1 = _report(
        "a",
        claims=[
            Claim(text="claim one", citations=[1]),
            # a sub-agent's budget-exhaustion placeholder — must be dropped
            Claim(text="Partial evidence was gathered but not synthesized into a verified answer."),
        ],
        citations=[Citation(id=1, chunk_id="d::p1::c0", doc_id="d", page=1, quote="q1")],
    )
    rep2 = _report(
        "b",
        claims=[Claim(text="claim two", citations=[1])],
        citations=[Citation(id=1, chunk_id="e::p2::c3", doc_id="e", page=2, quote="q2")],
        limitations="some caveat",
    )
    results = [("subq a", rep1, 3, 100), ("subq b", rep2, 4, 200)]

    finish = m._merge("synthesized summary", results)

    texts = [c.text for c in finish.claims]
    assert "claim one" in texts and "claim two" in texts
    assert not any("not synthesized" in t for t in texts)  # fallback filtered out

    by_text = {c.text: c.citation_chunk_ids for c in finish.claims}
    assert by_text["claim one"] == ["d::p1::c0"]  # citation id -> chunk_id mapped
    assert by_text["claim two"] == ["e::p2::c3"]

    assert finish.summary == "synthesized summary"
    assert "some caveat" in finish.limitations
