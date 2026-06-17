import numpy as np
from sciresearch.core.reporting import (
    assemble_report,
    compute_confidence,
    flag_unverified_citations,
)
from sciresearch.core.state import AgentState
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Citation, Claim, FinishArgs, FinishClaim, Report
from sciresearch.schemas.retrieval import StoredChunk


def _store():
    vs = VectorStore(dim=2)
    chunks = [
        StoredChunk(chunk_id="d1::p1::c0", doc_id="d1", title="T", page=1, text="evidence one"),
        StoredChunk(chunk_id="d1::p1::c1", doc_id="d1", title="T", page=1, text="evidence two"),
    ]
    vs.add(chunks, np.vstack([[1.0, 0.0], [0.0, 1.0]]).astype(np.float32))
    return vs


def test_assemble_resolves_citations_and_drops_unresolved():
    vs = _store()
    state = AgentState("q")
    state.record_retrieval_scores([0.8, 0.6])
    finish = FinishArgs(
        summary="answer [1][2]",
        claims=[
            FinishClaim(text="claim A", citation_chunk_ids=["d1::p1::c0"]),
            FinishClaim(text="claim B", citation_chunk_ids=["d1::p1::c1", "ghost::id"]),
            FinishClaim(text="claim C", citation_chunk_ids=[]),
        ],
        limitations="some caveat",
    )
    report = assemble_report("q", finish, state, vs, "traj1")
    assert len(report.citations) == 2  # only real chunks become citations
    assert report.claims[0].citations == [1]
    assert report.claims[1].citations == [2]  # ghost dropped
    assert report.claims[2].citations == []
    assert report.claims[0].supported is True
    assert report.claims[2].supported is False
    assert "ghost::id" in report.limitations  # unresolved noted
    assert report.trajectory_id == "traj1"


def test_summary_chunk_ids_rewritten_to_numbers():
    vs = _store()
    state = AgentState("q")
    state.record_retrieval_scores([0.8])
    finish = FinishArgs(
        summary="A wins [d1::p1::c0] and also [d1::p1::c1]; ghost [zz::p9::c9].",
        claims=[FinishClaim(text="claim A", citation_chunk_ids=["d1::p1::c0"])],
        limitations="",
    )
    report = assemble_report("q", finish, state, vs, "t")
    # claim cite -> [1]; summary-only c1 -> [2] (and enters the table); bad id -> [?]
    assert report.summary == "A wins [1] and also [2]; ghost [?]."
    assert "::" not in report.summary  # no raw chunk_ids leak into prose
    assert len(report.citations) == 2
    assert "zz::p9::c9" in report.limitations


def test_flag_unverified_marks_failed_claim_citations():
    report = Report(
        question="q",
        summary="A [1] and B [2].",
        claims=[
            Claim(text="A", citations=[1], supported=True),
            Claim(text="B", citations=[2], supported=False),
        ],
        citations=[
            Citation(id=1, chunk_id="d1::p1::c0", doc_id="d1", page=1, quote="x"),
            Citation(id=2, chunk_id="d1::p1::c1", doc_id="d1", page=1, quote="y"),
        ],
    )
    flag_unverified_citations(report)
    assert report.summary == "A [1] and B [2⚠]."  # supported untouched, failed -> ⚠
    assert "⚠" in report.limitations


def test_flag_unverified_noop_when_all_supported():
    report = Report(
        question="q",
        summary="A [1].",
        claims=[Claim(text="A", citations=[1], supported=True)],
        citations=[Citation(id=1, chunk_id="d1::p1::c0", doc_id="d1", page=1, quote="x")],
    )
    flag_unverified_citations(report)
    assert report.summary == "A [1]."
    assert "⚠" not in report.limitations


def test_compute_confidence_signals():
    claims = [
        Claim(text="a", citations=[1]),
        Claim(text="b", citations=[]),
    ]
    overall, signals = compute_confidence(claims, [0.9, 0.7])
    assert signals["citation_coverage"] == 0.5
    assert 0.0 <= overall <= 1.0
    assert "verify_pass_rate" not in signals  # no verification yet


def test_compute_confidence_with_verification():
    claims = [Claim(text="a", citations=[1], verify_score=1.0, verify_reason="ok")]
    overall, signals = compute_confidence(claims, [0.8])
    assert "verify_pass_rate" in signals
    assert overall > 0


def test_degraded_claim_excluded_from_verify_pass():
    # A judge outage leaves a cited claim un-judged (verify_reason=""): it must NOT be scored 0
    # and drag the pass-rate down — only actually-judged claims count.
    judged = Claim(text="a", citations=[1], verify_score=1.0, verify_reason="ok")
    degraded = Claim(text="b", citations=[2], verify_score=0.0, verify_reason="")
    _overall, signals = compute_confidence([judged, degraded], [0.9, 0.8])
    assert signals["verify_pass_rate"] == 1.0
