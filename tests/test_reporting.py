import numpy as np
from sciresearch.core.reporting import assemble_report, compute_confidence
from sciresearch.core.state import AgentState
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Claim, FinishArgs, FinishClaim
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
