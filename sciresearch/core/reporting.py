"""Assemble the model's finish payload into a verified, cited Report.

Confidence is NOT taken from the model. It is computed from reproducible signals (§8):
  * citation coverage   — fraction of claims carrying at least one resolvable citation
  * retrieval relevance — mean relevance of chunks the agent actually retrieved
  * verify pass-rate    — fraction of claims judged supported by their evidence (added in P1)
The exact weights live here so the number is explainable and reproducible.
"""

from __future__ import annotations

from sciresearch.core.state import AgentState
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Citation, Claim, FinishArgs, Report

_QUOTE_CHARS = 240


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def compute_confidence(
    claims: list[Claim], retrieval_scores: list[float]
) -> tuple[float, dict[str, float]]:
    """Aggregate reproducible signals into an overall confidence in [0,1].

    With verification available, ``claim.verify_score`` (set by verify_report) feeds a
    verify pass-rate signal; before verification only coverage + relevance are used.
    """
    coverage = _mean([1.0 if c.citations else 0.0 for c in claims])
    relevance = _clamp01(_mean([_clamp01(s) for s in retrieval_scores]))
    signals = {
        "citation_coverage": round(coverage, 4),
        "retrieval_relevance": round(relevance, 4),
    }

    verified = [c for c in claims if c.citations]
    has_verify = any(c.verify_reason for c in claims)
    if has_verify and verified:
        verify_pass = _mean([c.verify_score for c in verified])
        signals["verify_pass_rate"] = round(verify_pass, 4)
        overall = 0.5 * verify_pass + 0.25 * coverage + 0.25 * relevance
    else:
        overall = 0.5 * coverage + 0.5 * relevance

    return round(_clamp01(overall), 4), signals


def assemble_report(
    goal: str,
    finish_args: FinishArgs,
    state: AgentState,
    store: VectorStore,
    trajectory_id: str,
) -> Report:
    """Resolve chunk_ids -> numbered citations and build a provisional (unverified) report."""
    citations: list[Citation] = []
    cid_for_chunk: dict[str, int] = {}
    unresolved: list[str] = []

    def ensure_citation(chunk_id: str) -> int | None:
        if chunk_id in cid_for_chunk:
            return cid_for_chunk[chunk_id]
        chunk = store.get_chunk(chunk_id)
        if chunk is None:
            if chunk_id not in unresolved:
                unresolved.append(chunk_id)
            return None
        new_id = len(citations) + 1
        quote = chunk.text.strip().replace("\n", " ")
        if len(quote) > _QUOTE_CHARS:
            quote = quote[: _QUOTE_CHARS - 1] + "…"
        citations.append(
            Citation(
                id=new_id, chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, page=chunk.page, quote=quote
            )
        )
        cid_for_chunk[chunk_id] = new_id
        return new_id

    claims: list[Claim] = []
    for fc in finish_args.claims:
        ids: list[int] = []
        for chunk_id in fc.citation_chunk_ids:
            cid = ensure_citation(chunk_id)
            if cid is not None and cid not in ids:
                ids.append(cid)
        # Provisional supported/confidence; verify_report (P1) refines these.
        claims.append(
            Claim(
                text=fc.text,
                citations=ids,
                supported=bool(ids),
                verify_score=0.0,
                confidence=0.0,
            )
        )

    limitations = finish_args.limitations.strip()
    if unresolved:
        note = (
            "Some cited chunk_ids did not resolve to real evidence and were dropped: "
            + ", ".join(unresolved[:10])
        )
        limitations = f"{limitations}\n{note}".strip() if limitations else note

    overall, signals = compute_confidence(claims, state.retrieval_scores)
    for c in claims:
        # Provisional per-claim confidence from coverage + relevance.
        c.confidence = round(signals["retrieval_relevance"] * (1.0 if c.citations else 0.3), 4)

    return Report(
        question=goal,
        summary=finish_args.summary,
        claims=claims,
        citations=citations,
        confidence=overall,
        confidence_signals=signals,
        limitations=limitations,
        trajectory_id=trajectory_id,
    )
