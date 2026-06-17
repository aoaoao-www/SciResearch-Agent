"""Assemble the model's finish payload into a verified, cited Report.

Confidence is NOT taken from the model. It is computed from reproducible signals (§8):
  * citation coverage   — fraction of claims carrying at least one resolvable citation
  * retrieval relevance — mean relevance of chunks the agent actually retrieved
  * verify pass-rate    — fraction of claims judged supported by their evidence (added in P1)
The exact weights live here so the number is explainable and reproducible.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from sciresearch.core.state import AgentState
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Citation, Claim, FinishArgs, Report

if TYPE_CHECKING:
    from sciresearch.core.verify import Verifier
    from sciresearch.infra.llm import LLMProvider

_QUOTE_CHARS = 240
# Inline chunk_id markers the model writes in the summary, e.g. [descreg::p1::c0]. We rewrite
# these to numbered [n] so the prose matches the Citations table exactly (the model cannot know
# the numbers — they are assigned here). Bare [1] markers (no '::') are left untouched.
_CHUNK_CITE_RE = re.compile(r"\[([^\[\]]+?::p\d+::c\d+)\]")
# Numbered markers [n] in the (already-rewritten) summary, used to flag unverified claims.
_NUM_CITE_RE = re.compile(r"\[(\d+)\]")


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _section_for_page(outline: list[dict], page: int, _max: int = 70) -> str:
    """The section heading a page falls under: the last heading (in reading order) on/before it."""
    sec = ""
    for o in outline:
        if int(o.get("page", 0)) <= page:
            sec = str(o.get("heading", ""))
    return sec[: _max - 1] + "…" if len(sec) > _max else sec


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

    # Only claims that actually got a verdict (verify_reason set) count toward the pass-rate —
    # claims the judge couldn't reach (degraded) are excluded, not scored 0.
    verified = [c for c in claims if c.citations and c.verify_reason]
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
    outline_cache: dict[str, list[dict]] = {}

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
        # Prefer the position-accurate section stored on the chunk at index time; fall back to a
        # page-level lookup for older indexes (or PyMuPDF docs) that don't carry one.
        section = chunk.section
        if not section:
            if chunk.doc_id not in outline_cache:
                outline_cache[chunk.doc_id] = store.get_outline(chunk.doc_id)
            section = _section_for_page(outline_cache[chunk.doc_id], chunk.page)
        citations.append(
            Citation(
                id=new_id, chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, page=chunk.page,
                quote=quote, title=chunk.title, section=section,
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

    # Rewrite inline [chunk_id] markers in the summary to numbered [n]. ensure_citation both
    # registers any summary-only evidence (so it appears in the Citations table) and returns
    # its number; unresolvable ids become [?] and are captured in `unresolved` for the note.
    def _renumber(m: re.Match[str]) -> str:
        cid = ensure_citation(m.group(1))
        return f"[{cid}]" if cid is not None else "[?]"

    summary = _CHUNK_CITE_RE.sub(_renumber, finish_args.summary)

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
        summary=summary,
        claims=claims,
        citations=citations,
        confidence=overall,
        confidence_signals=signals,
        limitations=limitations,
        trajectory_id=trajectory_id,
    )


async def finalize_report(
    goal: str,
    finish_args: FinishArgs,
    state: AgentState,
    store: VectorStore,
    trajectory_id: str,
    *,
    verifier: Verifier | None = None,
    verify_llm: LLMProvider | None = None,
) -> Report:
    """The ONE finalization path shared by every engine (orchestrator, multi-agent).

    assemble (resolve citations, rewrite summary markers) → optionally verify each claim with the
    judge model → recompute confidence from the verified signals → flag unverified citations.
    Keeping this in one place is why the engines can't silently drift (they did once).
    """
    report = assemble_report(goal, finish_args, state, store, trajectory_id)
    if verifier is not None and verify_llm is not None:
        report = await verifier.verify_report(report, store, verify_llm)
        report.confidence, report.confidence_signals = compute_confidence(
            report.claims, state.retrieval_scores
        )
        flag_unverified_citations(report)
    report.trajectory_id = trajectory_id
    return report


def flag_unverified_citations(report: Report) -> None:
    """Post-verification: mark summary citations that back ONLY unsupported claims as ``[n⚠]``.

    A ✗ claim otherwise just lowers confidence and sits silently in the prose. Here we surface
    it inline: a citation cited exclusively by claims that failed verification gets a ⚠ next to
    its number, with a one-line legend in limitations. Citations backing any supported claim are
    left clean. Mutates ``report`` in place; safe to call once, after verify_report.
    """
    supported_cids: set[int] = set()
    cited_cids: set[int] = set()
    for c in report.claims:
        for cid in c.citations:
            cited_cids.add(cid)
            if c.supported:
                supported_cids.add(cid)
    weak = cited_cids - supported_cids
    if not weak:
        return

    def _mark(m: re.Match[str]) -> str:
        n = int(m.group(1))
        return f"[{n}⚠]" if n in weak else m.group(0)

    report.summary = _NUM_CITE_RE.sub(_mark, report.summary)
    note = "⚠ marks a citation whose claim failed verification — treat it with caution."
    report.limitations = f"{report.limitations}\n{note}".strip() if report.limitations else note
