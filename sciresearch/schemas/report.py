"""Report schemas.

Two layers, on purpose:

* ``FinishArgs`` / ``FinishClaim`` — what the *model* supplies when it calls the
  ``finish`` tool. The model only provides prose + which chunk_ids back each claim.
* ``Report`` / ``Claim`` / ``Citation`` — the *assembled, verified* artifact. We
  resolve chunk_ids into numbered citations, run verification to fill ``supported``,
  and compute ``confidence`` from reproducible signals (§8). The model never sets
  the final confidence — that would be an unfalsifiable magic number.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# ---- model-facing (finish tool input) ------------------------------------


class FinishClaim(BaseModel):
    text: str = Field(description="A single factual claim, stated plainly.")
    citation_chunk_ids: list[str] = Field(
        default_factory=list,
        description="chunk_ids (from search/read observations) that support this claim.",
    )


class FinishArgs(BaseModel):
    summary: str = Field(
        description="The answer to the question. Cite evidence inline by its exact chunk_id in "
        "brackets, e.g. [grounding_dino::p4::c1] — the same ids you use in claims. Do NOT write "
        "numbered markers like [1]; those are assigned during assembly."
    )
    claims: list[FinishClaim] = Field(
        default_factory=list,
        description="The atomic claims the answer rests on, each with supporting chunk_ids.",
    )
    limitations: str = Field(
        default="",
        description="Honest caveats: what is uncertain, missing, or out of scope.",
    )


# ---- assembled / verified artifact ---------------------------------------


class Citation(BaseModel):
    id: int
    chunk_id: str  # stable internal handle (kept for reproducibility/trace; not shown to users)
    doc_id: str
    page: int
    quote: str
    title: str = ""  # human-facing paper title (rendered instead of the chunk_id)
    section: str = ""  # section heading covering the cited page (from the outline), best-effort


class Claim(BaseModel):
    text: str
    citations: list[int] = Field(default_factory=list)  # citation ids
    supported: bool = False  # filled by verify_report
    verify_score: float = 0.0  # filled by verify_report
    verify_reason: str = ""
    confidence: float = 0.0  # computed from reproducible signals


class Report(BaseModel):
    question: str
    summary: str
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    confidence_signals: dict[str, float] = Field(default_factory=dict)
    limitations: str = ""
    trajectory_id: str = ""

    def render_markdown(self) -> str:
        # Claims are kept on the Report (they drive confidence, verification, and the trace) but
        # are NOT rendered: a per-claim ✓/✗ dump just restates the summary and adds little for the
        # reader. The verification signal still surfaces via confidence, [n⚠] markers, limitations.
        lines = [f"# {self.question}", "", self.summary, ""]
        if self.citations:
            lines.append("## Citations")
            for cit in self.citations:
                q = cit.quote.strip().replace("\n", " ")
                if len(q) > 200:
                    q = q[:199] + "…"
                head = cit.title or cit.doc_id
                if cit.section and cit.section != cit.title:
                    head += f" · §{cit.section}"
                lines.append(f"[{cit.id}] {head}, p.{cit.page}\n    “{q}”")
            lines.append("")
        if self.limitations:
            lines.append("## Limitations")
            lines.append(self.limitations)
            lines.append("")
        lines.append(f"**Overall confidence: {self.confidence:.2f}**  ({self.confidence_signals})")
        return "\n".join(lines)
