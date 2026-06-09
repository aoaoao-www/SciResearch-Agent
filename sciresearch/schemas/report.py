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
        description="The answer to the question, written with [n] markers that "
        "reference the numbered claims/citations."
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
    chunk_id: str
    doc_id: str
    page: int
    quote: str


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
        lines = [f"# {self.question}", "", self.summary, ""]
        if self.claims:
            lines.append("## Claims")
            for c in self.claims:
                mark = "✓" if c.supported else "✗"
                cites = ", ".join(f"[{i}]" for i in c.citations) or "(no citation)"
                lines.append(f"- {mark} {c.text} {cites}  ·conf={c.confidence:.2f}")
            lines.append("")
        if self.citations:
            lines.append("## Citations")
            for cit in self.citations:
                q = cit.quote.strip().replace("\n", " ")
                if len(q) > 200:
                    q = q[:199] + "…"
                lines.append(f"[{cit.id}] {cit.doc_id} p.{cit.page} · {cit.chunk_id}\n    “{q}”")
            lines.append("")
        if self.limitations:
            lines.append("## Limitations")
            lines.append(self.limitations)
            lines.append("")
        lines.append(f"**Overall confidence: {self.confidence:.2f}**  ({self.confidence_signals})")
        return "\n".join(lines)
