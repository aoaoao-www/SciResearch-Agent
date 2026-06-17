"""Claim verification — the engine behind verifiable termination (§8).

A single LLM judge call decides whether a piece of evidence supports a claim, returning a
structured {supported, score, reason}. The same primitive powers both the `verify_claim`
tool (model-initiated, mid-loop) and `verify_report` (mandatory, post-loop). The judge is
told to be conservative and to use ONLY the supplied evidence — no outside knowledge — so the
signal is about grounding, not the model's prior beliefs.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Report

_JUDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "judgment",
        "description": "Report whether the EVIDENCE supports the CLAIM.",
        "parameters": {
            "type": "object",
            "properties": {
                "supported": {
                    "type": "boolean",
                    "description": "true only if the evidence directly states or clearly entails the claim",
                },
                "score": {
                    "type": "number",
                    "description": "0.0-1.0: degree to which the evidence supports the claim",
                },
                "reason": {"type": "string", "description": "one-sentence justification"},
            },
            "required": ["supported", "score", "reason"],
        },
    },
}

_JUDGE_SYSTEM = (
    "You are a strict scientific fact-checker. Decide whether the EVIDENCE supports the CLAIM. "
    "Be conservative: mark 'supported' true only if the evidence directly states or clearly "
    "entails the claim. Use ONLY the provided evidence, not outside knowledge. Always answer by "
    "calling the judgment tool."
)


@dataclass
class JudgeResult:
    supported: bool
    score: float
    reason: str
    error: bool = False  # True => verification itself failed (judge unavailable), not a real verdict


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


async def judge_claim(llm: LLMProvider, claim: str, evidence_texts: list[str]) -> JudgeResult:
    if not evidence_texts:
        return JudgeResult(False, 0.0, "no evidence cited for this claim")
    evidence = "\n\n".join(f"[E{i + 1}] {t}" for i, t in enumerate(evidence_texts))
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": f"CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence}"},
    ]
    try:
        resp = await llm.chat(messages, tools=[_JUDGE_TOOL], tool_choice="auto", temperature=0.0)
    except Exception as e:
        return JudgeResult(False, 0.0, f"verification call failed: {e}", error=True)
    for c in resp.tool_calls:
        if c.name == "judgment" and c.parse_error is None:
            a = c.arguments
            return JudgeResult(
                supported=bool(a.get("supported", False)),
                score=_clamp01(float(a.get("score", 0.0) or 0.0)),
                reason=str(a.get("reason", "")),
            )
    return JudgeResult(False, 0.0, "judge did not return a structured verdict", error=True)


class Verifier:
    """Runs verify_claim over every claim in a finished report (post-loop, mandatory §8)."""

    async def verify_report(
        self, report: Report, store: VectorStore, llm: LLMProvider
    ) -> Report:
        async def _verify_one(claim_idx: int) -> tuple[int, JudgeResult]:
            claim = report.claims[claim_idx]
            cid_to_chunk = {c.id: c.chunk_id for c in report.citations}
            evidence: list[str] = []
            for cid in claim.citations:
                chunk_id = cid_to_chunk.get(cid)
                chunk = store.get_chunk(chunk_id) if chunk_id else None
                if chunk is not None:
                    evidence.append(chunk.text)
            return claim_idx, await judge_claim(llm, claim.text, evidence)

        results = await asyncio.gather(*(_verify_one(i) for i in range(len(report.claims))))
        errors = 0
        for idx, verdict in results:
            claim = report.claims[idx]
            if verdict.error:
                # Judge unavailable for this claim: keep the provisional support, record NO verdict
                # (empty verify_reason ⇒ excluded from verify_pass_rate) so an outage doesn't
                # silently flip a good claim to "unsupported" and tank confidence.
                errors += 1
                continue
            claim.supported = verdict.supported
            claim.verify_score = verdict.score
            claim.verify_reason = verdict.reason
            # Per-claim confidence becomes the grounding score (reproducible, evidence-based).
            claim.confidence = round(verdict.score, 4)
        if errors:
            note = (
                f"verification degraded: {errors}/{len(report.claims)} claim(s) could not be "
                "checked (judge model unavailable); their support is provisional."
            )
            report.limitations = f"{report.limitations}\n{note}".strip() if report.limitations else note
        return report
