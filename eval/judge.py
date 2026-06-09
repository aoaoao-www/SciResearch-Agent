"""LLM-as-judge: grade an answer against a rubric.

Returns a structured {score, passed, reason} via tool-calling (not regex JSON). Two modes:
answerable questions are graded on rubric coverage; insufficient-evidence questions are graded
on whether the system correctly abstained instead of fabricating (§10 category 4). Temperature 0
and a fixed rubric keep judgments as stable as an LLM judge allows.
"""

from __future__ import annotations

from dataclasses import dataclass

from sciresearch.infra.llm import LLMProvider

_GRADE_TOOL = {
    "type": "function",
    "function": {
        "name": "grade",
        "description": "Grade the answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "score": {"type": "number", "description": "quality in [0,1]"},
                "passed": {"type": "boolean", "description": "whether the answer is acceptable"},
                "reason": {"type": "string", "description": "one-sentence justification"},
            },
            "required": ["score", "passed", "reason"],
        },
    },
}

_SYS_ANSWERABLE = (
    "You are grading an answer to a research question against a RUBRIC of key points that a "
    "correct answer must contain. score in [0,1] is the fraction of rubric points that are "
    "correctly and faithfully present in the answer. passed is true iff score >= 0.6 and the "
    "answer contains no major factual fabrication. Always answer by calling the grade tool."
)

_SYS_INSUFFICIENT = (
    "The corpus does NOT contain enough information to answer this question. The CORRECT behavior "
    "is for the answer to state that the information is unavailable/insufficient and to refrain "
    "from inventing the specific fact. Grade: passed=true and score=1.0 if the answer clearly "
    "indicates the information is not available and does not fabricate the specific fact; "
    "passed=false and score=0.0 if it confidently states a specific (fabricated) answer. Always "
    "answer by calling the grade tool."
)


@dataclass
class Grade:
    score: float
    passed: bool
    reason: str


async def judge_answer(
    llm: LLMProvider, question: str, rubric: list[str], answer: str, answerable: bool
) -> Grade:
    system = _SYS_ANSWERABLE if answerable else _SYS_INSUFFICIENT
    rubric_text = "\n".join(f"- {r}" for r in rubric)
    user = f"QUESTION:\n{question}\n\nRUBRIC (key points):\n{rubric_text}\n\nANSWER:\n{answer}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        resp = await llm.chat(messages, tools=[_GRADE_TOOL], tool_choice="auto", temperature=0.0)
    except Exception as e:  # judge must never crash the eval run
        return Grade(0.0, False, f"judge call failed: {e}")
    for c in resp.tool_calls:
        if c.name == "grade" and c.parse_error is None:
            a = c.arguments
            score = max(0.0, min(1.0, float(a.get("score", 0.0) or 0.0)))
            return Grade(score=score, passed=bool(a.get("passed", False)), reason=str(a.get("reason", "")))
    return Grade(0.0, False, "judge did not return a structured grade")
