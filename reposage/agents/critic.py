"""Critic agent — adversarially verifies the draft answer against the evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .base import Agent

_SYSTEM = """You are the Critic in a multi-agent code-research system.
You receive a question, the evidence used, and a draft answer. Your job is to
catch claims that are NOT supported by the evidence, and factual/logical errors.

Return ONLY a JSON object:
{
  "verdict": "solid" | "minor_issues" | "unsupported",
  "confidence": 0.0-1.0,
  "issues": ["specific problems, each naming the unsupported/incorrect claim"],
  "note": "one-sentence summary for the user"
}

Be strict but fair: flag hallucinated file paths, invented behavior, and
overconfident claims. If the answer is well-grounded, say so.
"""


@dataclass
class Critique:
    verdict: str
    confidence: float
    issues: list[str]
    note: str


class CriticAgent(Agent):
    name = "critic"

    def run(self, question: str, evidence: str, draft: str) -> Critique:
        self._event("agent_start", "Verifying the answer against the evidence…")
        user = (
            f"Question:\n{question}\n\nEvidence:\n{evidence}\n\n"
            f"Draft answer:\n{draft}\n\nCritique it."
        )
        raw = self.llm.complete(_SYSTEM, user, max_tokens=1200, effort="medium")
        critique = _parse(raw)
        self._event(
            "critique",
            critique.note,
            verdict=critique.verdict,
            confidence=critique.confidence,
            issues=critique.issues,
        )
        return critique


def _parse(raw: str) -> Critique:
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    try:
        obj = json.loads(text)
        return Critique(
            verdict=str(obj.get("verdict", "minor_issues")),
            confidence=float(obj.get("confidence", 0.6)),
            issues=[str(i) for i in obj.get("issues", [])],
            note=str(obj.get("note", "")),
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        return Critique(
            verdict="minor_issues",
            confidence=0.5,
            issues=[],
            note="Critic response could not be parsed; treat answer with mild caution.",
        )
