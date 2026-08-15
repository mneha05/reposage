"""Planner agent — decomposes a question into an investigation plan."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .base import Agent

_SYSTEM = """You are the Planner in a multi-agent code-research system.
Given a user's question about a codebase, produce a short investigation plan.

Return ONLY a JSON object with this shape:
{
  "restated": "one-sentence restatement of what the user wants to know",
  "search_queries": ["3-6 focused retrieval queries that will surface relevant code"],
  "sub_questions": ["2-4 concrete sub-questions the analyst should resolve"],
  "needs_deep_dive": true
}

Guidance:
- search_queries should be diverse (concepts, likely symbol names, file areas).
- Set needs_deep_dive=false only for trivial questions answerable from a single retrieval.
- Do not include any prose outside the JSON.
"""


@dataclass
class Plan:
    restated: str
    search_queries: list[str] = field(default_factory=list)
    sub_questions: list[str] = field(default_factory=list)
    needs_deep_dive: bool = True


class PlannerAgent(Agent):
    name = "planner"

    def run(self, question: str) -> Plan:
        self._event("agent_start", "Decomposing the question into a plan…")
        raw = self.llm.complete(_SYSTEM, question, max_tokens=1200, effort="medium")
        plan = _parse_plan(raw, fallback_query=question)
        self._event(
            "plan",
            plan.restated,
            search_queries=plan.search_queries,
            sub_questions=plan.sub_questions,
            needs_deep_dive=plan.needs_deep_dive,
        )
        return plan


def _parse_plan(raw: str, fallback_query: str) -> Plan:
    text = raw.strip()
    # tolerate ```json fences
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") : text.rfind("}") + 1]
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            text = text[start : end + 1]
    try:
        obj = json.loads(text)
        return Plan(
            restated=str(obj.get("restated", fallback_query)),
            search_queries=[str(q) for q in obj.get("search_queries", [])][:6]
            or [fallback_query],
            sub_questions=[str(q) for q in obj.get("sub_questions", [])][:4],
            needs_deep_dive=bool(obj.get("needs_deep_dive", True)),
        )
    except (json.JSONDecodeError, TypeError):
        # Robust fallback: still usable without the LLM producing valid JSON.
        return Plan(restated=fallback_query, search_queries=[fallback_query])
