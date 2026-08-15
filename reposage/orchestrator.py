"""The orchestrator wires the specialist agents into one pipeline.

    Planner → (multi-query RAG retrieval + context packing) → Analyst (tools)
            → Synthesizer (streamed answer) → Critic (verification)

Every stage streams :class:`AgentEvent`s through the ``emit`` callback so a UI or
CLI can render the agents thinking in real time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .agents import AnalystAgent, CriticAgent, PlannerAgent, SynthesizerAgent
from .agents.critic import Critique
from .config import Settings, get_settings
from .context import PackedContext, pack_context
from .events import AgentEvent, Emit, noop_emit
from .llm import LLMClient
from .retrieval import Retriever
from .tools import CodeTools


@dataclass
class AnswerResult:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    critique: Critique | None = None
    retrieved_tokens: int = 0
    retrieved_budget: int = 0


class RepoSage:
    """High-level entry point: index-backed, multi-agent question answering."""

    def __init__(
        self,
        repo_root: str | Path,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo_root = Path(repo_root).resolve()
        self.retriever = Retriever.from_index(self.repo_root, self.settings)
        self.llm = llm or LLMClient(self.settings)
        self.tools = CodeTools(self.repo_root, self.retriever, self.settings)

    # ----------------------------------------------------------------------
    def answer(self, question: str, emit: Emit | None = None) -> AnswerResult:
        emit = emit or noop_emit
        emit(AgentEvent("run_start", "orchestrator", f"Question: {question}"))

        # 1. Plan -----------------------------------------------------------
        planner = PlannerAgent(self.llm, emit)
        plan = planner.run(question)

        # 2. Multi-query retrieval + context packing ------------------------
        emit(AgentEvent("agent_start", "retriever", "Retrieving relevant code…"))
        packed = self._retrieve(plan.search_queries or [question])
        emit(
            AgentEvent(
                "retrieved",
                "retriever",
                f"Packed {len(packed.chunks)} chunks "
                f"(~{packed.used_tokens}/{packed.budget} tokens, "
                f"{packed.dropped} dropped).",
                data={"citations": packed.citations()},
            )
        )
        retrieved_context = packed.render()

        # 3. Analyst deep-dive with tools (skip for trivial questions) ------
        if plan.needs_deep_dive:
            analyst = AnalystAgent(self.llm, self.tools, emit)
            plan_context = _format_plan(plan)
            findings = analyst.run(question, plan_context, retrieved_context)
        else:
            findings = "(Deep dive skipped — question answerable from retrieval alone.)"

        # 4. Synthesize the streamed answer --------------------------------
        synthesizer = SynthesizerAgent(self.llm, emit)
        # Consuming the generator both streams token events (side effect) and
        # accumulates the full answer text.
        answer = "".join(synthesizer.stream(question, retrieved_context, findings)).strip()

        # 5. Critic verification -------------------------------------------
        critic = CriticAgent(self.llm, emit)
        evidence = f"{retrieved_context}\n\nAnalyst findings:\n{findings}"
        critique = critic.run(question, evidence, answer)

        result = AnswerResult(
            question=question,
            answer=answer,
            citations=packed.citations(),
            critique=critique,
            retrieved_tokens=packed.used_tokens,
            retrieved_budget=packed.budget,
        )
        emit(
            AgentEvent(
                "run_complete",
                "orchestrator",
                critique.note,
                data={
                    "answer": answer,
                    "citations": result.citations,
                    "verdict": critique.verdict,
                    "confidence": critique.confidence,
                },
            )
        )
        return result

    # ----------------------------------------------------------------------
    def _retrieve(self, queries: list[str]) -> PackedContext:
        """Run every planner query, merge candidates, then pack once."""
        merged: dict[str, tuple] = {}
        for q in queries:
            for chunk, score in self.retriever.search(q):
                # keep the best score seen for a given chunk id
                prev = merged.get(chunk.id)
                if prev is None or score > prev[1]:
                    merged[chunk.id] = (chunk, score)
        return pack_context(
            list(merged.values()),
            self.settings.context_token_budget,
            per_chunk_cap=self.settings.context_token_budget // 3,
        )


def _format_plan(plan) -> str:
    lines = [f"Goal: {plan.restated}"]
    if plan.sub_questions:
        lines.append("Sub-questions:")
        lines.extend(f"  - {q}" for q in plan.sub_questions)
    if plan.search_queries:
        lines.append("Search queries: " + "; ".join(plan.search_queries))
    return "\n".join(lines)
