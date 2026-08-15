"""Synthesizer agent — writes the final, streamed answer from the evidence."""

from __future__ import annotations

from collections.abc import Iterator

from .base import Agent

_SYSTEM = """You are the Synthesizer in a multi-agent code-research system.
Write the final answer for a developer, using ONLY the evidence provided
(retrieved context + the analyst's findings). Requirements:

- Lead with a direct, high-signal answer to the question.
- Cite specific code locations inline as `path:line` where relevant.
- Use short paragraphs and code fences for snippets when it helps.
- If the evidence is insufficient or contradictory, say so honestly.
- Do not invent files, functions, or behavior that isn't in the evidence.
Be clear and concise — a senior engineer's explanation, not a wall of text.
"""


class SynthesizerAgent(Agent):
    name = "synthesizer"

    def stream(
        self,
        question: str,
        retrieved_context: str,
        findings: str,
    ) -> Iterator[str]:
        self._event("agent_start", "Writing the answer…")
        user = (
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{retrieved_context}\n\n"
            f"Analyst findings:\n{findings}\n\n"
            "Write the final answer now."
        )
        for delta in self.llm.stream(_SYSTEM, user, max_tokens=6000):
            self._event("token", delta)
            yield delta
