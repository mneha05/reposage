"""Analyst agent — investigates the codebase with tools to gather evidence."""

from __future__ import annotations

from typing import Any

from ..tools import TOOL_SCHEMAS, CodeTools
from .base import Agent

_SYSTEM = """You are the Code Analyst in a multi-agent research system.
Your job is to investigate a codebase and produce a rigorous, evidence-backed
findings note that a writer will turn into the final answer.

You have tools: search_code, grep, read_file, list_files, find_symbol.
- Start broad (search_code), then confirm specifics with grep/read_file.
- ALWAYS ground claims in exact file:line locations you actually read.
- If retrieval is thin, dig deeper with grep and read_file before concluding.
- Do not speculate about code you have not inspected.

Produce a concise findings note:
- Bullet points, each ending with the supporting `path:line` reference.
- Note important control flow, data structures, and gotchas.
- If something can't be determined from the code, say so explicitly.
"""


class AnalystAgent(Agent):
    name = "analyst"

    def __init__(self, llm, tools: CodeTools, emit=None) -> None:
        super().__init__(llm, emit)
        self.tools = tools

    def run(self, question: str, plan_context: str, seed_context: str) -> str:
        self._event("agent_start", "Investigating the codebase with tools…")

        user = (
            f"Question: {question}\n\n"
            f"Investigation plan:\n{plan_context}\n\n"
            f"Initial retrieved context (verify before trusting):\n{seed_context}\n\n"
            "Investigate and produce your findings note."
        )

        def on_tool(name: str, args: dict[str, Any]) -> None:
            self._event("tool_call", _summarize_tool(name, args), tool=name, args=args)

        findings = self.llm.run_tools(
            system=_SYSTEM,
            user=user,
            tools=TOOL_SCHEMAS,
            execute=self.tools.execute,
            max_tokens=4000,
            max_iterations=8,
            on_tool=on_tool,
        )
        self._event("findings", "Analyst finished gathering evidence.", findings=findings)
        return findings


def _summarize_tool(name: str, args: dict[str, Any]) -> str:
    if name == "search_code":
        return f"search_code({args.get('query', '')!r})"
    if name == "grep":
        return f"grep({args.get('pattern', '')!r})"
    if name == "read_file":
        rng = ""
        if args.get("start_line"):
            rng = f":{args.get('start_line')}-{args.get('end_line', '')}"
        return f"read_file({args.get('path', '')}{rng})"
    if name == "find_symbol":
        return f"find_symbol({args.get('name', '')!r})"
    if name == "list_files":
        return f"list_files({args.get('subdir', '')!r})"
    return name
