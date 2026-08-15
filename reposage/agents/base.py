"""Base class shared by every specialist agent."""

from __future__ import annotations

from ..events import AgentEvent, Emit, noop_emit
from ..llm import LLMClient


class Agent:
    #: Human-readable name, shown in the event stream.
    name: str = "agent"

    def __init__(self, llm: LLMClient, emit: Emit | None = None) -> None:
        self.llm = llm
        self.emit = emit or noop_emit

    def _event(self, type_: str, text: str = "", **data) -> None:
        self.emit(AgentEvent(type=type_, agent=self.name, text=text, data=data))
