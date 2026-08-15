"""Lightweight event stream used to surface agent activity to the UI/CLI.

Every agent emits :class:`AgentEvent`s through a simple callback. The API layer
turns these into Server-Sent Events; the CLI renders them with Rich. Keeping the
contract this small means the agents don't know or care who's listening.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentEvent:
    type: str            # e.g. "agent_start", "thought", "tool_call", "token", "answer"
    agent: str = ""      # which agent emitted it
    text: str = ""       # human-readable payload
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "agent": self.agent, "text": self.text, "data": self.data}


Emit = Callable[[AgentEvent], None]


def noop_emit(_event: AgentEvent) -> None:
    return None
