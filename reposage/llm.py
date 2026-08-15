"""Thin wrapper over the Anthropic Messages API.

Centralizes model selection, adaptive thinking, effort, and the tool-use loop so
the agents stay declarative. Uses streaming for the user-facing synthesis pass
(so the UI shows tokens live) and a compact non-streaming tool loop for the
agents that call code tools.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import anthropic

from .config import Settings, get_settings

ToolExecutor = Callable[[str, dict[str, Any]], str]


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        # The SDK reads ANTHROPIC_API_KEY from the environment; we also pass it
        # explicitly when provided via our settings object.
        kwargs: dict[str, Any] = {}
        if self.settings.anthropic_api_key:
            kwargs["api_key"] = self.settings.anthropic_api_key
        self._client = anthropic.Anthropic(**kwargs)

    # --- simple completion -------------------------------------------------
    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 4000,
        effort: str | None = None,
    ) -> str:
        """One-shot, non-streaming completion. Returns concatenated text."""
        resp = self._client.messages.create(
            model=self.settings.model,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": effort or self.settings.effort},
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return _text_of(resp)

    # --- streaming completion ---------------------------------------------
    def stream(
        self,
        system: str,
        user: str,
        max_tokens: int = 8000,
        effort: str | None = None,
    ) -> Iterator[str]:
        """Yield text deltas as the model produces them."""
        with self._client.messages.stream(
            model=self.settings.model,
            max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": effort or self.settings.effort},
            system=system,
            messages=[{"role": "user", "content": user}],
        ) as stream:
            yield from stream.text_stream

    # --- tool-use loop -----------------------------------------------------
    def run_tools(
        self,
        system: str,
        user: str,
        tools: list[dict[str, Any]],
        execute: ToolExecutor,
        max_tokens: int = 4000,
        max_iterations: int = 8,
        on_tool: Callable[[str, dict[str, Any]], None] | None = None,
        effort: str | None = None,
    ) -> str:
        """Manual agentic loop: let the model call code tools until it answers.

        We own the loop (rather than the SDK tool runner) so callers can observe
        each tool call and surface it as an event.
        """
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]

        for _ in range(max_iterations):
            resp = self._client.messages.create(
                model=self.settings.model,
                max_tokens=max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": effort or self.settings.effort},
                system=system,
                tools=tools,
                messages=messages,
            )

            if resp.stop_reason != "tool_use":
                return _text_of(resp)

            messages.append({"role": "assistant", "content": resp.content})
            tool_results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                if on_tool:
                    on_tool(block.name, dict(block.input))
                try:
                    result = execute(block.name, dict(block.input))
                    is_error = False
                except Exception as exc:  # noqa: BLE001 — surface tool errors to the model
                    result = f"Tool error: {exc}"
                    is_error = True
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                        "is_error": is_error,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        # Ran out of iterations — ask for a final answer with tools disabled.
        final = self._client.messages.create(
            model=self.settings.model,
            max_tokens=max_tokens,
            system=system + "\n\nYou have used all tool calls. Answer now.",
            messages=messages,
        )
        return _text_of(final)


def _text_of(resp: Any) -> str:
    """Concatenate the text blocks of a Messages API response."""
    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    return "".join(parts).strip()
