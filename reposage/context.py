"""Context-window management.

Retrieval hands us more candidate chunks than we can afford to put in front of
the model. This module is the budgeting layer: it deduplicates overlapping
ranges, greedily packs the highest-scoring chunks into a fixed token budget, and
renders them into a compact, citation-friendly context block.

Token accounting uses a fast character heuristic by default (≈4 chars/token) so
we never pay for a `count_tokens` round-trip per chunk. The heuristic can be
swapped for the exact API counter where precision matters.
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk


def estimate_tokens(text: str) -> int:
    """Cheap, model-agnostic token estimate (~4 chars/token, code-adjusted)."""
    if not text:
        return 0
    # code has more short tokens than prose, so nudge the divisor down a touch
    return max(1, int(len(text) / 3.6))


@dataclass
class PackedContext:
    chunks: list[Chunk]
    scores: list[float]
    used_tokens: int
    budget: int
    dropped: int  # candidates that didn't fit

    def render(self) -> str:
        """Render packed chunks as a numbered, citeable context block."""
        blocks = []
        for i, (chunk, score) in enumerate(
            zip(self.chunks, self.scores, strict=False), start=1
        ):
            blocks.append(
                f"[{i}] {chunk.header()}  (relevance {score:.2f})\n"
                f"```\n{chunk.text}\n```"
            )
        return "\n\n".join(blocks)

    def citations(self) -> list[str]:
        return [c.header() for c in self.chunks]


def _overlaps(a: Chunk, b: Chunk) -> bool:
    return (
        a.path == b.path
        and a.start_line <= b.end_line
        and b.start_line <= a.end_line
    )


def pack_context(
    candidates: list[tuple[Chunk, float]],
    token_budget: int,
    per_chunk_cap: int | None = None,
) -> PackedContext:
    """Greedily select chunks by descending score within ``token_budget``.

    Overlapping ranges from the same file are collapsed to the higher-scoring
    one so the model never sees the same lines twice.
    """
    ordered = sorted(candidates, key=lambda cs: cs[1], reverse=True)
    chosen: list[Chunk] = []
    scores: list[float] = []
    used = 0
    dropped = 0

    for chunk, score in ordered:
        if any(_overlaps(chunk, c) for c in chosen):
            continue
        cost = estimate_tokens(chunk.text)
        if per_chunk_cap and cost > per_chunk_cap:
            # keep the head of an oversized chunk rather than dropping it whole
            approx_chars = int(per_chunk_cap * 3.6)
            chunk = Chunk(
                path=chunk.path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                text=chunk.text[:approx_chars] + "\n… (truncated)",
                symbols=chunk.symbols,
            )
            cost = estimate_tokens(chunk.text)
        if used + cost > token_budget:
            dropped += 1
            continue
        chosen.append(chunk)
        scores.append(score)
        used += cost

    return PackedContext(
        chunks=chosen,
        scores=scores,
        used_tokens=used,
        budget=token_budget,
        dropped=dropped,
    )
