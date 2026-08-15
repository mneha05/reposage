"""Code-aware chunking.

Naive fixed-size chunking splits functions in half and destroys the signal RAG
depends on. RepoSage instead splits along *structural boundaries* — function,
class, and top-level definitions detected per language — and only falls back to
a sliding window for oversized blocks or unknown file types. Every chunk keeps
its exact line range so answers can cite `path:start-end`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Language-agnostic "this line starts a new top-level construct" heuristics.
# Kept intentionally simple and robust rather than a full parser per language.
_BOUNDARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(async\s+)?def\s+\w+"),            # python func
    re.compile(r"^\s*class\s+\w+"),                      # python/other class
    re.compile(r"^\s*(export\s+)?(default\s+)?(async\s+)?function\s+\w+"),  # js/ts
    re.compile(r"^\s*(export\s+)?(abstract\s+)?class\s+\w+"),               # ts/java
    re.compile(r"^\s*(export\s+)?(const|let|var)\s+\w+\s*=\s*(async\s*)?\("),  # js arrow fn
    re.compile(r"^\s*func\s+"),                          # go
    re.compile(r"^\s*(pub\s+)?(async\s+)?fn\s+\w+"),    # rust
    re.compile(r"^\s*(public|private|protected|static|final|\s)+[\w<>\[\]]+\s+\w+\s*\("),  # java/c#
    re.compile(r"^\s*#{1,6}\s"),                         # markdown heading
    re.compile(r"^\s*(type|interface|enum|struct)\s+\w+"),
)

_SYMBOL_RE = re.compile(
    r"(?:def|class|func|fn|function|interface|type|struct|enum)\s+([A-Za-z_]\w*)"
)


@dataclass(frozen=True)
class Chunk:
    """A retrievable slice of a source file."""

    path: str            # repo-relative path
    start_line: int      # 1-indexed, inclusive
    end_line: int        # 1-indexed, inclusive
    text: str
    symbols: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def header(self) -> str:
        sym = f" ({', '.join(self.symbols)})" if self.symbols else ""
        return f"{self.path}:{self.start_line}-{self.end_line}{sym}"


def _is_boundary(line: str) -> bool:
    return any(p.match(line) for p in _BOUNDARY_PATTERNS)


def _extract_symbols(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_SYMBOL_RE.findall(text)))  # de-dup, keep order


def chunk_file(
    path: str,
    source: str,
    max_lines: int = 120,
    overlap: int = 15,
) -> list[Chunk]:
    """Split ``source`` into structurally coherent chunks.

    We walk the file once, cutting a new chunk when either (a) we reach a
    structural boundary and the current block is already substantial, or (b) the
    block hits ``max_lines``. On a size-forced cut we carry ``overlap`` trailing
    lines into the next chunk so a construct split across the boundary is still
    fully represented in at least one chunk.
    """
    lines = source.splitlines()
    if not lines:
        return []

    min_block = max(10, max_lines // 4)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_start = 1  # 1-indexed line where the current buffer begins

    def emit(end_line: int) -> None:
        text = "\n".join(buf)
        if text.strip():
            chunks.append(
                Chunk(
                    path=path,
                    start_line=buf_start,
                    end_line=end_line,
                    text=text,
                    symbols=_extract_symbols(text),
                )
            )

    for idx, line in enumerate(lines, start=1):
        boundary_cut = buf and _is_boundary(line) and len(buf) >= min_block
        size_cut = len(buf) >= max_lines

        if boundary_cut or size_cut:
            emit(idx - 1)
            if size_cut and overlap > 0:
                # keep the last `overlap` lines as the head of the next chunk
                buf = buf[-overlap:]
                buf_start = idx - len(buf)
            else:
                buf = []
                buf_start = idx
        buf.append(line)

    emit(len(lines))
    return chunks
