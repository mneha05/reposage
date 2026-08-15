"""Code-inspection tools exposed to the analyst agent via Claude tool use.

These give the model direct, grounded access to the repository so it can verify
what retrieval surfaced — read exact lines, grep for call sites, locate a symbol
definition — instead of hallucinating. Every tool is read-only and sandboxed to
the repo root.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .retrieval import Retriever

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_code",
        "description": (
            "Semantic search over the codebase. Returns the most relevant code "
            "chunks with their file:line locations. Use for conceptual questions "
            "like 'where is auth handled' or 'how does caching work'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language query."},
                "top_k": {"type": "integer", "description": "How many chunks (default 6)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "grep",
        "description": (
            "Regex search across all indexed source files. Use for exact strings, "
            "symbol usages, or call sites, e.g. the pattern 'def login' or 'API_KEY'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Python regular expression."},
                "max_results": {"type": "integer", "description": "Cap on matches (default 30)."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file (or a line range) by its repo-relative path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repo-relative path."},
                "start_line": {"type": "integer", "description": "1-indexed start (optional)."},
                "end_line": {"type": "integer", "description": "1-indexed end (optional)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_files",
        "description": "List source files, optionally under a subdirectory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "subdir": {"type": "string", "description": "Repo-relative subdir (optional)."},
            },
        },
    },
    {
        "name": "find_symbol",
        "description": "Find where a function/class/type named `name` is defined.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Symbol name."}},
            "required": ["name"],
        },
    },
]


class CodeTools:
    """Executes tool calls against the repository."""

    def __init__(
        self,
        repo_root: str | Path,
        retriever: Retriever,
        settings: Settings | None = None,
    ) -> None:
        self.root = Path(repo_root).resolve()
        self.retriever = retriever
        self.settings = settings or get_settings()

    # --- dispatch ----------------------------------------------------------
    def execute(self, name: str, args: dict[str, Any]) -> str:
        handler = {
            "search_code": self._search_code,
            "grep": self._grep,
            "read_file": self._read_file,
            "list_files": self._list_files,
            "find_symbol": self._find_symbol,
        }.get(name)
        if handler is None:
            return f"Unknown tool: {name}"
        return handler(args)

    # --- safety ------------------------------------------------------------
    def _safe_path(self, rel: str) -> Path:
        candidate = (self.root / rel).resolve()
        if not str(candidate).startswith(str(self.root)):
            raise ValueError("path escapes repository root")
        return candidate

    def _iter_indexed_files(self):
        for path in self.root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in self.settings.ignore_dirs for part in path.parts):
                continue
            if path.suffix.lower() not in self.settings.code_extensions:
                continue
            yield path

    # --- tools -------------------------------------------------------------
    def _search_code(self, args: dict[str, Any]) -> str:
        query = str(args.get("query", "")).strip()
        top_k = int(args.get("top_k", 6))
        if not query:
            return "search_code requires a non-empty query."
        results = self.retriever.search(query, top_k)
        if not results:
            return "No results."
        out = []
        for chunk, score in results:
            snippet = "\n".join(chunk.text.splitlines()[:25])
            out.append(f"### {chunk.header()}  (relevance {score:.2f})\n{snippet}")
        return "\n\n".join(out)

    def _grep(self, args: dict[str, Any]) -> str:
        pattern = str(args.get("pattern", ""))
        max_results = int(args.get("max_results", 30))
        if not pattern:
            return "grep requires a pattern."
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"Invalid regex: {exc}"
        hits: list[str] = []
        for path in self._iter_indexed_files():
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            rel = str(path.relative_to(self.root)).replace("\\", "/")
            for lineno, line in enumerate(lines, start=1):
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                    if len(hits) >= max_results:
                        return "\n".join(hits) + "\n… (truncated)"
        return "\n".join(hits) if hits else "No matches."

    def _read_file(self, args: dict[str, Any]) -> str:
        rel = str(args.get("path", ""))
        try:
            path = self._safe_path(rel)
        except ValueError as exc:
            return str(exc)
        if not path.is_file():
            return f"Not a file: {rel}"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError) as exc:
            return f"Could not read {rel}: {exc}"
        start = int(args.get("start_line", 1))
        end = int(args.get("end_line", len(lines)))
        start = max(1, start)
        end = min(len(lines), end)
        numbered = [f"{i:>5} | {lines[i - 1]}" for i in range(start, end + 1)]
        return f"{rel} (lines {start}-{end}):\n" + "\n".join(numbered)

    def _list_files(self, args: dict[str, Any]) -> str:
        subdir = str(args.get("subdir", "")).strip("/")
        base = self.root / subdir if subdir else self.root
        rels = []
        for path in self._iter_indexed_files():
            try:
                path.relative_to(base)
            except ValueError:
                continue
            rels.append(str(path.relative_to(self.root)).replace("\\", "/"))
        rels.sort()
        return "\n".join(rels[:400]) if rels else "No files."

    def _find_symbol(self, args: dict[str, Any]) -> str:
        name = str(args.get("name", "")).strip()
        if not name:
            return "find_symbol requires a name."
        rx = re.compile(
            r"\b(def|class|func|fn|function|interface|type|struct|enum)\s+"
            + re.escape(name)
            + r"\b"
        )
        hits = []
        for path in self._iter_indexed_files():
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            rel = str(path.relative_to(self.root)).replace("\\", "/")
            for lineno, line in enumerate(lines, start=1):
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:200]}")
        return "\n".join(hits) if hits else f"No definition found for '{name}'."
