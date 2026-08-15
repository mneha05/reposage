"""Compute human-readable statistics about a built index.

Powers `reposage stats <repo>`: a quick health-check that answers "what did I
actually index?" without re-running ingestion.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, get_settings
from .vectorstore import VectorStore


@dataclass
class IndexStats:
    repo_root: str
    files_indexed: int
    chunks_indexed: int
    embedder: str
    embedding_dim: int
    avg_chunk_lines: float
    by_extension: dict[str, int] = field(default_factory=dict)
    top_files: list[tuple[str, int]] = field(default_factory=list)


def index_stats(repo_root: str | Path, settings: Settings | None = None) -> IndexStats:
    settings = settings or get_settings()
    index_dir = settings.index_path(repo_root)
    if not VectorStore.exists(index_dir):
        raise FileNotFoundError(
            f"No index found at {index_dir}. Run `reposage ingest {repo_root}` first."
        )

    meta = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    chunks = meta["chunks"]

    manifest = {}
    manifest_path = index_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    per_file: Counter[str] = Counter()
    per_ext: Counter[str] = Counter()
    total_lines = 0
    for c in chunks:
        path = c["path"]
        per_file[path] += 1
        ext = Path(path).suffix.lower() or "(none)"
        per_ext[ext] += 1
        total_lines += max(1, c["end_line"] - c["start_line"] + 1)

    return IndexStats(
        repo_root=str(Path(repo_root).resolve()),
        files_indexed=manifest.get("files_indexed", len(per_file)),
        chunks_indexed=len(chunks),
        embedder=manifest.get("embedder", "unknown"),
        embedding_dim=int(meta.get("dim", manifest.get("embedding_dim", 0))),
        avg_chunk_lines=round(total_lines / len(chunks), 1) if chunks else 0.0,
        by_extension=dict(per_ext.most_common()),
        top_files=per_file.most_common(10),
    )
