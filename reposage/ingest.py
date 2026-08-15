"""Repository ingestion: walk → chunk → embed → index.

This is the "R" in RAG. It produces a persisted :class:`VectorStore` plus a
manifest describing what was indexed, so retrieval and the code tools can share a
single source of truth.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, chunk_file
from .config import Settings, get_settings
from .embeddings import Embedder, build_embedder
from .vectorstore import VectorStore

ProgressFn = Callable[[str], None]


@dataclass
class IngestResult:
    repo_root: str
    files_indexed: int
    chunks_indexed: int
    embedder: str
    elapsed_s: float


def _iter_source_files(root: Path, settings: Settings) -> Iterable[Path]:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in settings.ignore_dirs for part in path.parts):
            continue
        if path.suffix.lower() not in settings.code_extensions:
            continue
        try:
            if path.stat().st_size > settings.max_file_bytes:
                continue
        except OSError:
            continue
        yield path


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        try:
            return path.read_text(encoding="latin-1")
        except OSError:
            return None


def ingest_repo(
    repo_root: str | Path,
    settings: Settings | None = None,
    progress: ProgressFn | None = None,
) -> IngestResult:
    settings = settings or get_settings()
    root = Path(repo_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"repo path does not exist: {root}")

    log = progress or (lambda _msg: None)
    started = time.time()

    log(f"Scanning {root} …")
    all_chunks: list[Chunk] = []
    file_count = 0
    for path in _iter_source_files(root, settings):
        source = _read_text(path)
        if source is None:
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        chunks = chunk_file(
            rel, source, settings.chunk_lines, settings.chunk_overlap_lines
        )
        all_chunks.extend(chunks)
        file_count += 1
        if file_count % 50 == 0:
            log(f"  … {file_count} files, {len(all_chunks)} chunks")

    log(f"Chunked {file_count} files into {len(all_chunks)} chunks.")

    embedder: Embedder = build_embedder(settings.embeddings, settings.embedding_model)
    embedder_name = type(embedder).__name__
    log(f"Embedding with {embedder_name} (dim={embedder.dim}) …")

    store = VectorStore(dim=embedder.dim)
    batch = 256
    for i in range(0, len(all_chunks), batch):
        batch_chunks = all_chunks[i : i + batch]
        vecs = embedder.encode([c.text for c in batch_chunks])
        store.add(batch_chunks, vecs)
        log(f"  … embedded {min(i + batch, len(all_chunks))}/{len(all_chunks)}")

    index_dir = settings.index_path(root)
    store.save(index_dir)

    manifest = {
        "repo_root": str(root),
        "files_indexed": file_count,
        "chunks_indexed": len(all_chunks),
        "embedder": embedder_name,
        "embedding_dim": embedder.dim,
        "created_at": time.time(),
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    elapsed = time.time() - started
    log(f"Index ready in {elapsed:.1f}s → {index_dir}")
    return IngestResult(
        repo_root=str(root),
        files_indexed=file_count,
        chunks_indexed=len(all_chunks),
        embedder=embedder_name,
        elapsed_s=elapsed,
    )


def load_index(repo_root: str | Path, settings: Settings | None = None) -> VectorStore:
    settings = settings or get_settings()
    index_dir = settings.index_path(repo_root)
    if not VectorStore.exists(index_dir):
        raise FileNotFoundError(
            f"No index found at {index_dir}. Run `reposage ingest {repo_root}` first."
        )
    return VectorStore.load(index_dir)
