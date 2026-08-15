"""A small, dependency-light vector store.

Backed by a single NumPy matrix of L2-normalized embeddings plus a JSON sidecar
of chunk metadata. Cosine similarity is a single matrix-vector product, which is
more than fast enough for repositories up to hundreds of thousands of chunks and
keeps the project free of an external vector database.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors length mismatch")
        if vectors.shape[0] == 0:
            return
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self._matrix = np.vstack([self._matrix, vectors.astype(np.float32)])
        self._chunks.extend(chunks)

    def _top_idx(self, query_vec: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        q = query_vec.reshape(-1).astype(np.float32)
        scores = self._matrix @ q  # both sides L2-normalized -> cosine
        k = min(top_k, scores.shape[0])
        # argpartition for the top-k, then sort just those.
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return idx, scores

    def search(self, query_vec: np.ndarray, top_k: int = 12) -> list[tuple[Chunk, float]]:
        """Return the ``top_k`` most similar chunks with cosine scores."""
        if len(self._chunks) == 0:
            return []
        idx, scores = self._top_idx(query_vec, top_k)
        return [(self._chunks[i], float(scores[i])) for i in idx]

    def search_with_vectors(
        self, query_vec: np.ndarray, top_k: int = 12
    ) -> list[tuple[Chunk, float, np.ndarray]]:
        """Like :meth:`search`, but also returns each chunk's embedding.

        Used by MMR re-ranking, which needs candidate vectors to measure
        pairwise diversity.
        """
        if len(self._chunks) == 0:
            return []
        idx, scores = self._top_idx(query_vec, top_k)
        return [(self._chunks[i], float(scores[i]), self._matrix[i]) for i in idx]

    # --- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._matrix)
        meta = {
            "dim": self.dim,
            "chunks": [asdict(c) for c in self._chunks],
        }
        (directory / "chunks.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        directory = Path(directory)
        meta = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        store = cls(dim=int(meta["dim"]))
        store._matrix = np.load(directory / "vectors.npy").astype(np.float32)
        store._chunks = [
            Chunk(
                path=c["path"],
                start_line=c["start_line"],
                end_line=c["end_line"],
                text=c["text"],
                symbols=tuple(c.get("symbols", [])),
            )
            for c in meta["chunks"]
        ]
        return store

    @staticmethod
    def exists(directory: str | Path) -> bool:
        directory = Path(directory)
        return (directory / "vectors.npy").exists() and (directory / "chunks.json").exists()
