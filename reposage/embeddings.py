"""Pluggable text embedding backends.

RepoSage prefers `sentence-transformers` for high-quality local embeddings, but
falls back to a dependency-free hashing embedder so the whole system runs with
zero extra installs. Both implement the same tiny :class:`Embedder` protocol.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) L2-normalized float32 matrix."""


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


class HashingEmbedder:
    """A deterministic, dependency-free embedder.

    It hashes tokens (and 3-grams of characters) into a fixed-size vector using
    the hashing trick, then L2-normalizes. It is not as sharp as a neural model,
    but it captures meaningful lexical overlap — plenty for a demo that must run
    anywhere, and it keeps the vector-store / retrieval code path identical.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _hash(self, token: str) -> int:
        h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(h, "little") % self.dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            lowered = text.lower()
            for tok in _TOKEN_RE.findall(lowered):
                out[i, self._hash(tok)] += 1.0
                # character 3-grams give a little sub-word signal
                for j in range(len(tok) - 2):
                    out[i, self._hash("##" + tok[j : j + 3])] += 0.5
        return _l2_normalize(out)


class SentenceTransformerEmbedder:
    """Wraps a `sentence-transformers` model (optional dependency)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


def build_embedder(kind: str = "auto", model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    """Factory that respects the configured backend and degrades gracefully."""
    if kind in ("auto", "sentence-transformers"):
        try:
            return SentenceTransformerEmbedder(model_name)
        except Exception:
            if kind == "sentence-transformers":
                raise
            # fall through to hashing on "auto"
    return HashingEmbedder()
