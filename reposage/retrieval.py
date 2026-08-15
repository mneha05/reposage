"""Semantic retrieval over an indexed repository.

Ties the embedder and the vector store together and exposes a single
``retrieve`` entry point that returns packed, budget-aware context.
"""

from __future__ import annotations

from pathlib import Path

from .chunking import Chunk
from .config import Settings, get_settings
from .context import PackedContext, pack_context
from .embeddings import Embedder, build_embedder
from .rerank import mmr_rerank
from .vectorstore import VectorStore


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings or get_settings()

    @classmethod
    def from_index(cls, repo_root: str | Path, settings: Settings | None = None) -> Retriever:
        settings = settings or get_settings()
        index_dir = settings.index_path(repo_root)
        store = VectorStore.load(index_dir)
        embedder = build_embedder(settings.embeddings, settings.embedding_model)
        if embedder.dim != store.dim:
            raise ValueError(
                f"Embedder dim {embedder.dim} != index dim {store.dim}. "
                "Re-ingest the repo after changing the embedding backend."
            )
        return cls(store, embedder, settings)

    def search(self, query: str, top_k: int | None = None) -> list[tuple[Chunk, float]]:
        """Retrieve the most relevant chunks, optionally diversified via MMR."""
        k = top_k or self.settings.top_k
        vec = self.embedder.encode([query])[0]
        if not self.settings.rerank:
            return self.store.search(vec, k)
        # Pull a larger candidate pool, then let MMR pick a diverse top-k.
        pool = self.store.search_with_vectors(vec, max(k, self.settings.rerank_pool))
        return mmr_rerank(vec, pool, k=k, lambda_=self.settings.mmr_lambda)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        token_budget: int | None = None,
    ) -> PackedContext:
        candidates = self.search(query, top_k)
        return pack_context(
            candidates,
            token_budget or self.settings.context_token_budget,
            per_chunk_cap=self.settings.context_token_budget // 3,
        )
