"""Maximal Marginal Relevance (MMR) re-ranking.

Pure top-k cosine retrieval often returns several near-duplicate chunks (the same
function matched from overlapping windows, or three files that say almost the same
thing). MMR re-orders candidates to balance **relevance to the query** against
**diversity from what's already selected**, so the packed context covers more of
the answer instead of repeating one point.

    score(c) = λ · sim(c, query) − (1 − λ) · max_{s ∈ selected} sim(c, s)

λ = 1.0 reduces to plain relevance ranking; lower λ favours diversity.
"""

from __future__ import annotations

import numpy as np

from .chunking import Chunk


def mmr_rerank(
    query_vec: np.ndarray,
    items: list[tuple[Chunk, float, np.ndarray]],
    k: int,
    lambda_: float = 0.7,
) -> list[tuple[Chunk, float]]:
    """Re-rank ``items`` (chunk, relevance, embedding) by MMR; return top ``k``.

    Embeddings are assumed L2-normalized, so cosine similarity is a dot product.
    """
    if not items:
        return []
    k = min(k, len(items))

    candidates = list(items)
    selected: list[tuple[Chunk, float, np.ndarray]] = []

    # Precompute relevance (already cosine to the query) as the initial score.
    while candidates and len(selected) < k:
        best_idx = 0
        best_score = -np.inf
        for i, (_chunk, rel, vec) in enumerate(candidates):
            if selected:
                diversity = max(float(vec @ s_vec) for _, _, s_vec in selected)
            else:
                diversity = 0.0
            score = lambda_ * rel - (1.0 - lambda_) * diversity
            if score > best_score:
                best_score = score
                best_idx = i
        selected.append(candidates.pop(best_idx))

    return [(chunk, rel) for chunk, rel, _vec in selected]
