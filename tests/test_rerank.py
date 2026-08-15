import numpy as np

from reposage.chunking import Chunk
from reposage.rerank import mmr_rerank


def _unit(vec):
    v = np.array(vec, dtype=np.float32)
    return v / np.linalg.norm(v)


def _chunk(path):
    return Chunk(path=path, start_line=1, end_line=5, text=path)


def test_mmr_empty():
    assert mmr_rerank(_unit([1, 0, 0]), [], k=3) == []


def test_mmr_prefers_relevance_first():
    query = _unit([1, 0, 0])
    items = [
        (_chunk("far.py"), 0.1, _unit([0, 1, 0])),
        (_chunk("near.py"), 0.95, _unit([1, 0.1, 0])),
    ]
    out = mmr_rerank(query, items, k=1, lambda_=0.7)
    assert out[0][0].path == "near.py"


def test_mmr_diversifies_over_near_duplicates():
    query = _unit([1, 0, 0])
    # two near-identical high-relevance chunks + one different-but-relevant chunk
    items = [
        (_chunk("dup1.py"), 0.9, _unit([1, 0.05, 0])),
        (_chunk("dup2.py"), 0.89, _unit([1, 0.06, 0])),
        (_chunk("other.py"), 0.6, _unit([0.7, 0.7, 0])),
    ]
    # strong diversity preference should surface the different chunk over the duplicate
    out = mmr_rerank(query, items, k=2, lambda_=0.3)
    picked = [c.path for c, _ in out]
    assert picked[0] == "dup1.py"
    assert "other.py" in picked  # diversity beat the near-duplicate for slot 2


def test_mmr_respects_k():
    query = _unit([1, 0, 0])
    items = [(_chunk(f"{i}.py"), 0.5, _unit([1, i * 0.1, 0])) for i in range(5)]
    assert len(mmr_rerank(query, items, k=3)) == 3
