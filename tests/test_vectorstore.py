import numpy as np

from reposage.chunking import Chunk
from reposage.embeddings import HashingEmbedder
from reposage.vectorstore import VectorStore


def _chunk(path, text):
    return Chunk(path=path, start_line=1, end_line=5, text=text)


def test_hashing_embedder_is_normalized_and_deterministic():
    emb = HashingEmbedder(dim=256)
    a = emb.encode(["def login(user): return authenticate(user)"])
    b = emb.encode(["def login(user): return authenticate(user)"])
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(np.linalg.norm(a[0]), 1.0, atol=1e-5)


def test_search_ranks_semantically_closest():
    emb = HashingEmbedder(dim=512)
    chunks = [
        _chunk("auth.py", "def authenticate(user, password): verify credentials login"),
        _chunk("math.py", "def add(a, b): return a + b sum arithmetic"),
    ]
    vecs = emb.encode([c.text for c in chunks])
    store = VectorStore(dim=emb.dim)
    store.add(chunks, vecs)

    q = emb.encode(["how does user login and authentication work"])[0]
    results = store.search(q, top_k=2)
    assert results[0][0].path == "auth.py"


def test_persistence_roundtrip(tmp_path):
    emb = HashingEmbedder(dim=128)
    chunks = [_chunk("a.py", "hello"), _chunk("b.py", "world")]
    vecs = emb.encode([c.text for c in chunks])
    store = VectorStore(dim=emb.dim)
    store.add(chunks, vecs)
    store.save(tmp_path)

    assert VectorStore.exists(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 2
    q = emb.encode(["hello"])[0]
    assert loaded.search(q, top_k=1)[0][0].path == "a.py"
