from reposage.chunking import Chunk
from reposage.context import estimate_tokens, pack_context


def _chunk(path, start, end, text):
    return Chunk(path=path, start_line=start, end_line=end, text=text)


def test_estimate_tokens_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 360) > estimate_tokens("a" * 36)


def test_pack_respects_budget_and_orders_by_score():
    cands = [
        (_chunk("a.py", 1, 10, "x" * 360), 0.9),   # ~100 tokens
        (_chunk("b.py", 1, 10, "y" * 360), 0.5),
        (_chunk("c.py", 1, 10, "z" * 360), 0.1),
    ]
    packed = pack_context(cands, token_budget=150)
    # only the highest-scoring chunk fits in a 150-token budget
    assert [c.path for c in packed.chunks] == ["a.py"]
    assert packed.used_tokens <= 150
    assert packed.dropped == 2


def test_overlapping_ranges_collapsed():
    cands = [
        (_chunk("a.py", 1, 20, "hello world " * 5), 0.9),
        (_chunk("a.py", 10, 30, "hello world " * 5), 0.8),  # overlaps the first
        (_chunk("b.py", 1, 20, "other " * 10), 0.7),
    ]
    packed = pack_context(cands, token_budget=10_000)
    paths = [c.path for c in packed.chunks]
    assert paths.count("a.py") == 1  # overlap dropped
    assert "b.py" in paths


def test_render_includes_citations():
    cands = [(_chunk("a.py", 1, 5, "def f(): pass"), 0.9)]
    packed = pack_context(cands, token_budget=1000)
    rendered = packed.render()
    assert "a.py:1-5" in rendered
    assert packed.citations() == ["a.py:1-5"]
