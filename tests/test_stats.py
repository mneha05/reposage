import pytest

from reposage.config import Settings
from reposage.ingest import ingest_repo
from reposage.stats import index_stats


def test_index_stats(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("class C:\n    pass\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# Title\n\nsome text\n", encoding="utf-8")
    settings = Settings(embeddings="hashing")
    ingest_repo(tmp_path, settings=settings)

    s = index_stats(tmp_path, settings=settings)
    assert s.files_indexed == 3
    assert s.chunks_indexed >= 3
    assert ".py" in s.by_extension
    assert ".md" in s.by_extension
    assert s.avg_chunk_lines > 0
    assert s.embedder == "HashingEmbedder"
    # top_files is sorted by chunk count, descending
    counts = [n for _, n in s.top_files]
    assert counts == sorted(counts, reverse=True)


def test_index_stats_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        index_stats(tmp_path, settings=Settings(embeddings="hashing"))
