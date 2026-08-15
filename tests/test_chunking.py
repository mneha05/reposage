from reposage.chunking import chunk_file


def test_empty_file_yields_no_chunks():
    assert chunk_file("empty.py", "") == []


def test_line_ranges_are_contiguous_and_cover_file():
    source = "\n".join(f"line {i}" for i in range(1, 401))
    chunks = chunk_file("big.py", source, max_lines=100, overlap=0)
    assert chunks
    # first chunk starts at line 1, last ends at the final line
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 400
    # no chunk exceeds the configured size
    for c in chunks:
        assert (c.end_line - c.start_line + 1) <= 100


def test_symbols_extracted():
    source = "def hello():\n    pass\n\nclass Widget:\n    pass\n"
    chunks = chunk_file("m.py", source, max_lines=50)
    syms = {s for c in chunks for s in c.symbols}
    assert "hello" in syms and "Widget" in syms


def test_boundary_split_creates_multiple_chunks():
    body = "\n".join("    x = 1" for _ in range(40))
    source = f"def a():\n{body}\ndef b():\n{body}\ndef c():\n{body}\n"
    chunks = chunk_file("multi.py", source, max_lines=45, overlap=0)
    assert len(chunks) >= 2


def test_chunk_id_and_header_format():
    chunks = chunk_file("pkg/mod.py", "def f():\n    return 1\n", max_lines=50)
    c = chunks[0]
    assert c.id == f"pkg/mod.py:{c.start_line}-{c.end_line}"
    assert "pkg/mod.py" in c.header()
