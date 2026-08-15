"""End-to-end RAG test using the dependency-free hashing embedder (no API key)."""

from reposage.config import Settings
from reposage.ingest import ingest_repo
from reposage.retrieval import Retriever
from reposage.tools import CodeTools


def _write_repo(root):
    (root / "auth.py").write_text(
        "def authenticate(user, password):\n"
        "    '''Verify a user's credentials and return a session token.'''\n"
        "    if check_password(user, password):\n"
        "        return issue_token(user)\n"
        "    raise PermissionError('bad login')\n",
        encoding="utf-8",
    )
    (root / "cache.py").write_text(
        "class LRUCache:\n"
        "    '''A least-recently-used cache with a fixed capacity.'''\n"
        "    def __init__(self, capacity):\n"
        "        self.capacity = capacity\n"
        "        self.store = {}\n",
        encoding="utf-8",
    )


def test_ingest_and_retrieve(tmp_path):
    _write_repo(tmp_path)
    settings = Settings(embeddings="hashing", index_dir=".reposage")

    result = ingest_repo(tmp_path, settings=settings)
    assert result.files_indexed == 2
    assert result.chunks_indexed >= 2

    retriever = Retriever.from_index(tmp_path, settings=settings)
    packed = retriever.retrieve("how does user authentication work", token_budget=2000)
    top_paths = [c.path for c in packed.chunks]
    assert "auth.py" in top_paths


def test_code_tools_are_sandboxed(tmp_path):
    _write_repo(tmp_path)
    settings = Settings(embeddings="hashing")
    ingest_repo(tmp_path, settings=settings)
    retriever = Retriever.from_index(tmp_path, settings=settings)
    tools = CodeTools(tmp_path, retriever, settings)

    # find_symbol locates the definition
    out = tools.execute("find_symbol", {"name": "authenticate"})
    assert "auth.py" in out

    # grep finds usages
    grep = tools.execute("grep", {"pattern": "issue_token"})
    assert "auth.py" in grep

    # path traversal is blocked
    escaped = tools.execute("read_file", {"path": "../../../etc/passwd"})
    assert "escapes repository root" in escaped
