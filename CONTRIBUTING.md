# Contributing to RepoSage

Thanks for your interest! This project is small, well-tested, and easy to hack on.

## Development setup

```bash
git clone https://github.com/mneha05/reposage.git
cd reposage
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install        # optional but recommended
```

## Before you open a PR

Run the same checks CI runs — all of them work **without an API key** (the test
suite uses the dependency-free hashing embedder):

```bash
ruff check reposage tests        # lint
ruff format --check reposage tests   # formatting
pytest -q                        # tests
```

## Guidelines

- **Keep the dependency-light path working.** Anything in the core RAG pipeline
  (chunking, embeddings, vector store, retrieval, context packing) must run and
  be testable without network access or the optional `sentence-transformers`
  dependency.
- **One logical change per PR.** Small, reviewable diffs get merged faster.
- **Add a test** for new behaviour where it's reasonable to do so.
- **Match the house style** — type hints, docstrings that explain *why*, and the
  existing module layout (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

## Good first issues

- A new language boundary pattern in `chunking.py`.
- An additional code tool for the analyst (e.g. `find_references`).
- A new vector-store backend behind the existing `VectorStore` interface.

## License

By contributing, you agree that your contributions are licensed under the
project's [MIT License](LICENSE).
