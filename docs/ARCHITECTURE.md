# Architecture

RepoSage is a small, layered system. Each layer has one responsibility and a
narrow interface, so pieces can be swapped (a different embedder, a different
vector store) without touching the rest.

```
            ┌──────────────────────── orchestrator.py ───────────────────────┐
            │  Planner → Retriever → Analyst → Synthesizer → Critic           │
            └───────┬───────────────┬────────────────┬───────────────┬────────┘
                    │               │                │               │
              agents/planner   retrieval.py     tools.py + llm.py   agents/critic
                    │               │                │
                    │        ┌──────┴───────┐        │
                    │     context.py    vectorstore.py
                    │     (token budget) (cosine search)
                    │               │
                    └──────── embeddings.py ──── chunking.py ──── ingest.py
```

## Layers

### 1. Ingestion (`ingest.py`, `chunking.py`, `embeddings.py`, `vectorstore.py`)
Walks a repository, splits each file into **structurally coherent chunks**
(functions/classes, never mid-symbol — `chunking.py`), embeds them
(`embeddings.py`: neural or a hashing fallback), and stores the vectors in a
NumPy-backed cosine-similarity index (`vectorstore.py`). The output is a
persisted index + a manifest.

### 2. Retrieval (`retrieval.py`, `context.py`)
`Retriever` turns a query into a vector and pulls the top-k chunks. `context.py`
is the **context-window manager**: it dedupes overlapping ranges and greedily
packs the highest-scoring chunks into a fixed token budget, so the model always
sees the most relevant code that fits.

### 3. Reasoning (`llm.py`, `tools.py`, `agents/`)
`llm.py` wraps the Anthropic Messages API (completion, streaming, and a
hand-written tool-use loop). `tools.py` exposes sandboxed, read-only code tools
(`search_code`, `grep`, `read_file`, `find_symbol`, `list_files`). The `agents/`
package holds the specialists, each a thin class over `llm.py`.

### 4. Orchestration (`orchestrator.py`, `events.py`)
`orchestrator.py` wires the agents into the pipeline and threads an `emit`
callback (`events.py`) through every stage. That callback is the single seam the
UI and CLI hook into for live streaming.

### 5. Interfaces (`api/`, `cli.py`)
`api/server.py` runs the orchestrator in a worker thread and relays events to the
browser as Server-Sent Events; `cli.py` renders the same events with Rich.

## Key design decisions

| Decision | Why |
|---|---|
| Custom NumPy vector store | No external database to run; cosine search is one matmul. |
| Hashing-embedder fallback | The whole system + test suite runs with no heavy deps and no GPU. |
| Hand-written tool loop | Lets us intercept and stream every tool call to the UI. |
| Events as the only UI seam | CLI and web share one contract; agents don't know who's listening. |
| Line-range-preserving chunks | Enables clickable `path:line` citations end-to-end. |
