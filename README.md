<div align="center">

<img src="docs/assets/logo.svg" alt="RepoSage" width="110" />

# RepoSage

### Point it at any codebase. Ask anything. Get grounded, cited answers — from a team of AI agents that actually read the code.

**Multi-agent · Retrieval-Augmented Generation · Context-window engineering · Streaming**

[![CI](https://github.com/mneha05/reposage/actions/workflows/ci.yml/badge.svg)](https://github.com/mneha05/reposage/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Built with Claude](https://img.shields.io/badge/LLM-Claude-8A63D2)](https://www.anthropic.com/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-14%20passing-brightgreen)](tests/)

</div>

---

<div align="center">

<img src="docs/assets/demo.svg" alt="RepoSage answering a question with live agent activity" width="820" />

<sub><i>Watch the Planner → Retriever → Analyst → Synthesizer → Critic pipeline work in real time.</i></sub>

</div>

---

## Why RepoSage exists

Every engineer knows the feeling of being dropped into a 200,000-line codebase and asked *"so, how does auth work here?"* — then spending two days grepping to find out.

**RepoSage answers that question in 20 seconds, and shows its work.** It indexes any repository, retrieves the exact code that matters, dispatches a team of specialised agents to investigate it, and streams back an answer where **every claim is tied to a `file:line` you can click**. A final **Critic agent** adversarially checks the answer against the retrieved evidence, so you get a confidence verdict instead of a confident hallucination.

It's a complete, production-shaped system — not a notebook — covering the full modern AI-engineering stack: **RAG, code-aware chunking, a vector store, token-budgeted context windowing, multi-agent orchestration, tool use / function calling, streaming, a FastAPI service, and a polished web UI.**

---

## ✨ Highlights

| | |
|---|---|
| 🧠 **Five specialised agents** | Planner, Retriever, Analyst, Synthesizer, and Critic — each with one job, composed into a pipeline. |
| 🔍 **RAG done right** | Code-*aware* chunking that splits on functions/classes (never mid-symbol), semantic vector search, and multi-query fan-out. |
| 📐 **Context-window engineering** | A token-budgeting packer that dedupes overlapping ranges and greedily fits the highest-signal code into the model's window. |
| 🛠️ **Grounded tool use** | The Analyst gets `search_code`, `grep`, `read_file`, `find_symbol`, and `list_files` — sandboxed to the repo — so it *verifies* instead of guessing. |
| ✅ **Anti-hallucination** | The Critic scores every answer against the evidence and flags unsupported claims with a confidence rating. |
| 📎 **Always cited** | Answers reference exact `path:line` locations. No more "trust me." |
| ⚡ **Streams live** | Server-Sent Events push each agent's thoughts, tool calls, and answer tokens to the UI as they happen. |
| 🪶 **Runs anywhere** | Zero-dependency fallback embedder means it works with **no extra installs and no GPU** — upgrade to neural embeddings with one flag. |
| 🧪 **Actually tested** | 14 passing tests + CI on Python 3.10–3.12, all runnable **without an API key**. |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    Q([Your question]) --> P

    subgraph Agents["🤖 Multi-agent pipeline"]
        direction LR
        P[🧭 Planner<br/>decompose] --> R[🔎 Retriever<br/>RAG + pack]
        R --> A[🕵️ Analyst<br/>tool deep-dive]
        A --> S[✍️ Synthesizer<br/>stream answer]
        S --> C[⚖️ Critic<br/>verify vs. evidence]
    end

    subgraph RAG["📚 Retrieval layer"]
        direction TB
        IDX[(Vector store)]
        EMB[Embedder]
        CTX[Context packer<br/>token budget]
    end

    R <--> RAG
    A -. search_code / grep / read_file .-> RAG
    C --> ANS([✅ Cited, verified answer])

    style Agents fill:#0e131c,stroke:#7c9cff
    style RAG fill:#0e131c,stroke:#56d4b0
```

**The flow, end to end:**

1. **Planner** restates your question and produces a set of diverse retrieval queries + sub-questions.
2. **Retriever** runs every query against the vector store, merges candidates, and the **context packer** fits the best chunks into a fixed token budget — deduping overlapping line ranges along the way.
3. **Analyst** investigates with real tools (`grep`, `read_file`, `find_symbol`…), grounding every finding in exact lines.
4. **Synthesizer** streams the final answer, citing `file:line` as it writes.
5. **Critic** adversarially verifies the draft against the evidence and returns a verdict (`solid` / `minor_issues` / `unsupported`) with a confidence score.

---

## 🚀 Quickstart

### 1. Install

```bash
git clone https://github.com/mneha05/reposage.git
cd reposage
pip install -e .            # add ".[embeddings]" for neural embeddings
cp .env.example .env        # then set ANTHROPIC_API_KEY
```

> **🔑 Getting your API key.** RepoSage needs exactly **one** key — `ANTHROPIC_API_KEY`.
> There are no other keys: embeddings run locally and the vector store is just
> files on disk. To get one: sign up at
> [console.anthropic.com](https://console.anthropic.com) → **add billing / a little
> credit** (a few dollars is plenty; each question costs cents) → **API Keys →
> Create Key** → paste it into `.env`. Keep it secret — `.env` is git-ignored.
> Prefer neural embeddings? `pip install -e ".[embeddings]"` — that's a local model
> download, **not** another key.

### 2. Index a repository

```bash
reposage ingest /path/to/some/project
```

```
╭─ RepoSage · indexing ─╮
│  Scanning …            │
│  Chunked 214 files → 1,883 chunks
│  Embedding with SentenceTransformerEmbedder (dim=384) …
╰─ Indexed 214 files → 1,883 chunks in 6.4s ─╯
```

### 3. Ask — from the terminal…

```bash
reposage ask /path/to/some/project "How does the retry logic handle rate limits?"
```

<div align="center">
<img src="docs/assets/cli.svg" alt="RepoSage CLI streaming an answer" width="720" />
</div>

### …or from the web UI

```bash
reposage serve      # → http://127.0.0.1:8000
```

<div align="center">
<img src="docs/assets/web-ui.svg" alt="RepoSage web UI" width="820" />
</div>

### Or with Docker

```bash
docker build -t reposage .
docker run -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY -p 8000:8000 \
           -v /path/to/repo:/repo reposage
```

---

## 🔬 How it works (the interesting parts)

### Code-aware chunking

Fixed-size chunking cuts functions in half and destroys retrieval quality. RepoSage detects **structural boundaries** (function/class/type definitions across Python, JS/TS, Go, Rust, Java, and more) and splits there, keeping oversized blocks whole via windowed overlap. Every chunk retains its exact `start_line`–`end_line`, which is what makes clickable citations possible.

> `reposage/chunking.py`

### Context-window engineering

Retrieval returns more than fits in the model's window, so the **context packer** greedily selects chunks by relevance under a hard token budget, collapses overlapping line ranges so the model never re-reads the same code, and truncates gracefully rather than dropping oversized-but-relevant chunks.

> `reposage/context.py`

### A dependency-light vector store

Embeddings are L2-normalised and cosine similarity is a single NumPy matrix-vector product — fast to hundreds of thousands of chunks, with **no external vector database to run**. Persisted as one `.npy` + a JSON sidecar.

> `reposage/vectorstore.py`

### Graceful degradation

Prefer `sentence-transformers` for sharp neural embeddings — but if it isn't installed, RepoSage falls back to a **deterministic hashing embedder** so the entire system (and the whole test suite) runs with zero heavy dependencies and no GPU. The retrieval code path is identical either way.

> `reposage/embeddings.py`

### Owning the tool-use loop

The Analyst runs a hand-written agentic loop (rather than a black-box runner) specifically so every tool call can be intercepted and streamed to the UI as it happens — that's how you see `grep("issue_token")` scroll by live.

> `reposage/llm.py` · `reposage/tools.py`

---

## 🧰 Tech stack

| Layer | Choice |
|---|---|
| **LLM** | Claude (Anthropic Messages API) with adaptive thinking + tool use |
| **Retrieval** | Custom NumPy vector store · code-aware chunker · token-budget packer |
| **Embeddings** | `sentence-transformers` (optional) · dependency-free hashing fallback |
| **Backend** | FastAPI + Server-Sent Events streaming |
| **Frontend** | Zero-build vanilla JS/CSS single-page app (no framework, no CDN) |
| **CLI** | Typer + Rich |
| **Quality** | pytest · ruff · GitHub Actions (Py 3.10 / 3.11 / 3.12) |

---

## 🗂️ Project structure

```
reposage/
├── reposage/
│   ├── chunking.py       # code-aware structural chunking
│   ├── embeddings.py     # neural + hashing-fallback embedders
│   ├── vectorstore.py    # NumPy cosine-similarity store + persistence
│   ├── ingest.py         # walk → chunk → embed → index
│   ├── retrieval.py      # semantic search + context packing
│   ├── context.py        # token-budgeted context-window manager
│   ├── llm.py            # Anthropic wrapper: complete / stream / tool loop
│   ├── tools.py          # sandboxed code-inspection tools
│   ├── events.py         # agent event stream contract
│   ├── orchestrator.py   # wires the agents into one pipeline
│   ├── agents/           # planner · analyst · synthesizer · critic
│   ├── api/              # FastAPI server + SSE + web UI
│   └── cli.py            # `reposage ingest | ask | serve`
└── tests/                # 14 tests, no API key required
```

---

## 🧪 Testing

The core RAG stack is fully tested **without needing an API key** — the hashing embedder makes retrieval deterministic and CI-friendly:

```bash
pip install -e ".[dev]"
pytest -q          # 14 passed
ruff check reposage tests
```

Tests cover chunking invariants (contiguous line ranges, symbol extraction, boundary splits), context-packing (budget enforcement, overlap dedup), the vector store (ranking, persistence round-trip), an end-to-end ingest → retrieve, and tool sandboxing (path-traversal is blocked).

---

## 🗺️ Roadmap

- [ ] Incremental re-indexing on file change (watch mode)
- [ ] Cross-encoder re-ranking of retrieved candidates
- [ ] Conversation memory for multi-turn follow-ups
- [ ] Repo-level "explain this PR" mode
- [ ] Pluggable embedding + vector-DB backends (pgvector, FAISS)

---

## 📄 License

MIT — see [LICENSE](LICENSE). Built as a portfolio-grade demonstration of end-to-end AI systems engineering.

<div align="center">
<sub>If this project taught you something or made you smile, a ⭐ is always appreciated.</sub>
</div>
