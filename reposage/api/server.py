"""FastAPI backend: ingest repos, then stream multi-agent answers over SSE."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from ..config import get_settings
from ..events import AgentEvent
from ..ingest import ingest_repo
from ..orchestrator import RepoSage
from ..vectorstore import VectorStore

app = FastAPI(title="RepoSage", version="0.1.0")

_STATIC = Path(__file__).parent / "static"
_ENGINES: dict[str, RepoSage] = {}
_STATE: dict[str, str | None] = {"last_repo": None}


class IngestRequest(BaseModel):
    repo_path: str


class IngestResponse(BaseModel):
    repo_root: str
    files_indexed: int
    chunks_indexed: int
    embedder: str
    elapsed_s: float


def _engine_for(repo: str) -> RepoSage:
    root = str(Path(repo).resolve())
    if root not in _ENGINES:
        _ENGINES[root] = RepoSage(root)
    return _ENGINES[root]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC / "index.html")


@app.get("/api/status")
def status(repo: str | None = None) -> dict:
    settings = get_settings()
    repo = repo or _STATE["last_repo"]
    if not repo:
        return {"indexed": False, "repo": None}
    index_dir = settings.index_path(repo)
    indexed = VectorStore.exists(index_dir)
    manifest = None
    manifest_path = index_dir / "manifest.json"
    if indexed and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"indexed": indexed, "repo": str(Path(repo).resolve()), "manifest": manifest}


@app.post("/api/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    path = Path(req.repo_path).expanduser()
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"Path not found: {path}")
    result = ingest_repo(path)
    _STATE["last_repo"] = result.repo_root
    _ENGINES.pop(result.repo_root, None)  # force reload with fresh index
    return IngestResponse(**result.__dict__)


@app.get("/api/ask")
async def ask(question: str, repo: str | None = None) -> StreamingResponse:
    repo = repo or _STATE["last_repo"]
    if not repo:
        raise HTTPException(status_code=400, detail="No repository indexed yet.")
    try:
        engine = _engine_for(repo)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()
    _SENTINEL = object()

    def emit(event: AgentEvent) -> None:
        loop.call_soon_threadsafe(events.put_nowait, event.to_dict())

    def worker() -> None:
        try:
            engine.answer(question, emit)
        except Exception as exc:  # noqa: BLE001 — surface engine errors to the client
            loop.call_soon_threadsafe(
                events.put_nowait, {"type": "error", "text": str(exc)}
            )
        finally:
            loop.call_soon_threadsafe(events.put_nowait, _SENTINEL)

    threading.Thread(target=worker, daemon=True).start()

    async def event_stream():
        while True:
            item = await events.get()
            if item is _SENTINEL:
                yield "event: done\ndata: {}\n\n"
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main() -> None:
    import uvicorn

    settings = get_settings()  # noqa: F841 (ensures .env is loaded early)
    uvicorn.run("reposage.api.server:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
