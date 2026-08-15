"""RepoSage command-line interface.

reposage ingest <path>      build the index for a repository
reposage ask <path> "..."   ask a question (streamed, with live agent trace)
reposage serve              launch the web UI
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from .config import get_settings
from .events import AgentEvent
from .ingest import ingest_repo
from .orchestrator import RepoSage

app = typer.Typer(add_completion=False, help="Multi-agent codebase intelligence.")
console = Console()


@app.command()
def ingest(path: str = typer.Argument(..., help="Path to the repository to index.")) -> None:
    """Walk, chunk, embed and index a repository."""
    console.print(Panel.fit("[bold cyan]RepoSage[/] · indexing", border_style="cyan"))
    result = ingest_repo(path, progress=lambda m: console.print(f"[dim]{m}[/]"))
    console.print(
        Panel(
            f"[green]Indexed[/] [bold]{result.files_indexed}[/] files → "
            f"[bold]{result.chunks_indexed}[/] chunks with "
            f"[bold]{result.embedder}[/] in {result.elapsed_s:.1f}s",
            border_style="green",
        )
    )


@app.command()
def ask(
    path: str = typer.Argument(..., help="Path to an already-indexed repository."),
    question: str = typer.Argument(..., help="Your question about the codebase."),
) -> None:
    """Ask a question and stream the multi-agent answer."""
    try:
        engine = RepoSage(path)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    console.print(Panel.fit(f"[bold cyan]Q:[/] {question}", border_style="cyan"))
    state = {"answering": False}

    def emit(ev: AgentEvent) -> None:
        if ev.type == "token":
            if not state["answering"]:
                console.print("\n[bold green]Answer:[/]")
                state["answering"] = True
            console.print(ev.text, end="")
        elif ev.type == "plan":
            console.print(f"[yellow]● planner[/] {ev.text}")
        elif ev.type == "retrieved":
            console.print(f"[blue]● retriever[/] {ev.text}")
        elif ev.type == "tool_call":
            console.print(f"[cyan]  → tool[/] {ev.text}")
        elif ev.type == "agent_start" and ev.agent in ("analyst", "critic"):
            console.print(f"[magenta]● {ev.agent}[/] {ev.text}")
        elif ev.type == "critique":
            console.print(
                f"\n\n[bold]Critic:[/] {ev.data.get('verdict')} "
                f"({ev.data.get('confidence')}) — {ev.text}"
            )

    result = engine.answer(question, emit)

    if result.citations:
        console.print("\n[dim]Sources:[/]")
        for c in result.citations:
            console.print(Text("  • " + c, style="dim"))


@app.command()
def stats(path: str = typer.Argument(..., help="Path to an already-indexed repository.")) -> None:
    """Show statistics about a repository's index."""
    from rich.table import Table

    from .stats import index_stats

    try:
        s = index_stats(path)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    console.print(
        Panel.fit(
            f"[bold]{s.repo_root}[/]\n"
            f"[green]{s.files_indexed}[/] files · [green]{s.chunks_indexed}[/] chunks · "
            f"embedder [cyan]{s.embedder}[/] (dim {s.embedding_dim}) · "
            f"avg [cyan]{s.avg_chunk_lines}[/] lines/chunk",
            title="RepoSage index",
            border_style="cyan",
        )
    )

    ext_table = Table(title="By file type", show_edge=False)
    ext_table.add_column("ext", style="cyan")
    ext_table.add_column("chunks", justify="right")
    for ext, n in list(s.by_extension.items())[:12]:
        ext_table.add_row(ext, str(n))
    console.print(ext_table)

    top_table = Table(title="Most-chunked files", show_edge=False)
    top_table.add_column("file", style="dim")
    top_table.add_column("chunks", justify="right")
    for fpath, n in s.top_files:
        top_table.add_row(fpath, str(n))
    console.print(top_table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
) -> None:
    """Launch the RepoSage web UI."""
    import uvicorn

    get_settings()  # load .env early
    console.print(
        Panel.fit(f"[bold cyan]RepoSage[/] web UI → http://{host}:{port}", border_style="cyan")
    )
    uvicorn.run("reposage.api.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
