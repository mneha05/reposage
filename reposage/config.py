"""Central configuration, loaded from environment / .env with sane defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for RepoSage.

    Values are read from environment variables (prefixed ``REPOSAGE_``) or a
    local ``.env`` file. ``ANTHROPIC_API_KEY`` is read without a prefix so it
    matches the convention used by the Anthropic SDK.
    """

    model_config = SettingsConfigDict(env_file=".env", env_prefix="REPOSAGE_", extra="ignore")

    # --- LLM ---------------------------------------------------------------
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    model: str = "claude-opus-5"
    effort: str = "high"  # low | medium | high | xhigh | max

    # --- Embeddings --------------------------------------------------------
    embeddings: str = "auto"  # auto | sentence-transformers | hashing
    embedding_model: str = "all-MiniLM-L6-v2"

    # --- RAG / context windowing ------------------------------------------
    chunk_lines: int = 120
    chunk_overlap_lines: int = 15
    top_k: int = 12
    context_token_budget: int = 8000

    # --- re-ranking (MMR) --------------------------------------------------
    rerank: bool = True  # diversify retrieved chunks with MMR
    rerank_pool: int = 30  # candidate pool pulled before MMR narrows to top_k
    mmr_lambda: float = 0.7  # 1.0 = pure relevance, lower = more diverse

    # --- Storage -----------------------------------------------------------
    index_dir: str = ".reposage"

    # Files/dirs never indexed.
    ignore_dirs: tuple[str, ...] = (
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "dist",
        "build",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".reposage",
        ".idea",
        ".vscode",
        "target",
        ".next",
        "vendor",
    )
    # Extensions we treat as source code worth indexing.
    code_extensions: tuple[str, ...] = (
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cc",
        ".cs",
        ".rb",
        ".php",
        ".swift",
        ".scala",
        ".sh",
        ".bash",
        ".sql",
        ".md",
        ".rst",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".tf",
        ".proto",
        ".vue",
        ".svelte",
    )
    max_file_bytes: int = 1_000_000  # skip files larger than ~1 MB

    def index_path(self, repo_root: str | Path) -> Path:
        """Resolve the on-disk index directory for a given repo."""
        return Path(repo_root).resolve() / self.index_dir


@lru_cache
def get_settings() -> Settings:
    return Settings()
