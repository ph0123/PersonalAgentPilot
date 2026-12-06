"""Central configuration: every tunable comes from the environment / ``.env``.

Nothing else in the codebase reads ``os.environ`` or hardcodes a URL, model
name or path - that is what makes "dev on Windows, ship in a container" a
one-file change.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    """Where ``data/``, ``storage/`` and ``.env`` live.

    ``PAPILOT_HOME`` wins. Otherwise: the repository root when running from a
    source checkout (editable install), else the working directory - which is
    what a container with a regular ``pip install`` has (``WORKDIR /app``).
    """
    if home := os.environ.get("PAPILOT_HOME"):
        return Path(home).resolve()
    checkout = Path(__file__).resolve().parents[2]
    return checkout if (checkout / "pyproject.toml").exists() else Path.cwd()


PROJECT_ROOT = _project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- LLM ---
    ollama_base_url: str = "http://localhost:11434"
    gen_model: str = "qwen2.5:1.5b"  # the default model
    # More models a user may pick in the chat (comma-separated; each must be pulled in
    # Ollama, e.g. EXTRA_MODELS=qwen2.5:0.5b,llama3.2:3b). Empty = only the default.
    extra_models: str = ""
    gen_temperature: float = 0.1
    gen_num_ctx: int = 4096

    # --- retrieval ---
    top_k: int = 5  # chunks retrieved (and shown as sources)
    context_k: int = 4  # how many of them go into the prompt: fewer = faster on CPU
    hybrid_alpha: float = 0.5  # weight of the vector score; (1 - alpha) goes to BM25
    # Relevance gate: if the best chunk's cosine similarity is below this, refuse
    # without calling the LLM. Deterministic out-of-scope handling; 0 disables it.
    min_vector_score: float = 0.3
    # May the model add what it knows by itself (always labelled as unverified)?
    #   always   - documents answer first; the model's own knowledge is shown below it
    #              (one more generation per question: slower)
    #   fallback - only when the documents hold no answer
    #   off      - never: answer from the documents or refuse
    general_knowledge: Literal["always", "fallback", "off"] = "always"
    # Plain questions go straight to search + answer; the LLM planner (about 16 s per call
    # on a laptop CPU) is only asked when a log is involved. false = plan every question.
    fast_route: bool = True
    chunk_size: int = 1000
    chunk_overlap: int = 150
    embed_batch_size: int = 32
    include_private: bool = False
    # Your contact (URL or e-mail), sent in the User-Agent when downloading sources.
    # Wikipedia's robot policy rejects clients without one, so `wiki_api` sources
    # are skipped until this is set. Left empty by default: no personal data leaves
    # the machine unless you opt in.
    collect_contact: str = ""

    # --- auth ---
    jwt_secret: str = ""
    access_token_minutes: int = 15  # sent with every request
    refresh_token_minutes: int = 60  # only ever sent to /auth/refresh
    admin_user: str = "admin"  # name of the first admin; its password is always generated

    # --- service ---
    api_base_url: str = "https://localhost:8000"
    # Extra names / addresses the HTTPS certificate must cover, comma-separated
    # (e.g. this machine's LAN address). localhost and the host name are always in.
    tls_hosts: str = ""
    log_level: str = "INFO"

    # --- paths (relative paths resolve against the project root) ---
    data_dir: Path = Path("data")
    storage_dir: Path = Path("storage")
    models_dir: Path = Path("models")

    def _abs(self, p: Path) -> Path:
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def domains_dir(self) -> Path:
        return self._abs(self.data_dir) / "domains"

    @property
    def logs_dir(self) -> Path:
        """The only directory the ``analyze_log`` tool may read files from."""
        return self._abs(self.data_dir) / "logs"

    @property
    def loghub_dir(self) -> Path:
        return self._abs(self.data_dir) / "loghub"

    @property
    def chroma_dir(self) -> Path:
        return self._abs(self.storage_dir) / "chroma"

    @property
    def chunks_dir(self) -> Path:
        """Per-collection JSONL of chunks: the BM25 corpus (plain text, no pickle)."""
        return self._abs(self.storage_dir) / "chunks"

    @property
    def auth_db(self) -> Path:
        return self._abs(self.storage_dir) / "auth.sqlite3"

    @property
    def certs_dir(self) -> Path:
        """The local HTTPS certificate (see ``papilot.tls``)."""
        return self._abs(self.storage_dir) / "certs"

    @property
    def loganomaly_dir(self) -> Path:
        return self._abs(self.models_dir) / "loganomaly"


@lru_cache
def get_settings() -> Settings:
    return Settings()
