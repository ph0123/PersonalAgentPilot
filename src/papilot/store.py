"""Vector-store access: one Chroma collection per domain pack.

``docs_<domain>`` holds the public corpus, ``private_<domain>`` the local-only
overlay. Next to each collection sits ``storage/chunks/<collection>.jsonl`` -
the same chunks as plain text, which is the BM25 corpus (rebuilt in memory on
load: no pickle files, nothing executable on disk).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.api.client import SharedSystemClient
from langchain_chroma import Chroma

from papilot.config import get_settings
from papilot.embeddings import get_embeddings

PUBLIC_PREFIX = "docs_"
PRIVATE_PREFIX = "private_"


def collection_name(domain: str, private: bool = False) -> str:
    return f"{PRIVATE_PREFIX if private else PUBLIC_PREFIX}{domain}"


@lru_cache
def _open_client() -> chromadb.ClientAPI:
    path = get_settings().chroma_dir
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


_seen_index: tuple | None = None


def index_signature() -> tuple:
    """Name, mtime and size of every chunks file: changes whenever any domain is (re)indexed."""
    folder = get_settings().chunks_dir
    if not folder.exists():
        return ()
    return tuple(
        sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in folder.glob("*.jsonl"))
    )


def get_client() -> chromadb.ClientAPI:
    """The Chroma client, reopened when another process (e.g. the CLI) changed the index.

    Chroma keeps its vector index in memory, so a running service would otherwise
    not see documents indexed by a different process until it was restarted.
    """
    global _seen_index
    signature = index_signature()
    if _seen_index is not None and signature != _seen_index:
        reset_client()
    _seen_index = signature
    return _open_client()


def reset_client() -> None:
    global _seen_index
    _open_client.cache_clear()
    SharedSystemClient.clear_system_cache()  # chroma caches one client per path
    _seen_index = None


def get_vectorstore(collection: str) -> Chroma:
    """LangChain ``VectorStore`` over one collection (cosine distance)."""
    return Chroma(
        client=get_client(),
        collection_name=collection,
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
    )


def existing_collections() -> set[str]:
    return {c.name for c in get_client().list_collections()}


def drop_collection(collection: str) -> None:
    if collection in existing_collections():
        get_client().delete_collection(collection)
    chunks_path(collection).unlink(missing_ok=True)


def chunks_path(collection: str) -> Path:
    return get_settings().chunks_dir / f"{collection}.jsonl"


def write_chunks(collection: str, rows: list[dict]) -> None:
    path = chunks_path(collection)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_chunks(collection: str) -> list[dict]:
    path = chunks_path(collection)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
