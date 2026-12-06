"""Domain registry: the folders under ``data/domains/`` *are* the registry.

No registration code, no database table - a domain exists when its folder has
a ``sources.yaml``, and it is searchable once ``ingest`` has built its
collection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import yaml

from papilot.config import get_settings
from papilot.store import collection_name, existing_collections, get_client

# A domain named ``user_<id>`` is one user's personal folder: files that user uploaded
# in the chat. It is searched for its owner only - never for anybody else, and never by
# the "all domains" fan-out of another user.
PERSONAL_PREFIX = "user_"


def personal_domain(user_id: int) -> str:
    return f"{PERSONAL_PREFIX}{int(user_id)}"


def is_personal(domain: str) -> bool:
    return domain.startswith(PERSONAL_PREFIX)


def visible(domain: str, personal: str | None) -> bool:
    """May someone whose personal domain is ``personal`` see / search ``domain``?"""
    return not is_personal(domain) or domain == personal


@dataclass(slots=True)
class Domain:
    name: str
    description: str
    ingested: bool
    chunks: int
    private_chunks: int

    def to_dict(self) -> dict:
        return asdict(self)


def list_domains() -> list[Domain]:
    root = get_settings().domains_dir
    if not root.exists():
        return []
    existing = existing_collections()
    client = get_client()

    def count(name: str) -> int:
        return client.get_collection(name).count() if name in existing else 0

    domains = []
    for folder in sorted(p for p in root.iterdir() if (p / "sources.yaml").exists()):
        pack = yaml.safe_load((folder / "sources.yaml").read_text(encoding="utf-8")) or {}
        chunks = count(collection_name(folder.name))
        domains.append(
            Domain(
                name=folder.name,
                description=pack.get("description", ""),
                ingested=chunks > 0,
                chunks=chunks,
                private_chunks=count(collection_name(folder.name, private=True)),
            )
        )
    return domains


def ingested_domain_names(personal: str | None = None) -> list[str]:
    """Ingested domains visible to the caller (shared ones + their own personal one)."""
    return [d.name for d in list_domains() if d.ingested and visible(d.name, personal)]
