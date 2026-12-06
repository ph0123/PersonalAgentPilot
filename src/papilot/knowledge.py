"""Add your own documents to the knowledge base - one call, no other steps.

    python scripts/add_knowledge.py report.pdf handbook.docx            # -> domain "mydocs"
    python scripts/add_knowledge.py notes.md --domain project_x   # a new domain, created on the fly

The same function backs ``POST /documents`` (the "Add documents" box in the
UI). It stores the files under ``data/domains/<domain>/raw/manual/`` and
re-indexes that domain; only new or changed text is embedded.
"""

from __future__ import annotations

import re
from pathlib import Path

from papilot.collect import pack_dir
from papilot.ingest import SUPPORTED, chunk_counts, ingest
from papilot.registry import is_personal

DEFAULT_DOMAIN = "mydocs"
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_PERSONAL_FILES = 200
# Kept in a user's folder but not searchable: the text model cannot read pictures.
IMAGES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
_DOMAIN = re.compile(r"^[a-z0-9_]{1,64}$")
_UNSAFE = re.compile(r"[^A-Za-z0-9._ -]+")

PACK_TEMPLATE = """# Created by scripts/add_knowledge.py / POST /documents.
# Files live in raw/manual/ next to this file (git-ignored); re-index with
#   python scripts/ingest.py --domain {name}
name: {name}
description: Documents added by hand (PDF, Word, text).

sources:
  - name: manual_drop
    type: local
    path: raw/manual
    license: "as supplied by the user"
"""


class KnowledgeError(ValueError):
    """The request cannot be honoured (bad domain, unsupported or oversized file)."""


def safe_filename(name: str, also: frozenset[str] = frozenset()) -> str:
    """Reduce an arbitrary client-supplied name to a harmless file name.

    Uploads are attacker-controlled input: ``..\\..\\.env`` or ``/etc/passwd``
    must not be able to choose where the bytes land.
    """
    base = re.split(r"[\\/]", name)[-1]  # drop any directory part, Windows or POSIX
    base = _UNSAFE.sub("_", base).strip(" .")
    if not base or Path(base).suffix.lower() not in SUPPORTED | also:
        allowed = ", ".join(sorted(SUPPORTED | also))
        raise KnowledgeError(f"unsupported file {name!r} - allowed types: {allowed}")
    return base


def ensure_pack(domain: str, personal: bool = False) -> Path:
    """Return the ``raw/manual`` folder of ``domain``, creating the pack if it is new."""
    if not _DOMAIN.match(domain):
        raise KnowledgeError("domain must be 1-64 characters of a-z, 0-9 or _")
    if is_personal(domain) != personal:
        # `user_<id>` folders belong to one user each; nobody may create or fill one by name.
        raise KnowledgeError("domain names starting with 'user_' are reserved for personal files")
    base = pack_dir(domain)
    manual = base / "raw" / "manual"
    manual.mkdir(parents=True, exist_ok=True)
    sources = base / "sources.yaml"
    if not sources.exists():
        sources.write_text(PACK_TEMPLATE.format(name=domain), encoding="utf-8")
    return manual


def add_documents(
    files: list[tuple[str, bytes]], domain: str = DEFAULT_DOMAIN, personal: bool = False
) -> dict:
    """Store ``(file name, content)`` pairs in ``domain`` and re-index it.

    Everything is validated before anything is written, so a bad file in a
    batch does not leave the folder half-updated.
    """
    if not files:
        raise KnowledgeError("no files given")
    checked = []
    for name, content in files:
        if len(content) > MAX_FILE_BYTES:
            raise KnowledgeError(f"{name!r} is larger than {MAX_FILE_BYTES // 2**20} MB")
        if not content:
            raise KnowledgeError(f"{name!r} is empty")
        checked.append((safe_filename(name, IMAGES if personal else frozenset()), content))

    manual = ensure_pack(domain, personal)
    if personal:
        after = {p.name for p in manual.iterdir()} | {name for name, _ in checked}
        if len(after) > MAX_PERSONAL_FILES:
            raise KnowledgeError(f"a personal folder holds at most {MAX_PERSONAL_FILES} files")
    for name, content in checked:
        (manual / name).write_bytes(content)
    result = ingest(domain)
    return {**result, "added": [name for name, _ in checked], "folder": str(manual)}


def _is_searchable(name: str) -> bool:
    return Path(name).suffix.lower() in SUPPORTED


def add_personal_files(files: list[tuple[str, bytes]], domain: str) -> dict:
    """Store a user's uploads in their own folder; index the documents among them."""
    result = add_documents(files, domain, personal=True)
    added = result["added"]
    found = chunk_counts(domain)  # what really went into the index, per file
    return {
        "chunks": result["chunks"],
        "indexed": [n for n in added if _is_searchable(n) and found.get(n)],
        # a document is only "indexed" when text was found in it; else say so honestly
        "no_text": [n for n in added if _is_searchable(n) and not found.get(n)],
        "stored_only": [n for n in added if not _is_searchable(n)],
    }


def list_personal_files(domain: str) -> list[dict]:
    manual = pack_dir(domain) / "raw" / "manual"
    if not is_personal(domain) or not manual.exists():
        return []
    return [
        {"name": p.name, "size": p.stat().st_size, "searchable": _is_searchable(p.name)}
        for p in sorted(manual.iterdir())
        if p.is_file()
    ]


def delete_personal_file(domain: str, name: str) -> dict:
    """Remove one file from a personal folder and drop its passages from the index."""
    manual = pack_dir(domain) / "raw" / "manual"
    try:
        target = manual / safe_filename(name, IMAGES)  # same rule as on the way in
    except KnowledgeError:
        target = None
    if not is_personal(domain) or target is None or not target.is_file():
        raise KnowledgeError(f"no file {name!r} in your folder")
    target.unlink()
    return {"chunks": ingest(domain)["chunks"], "deleted": target.name}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Add documents to the knowledge base.")
    parser.add_argument("files", nargs="+", type=Path, help="PDF, DOCX, TXT, MD or HTML files")
    parser.add_argument("--domain", default=DEFAULT_DOMAIN)
    args = parser.parse_args()
    try:
        missing = [str(p) for p in args.files if not p.is_file()]
        if missing:
            raise KnowledgeError(f"file not found: {', '.join(missing)}")
        result = add_documents([(p.name, p.read_bytes()) for p in args.files], args.domain)
    except KnowledgeError as exc:
        print(f"error: {exc}")
        return 1
    print(
        f"\nAdded {len(result['added'])} file(s) to domain '{result['domain']}' "
        f"({result['chunks']} chunks in total).\n"
        f"Stored in: {result['folder']}\n"
        f'Ask now:   python -m papilot.rag "your question" --domain {result["domain"]}\n'
        "The running service uses the new index on the next question; no restart needed."
    )
    return 0
