"""Clean -> chunk -> embed -> index one domain pack.

    python scripts/ingest.py --domain protocols

Reads everything under ``data/domains/<name>/raw/`` (downloads and hand-dropped
files alike) into Chroma collection ``docs_<name>``, and everything under
``.../private/`` into ``private_<name>``. Re-running replaces the collection,
so ingest is idempotent. This is *indexing*, not training: no model weights
change, which is why adding or deleting knowledge takes minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from papilot.collect import pack_dir
from papilot.config import get_settings
from papilot.store import (
    chunks_path,
    collection_name,
    drop_collection,
    get_client,
    get_vectorstore,
    write_chunks,
)

SUPPORTED = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}
MIN_CHUNK_CHARS = 80  # shorter fragments of a longer document are noise (headers, page numbers)
MIN_DOCUMENT_CHARS = 15  # ...but a short document - a note of one sentence - is kept whole

_RFC_FOOTER = re.compile(r"\[Page \d+\]\s*$")
_RFC_HEADER = re.compile(r"^RFC \d+\s+.*\b(19|20)\d{2}\s*$")
_TOC_LINE = re.compile(r"\.{4,}\s*\d+\s*$")


@dataclass(slots=True)
class Page:
    text: str
    number: int  # 1-based; 0 = the format has no pages (HTML, wiki text)


# --------------------------------------------------------------------------
# loaders: file -> pages of clean text
# --------------------------------------------------------------------------
def load_file(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return [Page(_docx_to_text(path), 0)]  # Word files have no fixed pages
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in (".html", ".htm"):
        return [Page(_html_to_text(path.read_text(encoding="utf-8-sig", errors="replace")), 0)]
    return _load_text(path.read_text(encoding="utf-8-sig", errors="replace"))


def _load_text(text: str) -> list[Page]:
    if "\f" not in text:
        return [Page(text, 0)]
    # IETF RFCs are paginated with form feeds, each page wrapped in a running
    # header/footer. Stripping those keeps "[Page 12]" noise out of the index
    # and lets citations carry the real page number.
    pages = []
    for number, raw in enumerate(text.split("\f"), start=1):
        lines = raw.strip("\n").splitlines()
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and _RFC_FOOTER.search(lines[-1]):
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and _RFC_HEADER.match(lines[0].strip()):
            lines.pop(0)
        pages.append(Page("\n".join(lines), number))
    return pages


def _html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    return root.get_text("\n")


def _docx_to_text(path: Path) -> str:
    """Paragraphs and tables of a Word document, in document order."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    blocks: list[str] = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Paragraph):
            # a blank line before headings gives the splitter a natural place to cut
            heading = block.style is not None and block.style.name.startswith("Heading")
            blocks.append(f"\n{block.text}" if heading else block.text)
        elif isinstance(block, Table):
            for row in block.rows:
                cells = dict.fromkeys(c.text.strip() for c in row.cells)  # merged cells repeat
                blocks.append(" | ".join(c for c in cells if c))
    return "\n".join(blocks)


def _load_pdf(path: Path) -> list[Page]:
    import pymupdf

    with pymupdf.open(path) as doc:
        raw_pages = [page.get_text() for page in doc]
    # Header/footer heuristic: a first/last line repeated on most pages is chrome.
    edge_lines: Counter[str] = Counter()
    for text in raw_pages:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        edge_lines.update({re.sub(r"\d+", "#", ln) for ln in lines[:1] + lines[-1:]})
    chrome = {ln for ln, n in edge_lines.items() if len(raw_pages) >= 4 and n > len(raw_pages) / 2}
    pages = []
    for number, text in enumerate(raw_pages, start=1):
        lines = [ln for ln in text.splitlines() if re.sub(r"\d+", "#", ln.strip()) not in chrome]
        joined = re.sub(r"(\w)-\n(\w)", r"\1\2", "\n".join(lines))  # undo hyphenation
        pages.append(Page(joined, number))
    return pages


def clean(text: str) -> str:
    lines = [ln for ln in text.splitlines() if not _TOC_LINE.search(ln)]
    text = "\n".join(re.sub(r"[ \t ]+", " ", ln).strip() for ln in lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_table_of_contents(text: str) -> bool:
    """ToC pages contain every keyword and no content - BM25 loves them. Drop them."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return len(lines) >= 5 and sum(bool(_TOC_LINE.search(ln)) for ln in lines) > len(lines) / 2


# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------
def build_chunks(
    root: Path, domain: str, collection: str, provenance: dict[str, dict]
) -> list[dict]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap
    )
    rows: list[dict] = []
    seen: set[str] = set()
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    # Citations show the file name; two sources may both have an "intro.html".
    ambiguous = {n for n, c in Counter(p.name for p in files).items() if c > 1}
    for path in files:
        rel = path.relative_to(root).as_posix()
        info = provenance.get(rel, {})
        try:
            pages = load_file(path)
        except Exception as exc:  # noqa: BLE001 - a corrupt file must not abort the pack
            print(f"  SKIPPED  {rel}: {exc}")
            continue
        count = 0
        # A whole document shorter than one chunk is the user's note, not a stray fragment.
        short_document = sum(len(clean(p.text)) for p in pages) < MIN_CHUNK_CHARS
        for page in pages:
            if is_table_of_contents(page.text):
                continue
            for piece in splitter.split_text(clean(page.text)):
                too_short = MIN_DOCUMENT_CHARS if short_document else MIN_CHUNK_CHARS
                if len(piece) < too_short:
                    continue
                digest = hashlib.sha1(re.sub(r"\s+", " ", piece.lower()).encode()).hexdigest()
                if digest in seen:  # exact-duplicate boilerplate across files
                    continue
                seen.add(digest)
                rows.append(
                    {
                        "id": f"{collection}:{digest[:16]}",
                        "text": piece,
                        "metadata": {
                            "domain": domain,
                            "source": (
                                f"{path.parent.name}/{path.name}"
                                if path.name in ambiguous
                                else path.name
                            ),
                            "page": page.number,
                            "url": info.get("url", ""),
                            "license": info.get("license", "unspecified"),
                            "origin": info.get("origin", "manual"),
                        },
                    }
                )
                count += 1
        print(f"  {count:5d} chunks  {rel}" + ("   (no readable text)" if not count else ""))
    return rows


def chunk_counts(domain: str, private: bool = False) -> dict[str, int]:
    """How many indexed chunks each file of a domain produced (by citation name)."""
    path = chunks_path(collection_name(domain, private))
    counts: dict[str, int] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                source = json.loads(line)["metadata"]["source"]
                counts[source] = counts.get(source, 0) + 1
    return counts


def index_chunks(collection: str, rows: list[dict], rebuild: bool = False) -> None:
    """Make the collection equal to ``rows``, embedding only what is new.

    Chunk ids are content hashes, so a re-ingest after editing one source
    re-embeds only the chunks whose text changed (embedding is the slow part:
    ~7 chunks/s on a laptop CPU). Unchanged chunks just get their metadata
    refreshed; chunks that no longer exist are deleted.
    """
    if rebuild or not rows:
        drop_collection(collection)
    if not rows:
        return
    store = get_vectorstore(collection)  # creates the collection if needed
    raw = get_client().get_collection(collection)
    existing = set(raw.get(include=[])["ids"])
    wanted = {r["id"] for r in rows}
    batch = 256

    stale = sorted(existing - wanted)
    for i in range(0, len(stale), batch):
        raw.delete(ids=stale[i : i + batch])
    kept = [r for r in rows if r["id"] in existing]
    for i in range(0, len(kept), batch):
        part = kept[i : i + batch]
        raw.update(ids=[r["id"] for r in part], metadatas=[r["metadata"] for r in part])
    new = [r for r in rows if r["id"] not in existing]
    print(f"  {len(new)} new, {len(kept)} unchanged, {len(stale)} removed", flush=True)

    started = time.monotonic()
    for i in range(0, len(new), batch):
        part = new[i : i + batch]
        store.add_texts(
            texts=[r["text"] for r in part],
            metadatas=[r["metadata"] for r in part],
            ids=[r["id"] for r in part],
        )
        done = min(i + batch, len(new))
        print(f"  embedded {done}/{len(new)} ({time.monotonic() - started:.0f}s)", flush=True)
    write_chunks(collection, rows)


def ingest(domain: str, purge_raw: bool = False, rebuild: bool = False) -> dict:
    """Index a pack. Returns ``{"domain", "chunks", "private_chunks"}``."""
    base = pack_dir(domain)
    if not (base / "sources.yaml").exists():
        raise FileNotFoundError(f"no such domain pack: {base}")

    provenance: dict[str, dict] = {}
    manifest_path = base / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        provenance = {f["file"]: f for f in manifest.get("files", [])}

    result = {"domain": domain, "chunks": 0, "private_chunks": 0}
    for key, folder, private in (("chunks", "raw", False), ("private_chunks", "private", True)):
        root = base / folder
        collection = collection_name(domain, private)
        if not root.exists():
            if not private and chunks_path(collection).exists():
                print(f"[{domain}] no raw/ folder - keeping the existing index (purged raw?)")
            continue
        print(f"[{domain}] {folder}/ -> {collection}")
        rows = build_chunks(root, domain, collection, provenance if not private else {})
        index_chunks(collection, rows, rebuild=rebuild)
        result[key] = len(rows)
        print(f"[{domain}] {collection}: {len(rows)} chunks indexed")

    if purge_raw and result["chunks"]:
        # Chroma keeps every chunk's text; the originals are only needed to re-ingest.
        shutil.rmtree(base / "raw")
        print(f"[{domain}] raw/ purged (manifest.json kept for provenance)")
    from papilot.retrieval import clear_caches

    clear_caches()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a domain pack into Chroma + BM25.")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--purge-raw", action="store_true", help="delete raw/ after indexing")
    parser.add_argument("--rebuild", action="store_true", help="drop the index and re-embed all")
    args = parser.parse_args()
    ingest(args.domain, purge_raw=args.purge_raw, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
