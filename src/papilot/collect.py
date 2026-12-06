"""Download a domain pack's sources into ``data/domains/<name>/raw/``.

Driven entirely by ``data/domains/<name>/sources.yaml`` - adding a domain never
touches this file. Every download is recorded in ``manifest.json`` (url,
licence, sha256, date) so the corpus is reproducible and its provenance is
auditable. A source that fails (vendor sites move pages) is recorded under
``failures`` and skipped; the rest of the pack still ingests.

    python scripts/collect.py --domain protocols
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
import yaml
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from papilot.config import get_settings

WIKI_API = "https://en.wikipedia.org/w/api.php"
MIN_INTERVAL_S = 1.0  # politeness: at most one request per second
EXTENSIONS = {"txt": ".txt", "pdf": ".pdf", "html": ".html"}


def pack_dir(domain: str) -> Path:
    return get_settings().domains_dir / domain


def load_pack(domain: str) -> dict:
    path = pack_dir(domain) / "sources.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no such domain pack: {path}")
    pack = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    pack.setdefault("name", domain)
    pack.setdefault("sources", [])
    return pack


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_").lower()[:120]


def filename_for(url: str, ext: str, extra: int = 0) -> str:
    """Stable, short file name from the URL - it is what citations show.

    ``.../rfc/rfc3261.txt`` -> ``rfc3261.txt``; ``.../guides/auth/`` -> ``guides_auth.html``.
    ``extra`` pulls in more leading path segments, to tell apart two URLs that
    would otherwise get the same name.
    """
    parts = [p for p in urlparse(url).path.split("/") if p]
    if not parts:
        return slugify(urlparse(url).netloc) + ext
    depth = (1 if "." in parts[-1] else 2) + extra
    name = slugify("_".join(parts[-depth:]))
    return name if name.endswith(ext) else name + ext


def unique_filenames(urls: list[str], ext: str) -> dict[str, str]:
    """One distinct file name per URL (``overview/intro.html`` vs ``pjsua2/intro.html``).

    Without this, the second URL would find the first one's file on disk, be
    reported as "cached" and never be downloaded.
    """
    names = {url: filename_for(url, ext) for url in urls}
    for extra in (1, 2, 3):
        counts = Counter(names.values())
        clashing = [u for u, n in names.items() if counts[n] > 1]
        if not clashing:
            break
        for url in clashing:
            names[url] = filename_for(url, ext, extra)
    return names


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, httpx.TransportError)


class Fetcher:
    """Rate-limited HTTP GET with retries on transient failures only."""

    def __init__(self) -> None:
        self.contact = get_settings().collect_contact.strip()
        agent = f"papilot/0.1 ({self.contact})" if self.contact else "papilot/0.1"
        self._client = httpx.Client(
            headers={"User-Agent": agent}, timeout=120, follow_redirects=True
        )
        self._last = 0.0

    @retry(
        retry=retry_if_exception(_retryable),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, max=20),
        reraise=True,
    )
    def get(self, url: str, **params) -> httpx.Response:
        wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        response = self._client.get(url, params=params or None)
        response.raise_for_status()
        return response

    def close(self) -> None:
        self._client.close()


def _entry(source: dict, url: str, path: Path, raw_root: Path, origin: str) -> dict:
    data = path.read_bytes()
    return {
        "file": path.relative_to(raw_root).as_posix(),
        "source": source["name"],
        "url": url,
        "license": source.get("license", "unspecified"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "origin": origin,
    }


def collect(domain: str, force: bool = False) -> dict:
    """Download everything the pack declares. Returns the manifest."""
    pack = load_pack(domain)
    raw_root = pack_dir(domain) / "raw"
    fetcher = Fetcher()
    files: list[dict] = []
    failures: list[dict] = []
    skipped: list[dict] = []  # optional sources turned off on purpose - not an error

    def download(source: dict, url: str, target: Path, fetch) -> None:
        try:
            if force or not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                fetch(target)
                print(f"  fetched  {target.name}")
            else:
                print(f"  cached   {target.name}")
            files.append(_entry(source, url, target, raw_root, "download"))
        except Exception as exc:  # noqa: BLE001 - one bad source must not sink the pack
            print(f"  FAILED   {url}: {exc}")
            failures.append({"source": source["name"], "url": url, "error": str(exc)})

    try:
        for source in pack["sources"]:
            kind = source.get("type")
            out_dir = raw_root / source["name"]
            print(f"[{domain}] {source['name']} ({kind})")
            if kind in EXTENSIONS:
                names = unique_filenames(source.get("urls", []), EXTENSIONS[kind])
                for url, name in names.items():
                    target = out_dir / name
                    download(
                        source, url, target, lambda t, u=url: t.write_bytes(fetcher.get(u).content)
                    )
            elif kind == "wiki_api" and not fetcher.contact:
                # Optional: Wikipedia's robot policy needs a contact in the User-Agent, and
                # no personal data is sent unless the owner opts in (COLLECT_CONTACT).
                titles = source.get("titles", [])
                skipped += [{"source": source["name"], "title": title} for title in titles]
                print(
                    f"  skipped  {len(titles)} optional Wikipedia article(s)"
                    " - set COLLECT_CONTACT to include them"
                )
            elif kind == "wiki_api":
                for title in source.get("titles", []):
                    url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                    target = out_dir / (slugify(title) + ".txt")
                    download(source, url, target, lambda t, ti=title: _fetch_wiki(fetcher, ti, t))
            elif kind == "local":
                # hand-dropped files: nothing to download, just record provenance
                local_dir = pack_dir(domain) / source.get("path", "raw/manual")
                for path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
                    files.append(_entry(source, "", path, raw_root, "manual"))
                    print(f"  local    {path.name}")
            else:
                failures.append({"source": source["name"], "error": f"unknown type {kind!r}"})
    finally:
        fetcher.close()

    manifest = {
        "domain": domain,
        "description": pack.get("description", ""),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
        "failures": failures,
        "skipped": skipped,
    }
    (pack_dir(domain) / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    summary = f"[{domain}] {len(files)} files"
    if skipped:
        summary += f", {len(skipped)} optional skipped"
    summary += f", {len(failures)} failed" if failures else ", nothing failed"
    print(f"{summary} -> manifest.json")
    return manifest


def _fetch_wiki(fetcher: Fetcher, title: str, target: Path) -> None:
    """Plain-text article body via the MediaWiki API (no HTML scraping)."""
    if not fetcher.contact:
        raise RuntimeError(
            "skipped: Wikipedia requires a contact in the User-Agent - "
            "set COLLECT_CONTACT in .env to enable wiki_api sources"
        )
    data = fetcher.get(
        WIKI_API,
        action="query",
        prop="extracts",
        explaintext=1,
        redirects=1,
        format="json",
        titles=title,
    ).json()
    page = next(iter(data["query"]["pages"].values()))
    text = page.get("extract", "")
    if not text.strip():
        raise ValueError(f"empty Wikipedia extract for {title!r}")
    target.write_text(f"{page.get('title', title)}\n\n{text}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a domain pack's sources.")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--force", action="store_true", help="re-download cached files")
    args = parser.parse_args()
    collect(args.domain, force=args.force)


if __name__ == "__main__":
    main()
