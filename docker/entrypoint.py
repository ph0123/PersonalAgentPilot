"""Container entrypoint: make `docker compose up -d` the only command a user needs.

0. create the HTTPS certificate (the UI container waits for it)
1. wait for the Ollama service
2. pull the configured model(s) that are not in the volume yet (GEN_MODEL, EXTRA_MODELS)
3. ingest the domains in AUTO_INGEST that have no index yet (first run only)
4. exec the API over HTTPS (which bootstraps the admin user on first start)
"""

from __future__ import annotations

import json
import os
import sys
import time

import httpx

from papilot import tls
from papilot.config import get_settings


def wait_for_ollama(base: str, timeout_s: int = 300) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            httpx.get(f"{base}/api/version", timeout=3).raise_for_status()
            return
        except httpx.HTTPError:
            print("waiting for ollama ...", flush=True)
            time.sleep(3)
    sys.exit(f"ollama not reachable at {base} after {timeout_s}s")


PULL_ATTEMPTS = 5


def ensure_model(base: str, model: str) -> None:
    """Pull the model into the Ollama volume unless it is there already.

    A 1 GB download over a home connection can be cut off half-way; Ollama resumes a pull
    from where it stopped, so a broken download is simply tried again (with a short note,
    not a traceback).
    """
    if _present(base, model):
        print(f"model {model} already present", flush=True)
        return
    print(f"pulling {model} (first run only) ...", flush=True)
    for attempt in range(1, PULL_ATTEMPTS + 1):
        try:
            _pull(base, model)
            if not _present(base, model):  # never claim success without the model on disk
                raise httpx.HTTPError("the download ended but the model is not there")
            print(f"model {model} ready", flush=True)
            return
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            if attempt == PULL_ATTEMPTS:
                sys.exit(
                    f"could not download the model {model}: {exc}\n"
                    "Check the internet connection and the free memory and disk space, then run:\n"
                    "    docker compose restart papilot\n"
                    "If it keeps failing with 'EOF', an earlier download was cut off and left a\n"
                    "broken temporary file; remove it and try again:\n"
                    "    docker compose exec ollama sh -c \\\n"
                    "        'rm -f /root/.ollama/models/blobs/*-partial*'\n"
                    "    docker compose restart papilot"
                )
            wait = 5 * attempt
            print(
                f"  download interrupted ({type(exc).__name__}); resuming in {wait} s "
                f"(attempt {attempt + 1} of {PULL_ATTEMPTS})",
                flush=True,
            )
            time.sleep(wait)


def _present(base: str, model: str) -> bool:
    names = {m["name"] for m in httpx.get(f"{base}/api/tags", timeout=10).json().get("models", [])}
    return (model if ":" in model else f"{model}:latest") in names


def _pull(base: str, model: str) -> None:
    last = ""
    with httpx.stream("POST", f"{base}/api/pull", json={"model": model}, timeout=None) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            event = json.loads(line) if line else {}
            if "error" in event:
                raise httpx.HTTPError(event["error"])
            status = event.get("status", "")
            if status and status != last:
                print(f"  {status}", flush=True)
                last = status


def auto_ingest() -> None:
    from papilot.collect import collect
    from papilot.ingest import ingest
    from papilot.registry import ingested_domain_names

    wanted = [d.strip() for d in os.environ.get("AUTO_INGEST", "").split(",") if d.strip()]
    for domain in wanted:
        if domain in ingested_domain_names():
            print(f"domain {domain} already ingested", flush=True)
            continue
        print(
            f"first run: collecting and ingesting '{domain}' (this takes minutes) ...", flush=True
        )
        try:
            collect(domain)
            ingest(domain)
        except Exception as exc:  # noqa: BLE001 - the API should still start without the index
            print(f"auto-ingest of {domain} failed: {exc}", flush=True)


def main() -> None:
    s = get_settings()
    tls.ensure_cert()
    wait_for_ollama(s.ollama_base_url)
    ensure_model(s.ollama_base_url, s.gen_model)
    for extra in filter(None, (m.strip() for m in s.extra_models.split(","))):
        try:
            ensure_model(s.ollama_base_url, extra)
        except Exception as exc:  # noqa: BLE001 - an optional model must not stop the service
            print(f"could not pull extra model {extra}: {exc}", flush=True)
    auto_ingest()
    os.execv(sys.executable, [sys.executable, "-m", "papilot.serve", "--host", "0.0.0.0"])


if __name__ == "__main__":
    main()
