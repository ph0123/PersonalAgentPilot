"""The single place where the chat model is constructed.

``ChatOllama`` is LangChain's wrapper around Ollama's ``/api/chat``. Everything
downstream (RAG chain, agent, eval judge) asks this module for a model, so
swapping the model - or the whole provider - is a change in one function.
"""

from __future__ import annotations

from functools import lru_cache

import httpx
from langchain_ollama import ChatOllama

from papilot.config import get_settings


class LLMUnavailableError(RuntimeError):
    """Ollama is not running, or the configured model has not been pulled."""


@lru_cache(maxsize=8)
def get_llm(
    temperature: float | None = None, max_tokens: int = 512, model: str | None = None
) -> ChatOllama:
    """The chat model. ``model`` = one of ``selectable_models()``; None = the default."""
    s = get_settings()
    return ChatOllama(
        model=model or s.gen_model,
        base_url=s.ollama_base_url,
        temperature=s.gen_temperature if temperature is None else temperature,
        num_ctx=s.gen_num_ctx,
        num_predict=max_tokens,  # hard cap: a small model that rambles is a slow model
        keep_alive="10m",
    )


def _installed() -> set[str] | None:
    """Model names Ollama has pulled, or None when Ollama cannot be reached."""
    s = get_settings()
    try:
        r = httpx.get(f"{s.ollama_base_url}/api/tags", timeout=5)
        r.raise_for_status()
    except httpx.HTTPError:
        return None
    return {m["name"] for m in r.json().get("models", [])}


def _full(name: str) -> str:
    return name if ":" in name else f"{name}:latest"  # Ollama's naming


def selectable_models() -> list[str]:
    """What a user may choose: the default first, then EXTRA_MODELS that are really pulled.

    The list is decided by the server's configuration, never by the request: a client
    cannot make the server load an arbitrary model.
    """
    s = get_settings()
    extra = [m.strip() for m in s.extra_models.split(",") if m.strip()]
    installed = _installed()
    pulled = [m for m in extra if installed is None or _full(m) in installed]
    return list(dict.fromkeys([s.gen_model, *pulled]))


def check_llm() -> dict:
    """Return ``{"ok": bool, "model": str, "detail": str}`` without raising."""
    s = get_settings()
    try:
        r = httpx.get(f"{s.ollama_base_url}/api/tags", timeout=5)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "model": s.gen_model,
            "detail": f"Ollama unreachable at {s.ollama_base_url}: {exc}",
        }
    names = {m["name"] for m in r.json().get("models", [])}
    # Ollama reports "qwen2.5:1.5b"; a bare "llama3" means "llama3:latest".
    wanted = s.gen_model if ":" in s.gen_model else f"{s.gen_model}:latest"
    if wanted not in names:
        return {
            "ok": False,
            "model": s.gen_model,
            "detail": f"model not pulled - run: ollama pull {s.gen_model}",
        }
    return {"ok": True, "model": s.gen_model, "detail": "ready"}


def require_llm() -> None:
    status = check_llm()
    if not status["ok"]:
        raise LLMUnavailableError(status["detail"])
