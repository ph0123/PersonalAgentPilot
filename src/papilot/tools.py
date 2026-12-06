"""The agent's tools.

Each tool is a LangChain ``@tool``: the function signature becomes the argument
schema and the docstring becomes the description the planner LLM reads - so the
docstrings below are prompt text, written for the model.

``response_format="content_and_artifact"`` lets a tool return two things: a
string for the LLM (content) and structured data for our code (artifact).
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from papilot import loganomaly, registry, retrieval
from papilot.config import get_settings
from papilot.rag import format_context

_PATH_IN_TEXT = re.compile(r"[\w./\\:-]+\.(?:log|txt)\b", re.IGNORECASE)


@tool(response_format="content_and_artifact")
def search_docs(query: str, domain: str = "", personal: str = "") -> tuple[str, list[dict]]:
    """Search the indexed technical documentation (protocol specs, RFCs, vendor docs) and
    the files the user uploaded.
    Args: query = what to look for; domain = one domain name, or "" for all domains."""
    # `personal` is never chosen by the model: the agent fills it in with the caller's own
    # personal domain, and only domains that caller may see are searchable.
    known = registry.ingested_domain_names(personal or None)
    chosen = domain if domain in known else None
    hits = retrieval.search(query, domain=chosen, personal=personal or None)
    if chosen and personal and chosen != personal:
        # A domain was picked (often by the planner's guess): the caller's own files are
        # searched as well, or an upload would be invisible whenever the guess is wrong.
        mine = retrieval.search(query, domain=personal, personal=personal)
        limit = max(len(hits), get_settings().top_k)
        hits = sorted([*hits, *mine], key=lambda h: h.score, reverse=True)[:limit]
    if not hits:
        return "No matching documentation found.", []
    return format_context(hits), [h.to_dict() for h in hits]


@tool(response_format="content_and_artifact")
def list_domains(personal: str = "") -> tuple[str, list[dict]]:
    """List the knowledge domains that are available to search, with their sizes."""
    domains = [
        d.to_dict() for d in registry.list_domains() if registry.visible(d.name, personal or None)
    ]
    if not domains:
        return "No domains found.", []
    lines = [
        f"- {d['name']}: {d['description']} "
        f"({d['chunks']} chunks{'' if d['ingested'] else ', NOT ingested yet'})"
        for d in domains
    ]
    return "Available domains:\n" + "\n".join(lines), domains


@tool(response_format="content_and_artifact")
def analyze_log(log: str) -> tuple[str, dict]:
    """Find anomalies in a log: unusual windows, suspicious and rare message templates.
    Args: log = a log file path such as data/logs/app.log, or the raw log text itself."""
    if looks_like_path(log):
        path = resolve_log_path(log)  # raises ValueError outside the sandbox
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        text = log
    report = loganomaly.analyze(text)
    return loganomaly.render(report), report


TOOLS: dict[str, BaseTool] = {t.name: t for t in (search_docs, list_domains, analyze_log)}


def describe_tools() -> str:
    return "\n".join(f"- {t.name}: {' '.join(t.description.split())}" for t in TOOLS.values())


# --------------------------------------------------------------------------
# safety: which calls need a human's approval, and the file sandbox
# --------------------------------------------------------------------------
def looks_like_path(value: str) -> bool:
    value = value.strip()
    return bool(value) and "\n" not in value and len(value) < 260


def find_log_path(text: str) -> str:
    """Pull a log file path out of free text ('' if there is none)."""
    match = _PATH_IN_TEXT.search(text)
    return match.group(0) if match else ""


def resolve_log_path(value: str) -> Path:
    """Map a user-supplied path into ``data/logs/`` or refuse.

    The agent must never become a way to read arbitrary files (``.env``, SSH
    keys...), so only files inside the logs directory are readable, and the
    check is done on the fully resolved path to defeat ``..`` tricks.
    """
    sandbox = get_settings().logs_dir.resolve()
    candidate = Path(value.strip().strip("\"'"))
    resolved = (candidate if candidate.is_absolute() else sandbox / candidate.name).resolve()
    if not resolved.is_relative_to(sandbox):
        raise ValueError(f"refused: only files under {sandbox} can be analysed")
    if not resolved.is_file():
        raise ValueError(f"log file not found: {resolved.name} (expected in {sandbox})")
    return resolved


def needs_confirmation(name: str, args: dict) -> str | None:
    """Return a human-readable reason if this call must be approved, else None.

    Searching the index is side-effect free. Reading a file from disk is not
    something the model should do on its own say-so: a human approves it.
    """
    if name == "analyze_log" and looks_like_path(args.get("log", "")):
        return f"The agent wants to read the local file '{args['log']}'."
    return None
