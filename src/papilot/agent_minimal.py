"""The same agent loop with no framework at all - about 60 lines of logic.

Why this file exists: to show exactly what LangGraph does and does not do.
The loop below is the whole idea of an agent: ask the model for the next
action as JSON, run the tool, append the observation, repeat, then answer.

What LangGraph adds on top (see agent.py) is not intelligence but plumbing:
checkpointed state, pause/resume for human approval, streaming of intermediate
events, and a graph you can draw, test node by node, and extend.

    python -m papilot.agent_minimal "What is the RTP sequence number used for?"
"""

from __future__ import annotations

import json
import sys

import httpx

from papilot.config import get_settings
from papilot.tools import analyze_log, list_domains, search_docs

TOOLS = {
    "search_docs": lambda a: search_docs.func(a.get("query", ""), a.get("domain", ""))[0],
    "list_domains": lambda a: list_domains.func()[0],
    "analyze_log": lambda a: analyze_log.func(a.get("log", ""))[0],
}
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": [*TOOLS, "finish"]},
        "query": {"type": "string"},
        "domain": {"type": "string"},
        "log": {"type": "string"},
    },
    "required": ["action"],
}
SYSTEM = (
    "You are an engineering assistant. Choose the next action as JSON. "
    "search_docs(query) searches protocol documentation; analyze_log(log) inspects a log "
    "file path; list_domains() lists knowledge domains; finish when you can answer."
)


def chat(messages: list[dict], schema: dict | None = None) -> str:
    s = get_settings()
    body = {
        "model": s.gen_model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": s.gen_num_ctx, "num_predict": 400},
    }
    if schema:
        body["format"] = schema  # Ollama constrains the output to this JSON schema
    r = httpx.post(f"{s.ollama_base_url}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]


def run(question: str, max_steps: int = 3) -> str:
    observations: list[str] = []
    done: set[str] = set()
    for _ in range(max_steps):
        history = "\n".join(observations) or "(nothing yet)"
        prompt = f"REQUEST: {question}\n\nOBSERVATIONS SO FAR:\n{history[:3000]}\n\nNext action?"
        raw = chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], SCHEMA
        )
        action = json.loads(raw)
        if action["action"] == "finish" or raw in done:
            break
        done.add(raw)
        print(f"[tool] {raw}", file=sys.stderr)
        observations.append(TOOLS[action["action"]](action))
    context = "\n\n".join(observations) or "(no observations)"
    return chat(
        [
            {
                "role": "system",
                "content": "Answer ONLY from the observations. Cite passages as [n]. "
                "If they do not contain the answer, say you don't know.",
            },
            {"role": "user", "content": f"OBSERVATIONS:\n{context[:6000]}\n\nREQUEST: {question}"},
        ]
    )


if __name__ == "__main__":
    print(run(" ".join(sys.argv[1:]) or "What is the RTP sequence number used for?"))
