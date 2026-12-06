"""The LangGraph agent: plan -> act -> (loop) -> respond.

                +--------+   tool chosen   +-------+
    START ----> |  plan  | --------------> |  act  | --+
                +--------+                 +-------+   |
                  ^   | finish / step limit            |
                  |   v                                |
                  | +---------+                        |
                  | | respond | --> END                |
                  | +---------+                        |
                  +------------------------------------+

Design choices that make this work on a ~1 GB model:

* **Constrained planning.** The planner does not write free text; Ollama
  grammar-constrains its output to the ``Action`` JSON schema, so the tool
  choice is always parseable.
* **No plan for the obvious.** A plain question is searched and answered directly
  (FAST_ROUTE); the planner model is only asked when a log is involved, because that
  is where tools must be chosen and ordered. One planner call costs ~16 s on a laptop.
* **One combined answer.** With GENERAL_KNOWLEDGE=always the model writes a single
  answer from the retrieved passages and may weave in what it knows itself; citations
  are attached afterwards by code, so text from the documents is cited and text from
  the model's memory is not. Nothing relevant retrieved -> the model's own knowledge
  alone; nothing known either -> a short refusal.
* **Deterministic guard rails around the model.** Step limit, no repeated
  calls, and "if the planner finishes without looking anything up, search
  first" - a wrong plan degrades to plain RAG, never to a silently ungrounded answer.
* **Documents first, memory second, and never mixed up.** What the model knows by
  itself (GENERAL_KNOWLEDGE) is shown below the document answer, or alone when the
  documents hold nothing - as a separate, uncited paragraph, and flagged in `origin`.
* **Human-in-the-loop.** A tool call that reads a local file pauses the graph
  with ``interrupt()``; it resumes only with the user's decision.
"""

from __future__ import annotations

import operator
import re
import uuid
from collections import deque
from collections.abc import Iterator
from typing import Annotated, Literal, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from papilot import registry
from papilot.config import get_settings
from papilot.llm import get_llm
from papilot.prompts import (
    AGENT_ANSWER_PROMPT,
    COMBINED_ANSWER_PROMPT,
    DONT_KNOW,
    GENERAL_PROMPT,
    PLANNER_PROMPT,
    REFUSAL,
)
from papilot.rag import attribute, format_context, is_refusal, tidy
from papilot.retrieval import Hit
from papilot.tools import TOOLS, describe_tools, find_log_path, needs_confirmation

MAX_STEPS = 4
MAX_PASSAGES = 5  # sources reported to the client; the prompt gets CONTEXT_K of them
ATTACHMENT = "<attached log>"
DENIED = "The user denied permission to run this action."


class Action(BaseModel):
    """The planner's entire output. Flat on purpose: small models fill flat JSON best."""

    action: Literal["search_docs", "analyze_log", "list_domains", "finish"]
    query: str = Field(default="", description="search query, for search_docs")
    domain: str = Field(default="", description="domain to search, or empty for all")
    log: str = Field(default="", description="log file path, for analyze_log")


class Step(TypedDict):
    tool: str
    args: dict
    observation: str  # what the LLM reads
    artifact: object  # structured result (hits / report) for our own code


class AgentState(TypedDict, total=False):
    question: str
    domain: str  # optional user-selected domain filter
    attachment: str  # optional log text supplied alongside the question
    personal: str  # the caller's personal domain (their uploaded files), or ""
    model: str  # the model the user picked, or "" for the default
    steps: Annotated[list[Step], operator.add]  # reducer: nodes append, never overwrite
    pending: dict | None  # the action the planner chose, waiting for `act`
    answer: str
    citations: list[str]
    refused: bool
    origin: str  # "documents", "documents+model", "model", "tools" or "none"


# --------------------------------------------------------------------------
# nodes
# --------------------------------------------------------------------------
def plan(state: AgentState) -> dict:
    steps = state.get("steps", [])
    if len(steps) >= MAX_STEPS:
        return {"pending": None}

    if get_settings().fast_route and not _needs_planner(state):
        # A plain question needs no plan: search once (or list the domains, when that is
        # what was asked), then answer. No LLM call is spent on deciding the obvious.
        if steps:
            return {"pending": None}
        if _ASKS_ABOUT_DOMAINS.search(state["question"]):
            return {"pending": {"tool": "list_domains", "args": {}}}
        args = {"query": state["question"], "domain": state.get("domain", "")}
        return {"pending": {"tool": "search_docs", "args": args}}

    action = _ask_planner(state)
    name, args = _to_call(action, state)

    already_done = any(s["tool"] == name and s["args"] == args for s in steps)
    if name == "finish" or already_done:
        if not steps:
            # The planner gave up before looking anything up: fall back to search.
            name, args = (
                "search_docs",
                {"query": state["question"], "domain": state.get("domain", "")},
            )
        else:
            return {"pending": None}
    return {"pending": {"tool": name, "args": args}}


_ABOUT_LOGS = re.compile(r"\blogs?\b|\banomal|\.log\b", re.IGNORECASE)


def _needs_planner(state: AgentState) -> bool:
    """Only requests that involve a log need the model to choose and order tools."""
    question = state["question"]
    return bool(state.get("attachment") or find_log_path(question) or _ABOUT_LOGS.search(question))


def _ask_planner(state: AgentState) -> Action:
    planner = PLANNER_PROMPT | get_llm(
        temperature=0.0, max_tokens=120, model=state.get("model") or None
    ).with_structured_output(Action, method="json_schema")
    history = "\n".join(
        f"{i}. {s['tool']}({s['args']}) -> {s['observation'][:200]}"
        for i, s in enumerate(state.get("steps", []), start=1)
    )
    question = state["question"]
    if state.get("attachment"):
        question += "\n(The user attached log text. Use analyze_log to inspect it.)"
    inputs = {
        "tools": describe_tools(),
        "domains": ", ".join(registry.ingested_domain_names(state.get("personal") or None))
        or "(none ingested)",
        "question": question,
        "history": history or "(none yet)",
    }
    for _ in range(2):  # one retry, then a safe default
        try:
            return planner.invoke(inputs)
        except Exception:  # noqa: BLE001 - malformed output from the model
            continue
    return Action(action="search_docs", query=state["question"])


def _to_call(action: Action, state: AgentState) -> tuple[str, dict]:
    """Turn the planner's flat JSON into (tool name, tool args), fixing obvious slips."""
    if action.action == "search_docs":
        return "search_docs", {
            "query": action.query.strip() or state["question"],
            "domain": state.get("domain") or action.domain.strip(),
        }
    if action.action == "analyze_log":
        if state.get("attachment"):
            return "analyze_log", {"log": ATTACHMENT}
        path = action.log.strip() or find_log_path(state["question"])
        if not path:  # nothing to analyse: treat as a documentation question
            return "search_docs", {"query": state["question"], "domain": state.get("domain", "")}
        return "analyze_log", {"log": path}
    if action.action == "list_domains" and not _ASKS_ABOUT_DOMAINS.search(state["question"]):
        # A small model sometimes picks this tool for any question it cannot place
        # ("who is ...?"). The listing is only an answer when the listing was asked for.
        return "search_docs", {"query": state["question"], "domain": state.get("domain", "")}
    return action.action, {}


_ASKS_ABOUT_DOMAINS = re.compile(
    r"\b(domains?|knowledge (?:base|areas?|packs?)|collections?|topics|"
    r"what (?:can|do) you (?:know|search|cover)|what (?:documents|sources) do you have)\b",
    re.IGNORECASE,
)


def act(state: AgentState) -> dict:
    call = state["pending"]
    name, args = call["tool"], dict(call["args"])
    write = get_stream_writer()

    attached = args.get("log") == ATTACHMENT  # text the user supplied: nothing read from disk
    reason = None if attached else needs_confirmation(name, args)
    if reason:
        # Pauses the graph here. The value passed to Command(resume=...) is
        # returned by interrupt() when the run is resumed.
        decision = interrupt({"tool": name, "args": args, "reason": reason})
        if not (decision or {}).get("approved"):
            write({"type": "tool_result", "tool": name, "summary": "denied by user"})
            return _step(name, args, DENIED, None)

    write({"type": "tool_call", "tool": name, "args": args})
    real_args = {"log": state["attachment"]} if attached else args
    if state.get("personal") and name in ("search_docs", "list_domains"):
        # Set here, in code - the planner cannot name whose files get searched.
        real_args = {**real_args, "personal": state["personal"]}
    try:
        message = TOOLS[name].invoke(
            {"type": "tool_call", "id": uuid.uuid4().hex, "name": name, "args": real_args}
        )
        observation, artifact = str(message.content), message.artifact
    except Exception as exc:  # noqa: BLE001 - a tool error is an observation, not a crash
        observation, artifact = f"Tool error: {exc}", None
    write({"type": "tool_result", "tool": name, "summary": _summarise(name, observation, artifact)})
    return _step(name, args, observation, artifact)


def _step(name: str, args: dict, observation: str, artifact: object) -> dict:
    return {
        "steps": [{"tool": name, "args": args, "observation": observation, "artifact": artifact}],
        "pending": None,
    }


def _summarise(name: str, observation: str, artifact: object) -> str:
    if name == "search_docs" and isinstance(artifact, list):
        return f"{len(artifact)} passages: " + ", ".join(h["citation"] for h in artifact)
    return observation[:600]


def respond(state: AgentState) -> dict:
    write = get_stream_writer()
    steps = state.get("steps", [])
    hits = collect_hits(steps)
    others = [s["observation"] for s in steps if s["tool"] != "search_docs"]

    mode = get_settings().general_knowledge  # may the model add its own knowledge?

    # Same relevance gate as plain RAG: documentation-only run + nothing relevant.
    threshold = get_settings().min_vector_score
    best = max((h.vector_score for h in hits), default=0.0)
    if not others and (not hits or (threshold > 0 and best < threshold)):
        if mode != "off":
            return _from_memory_only(state["question"], write, state.get("model") or None)
        write({"type": "token", "text": REFUSAL})
        return {"answer": REFUSAL, "citations": [], "refused": True, "origin": "none"}

    # Two cases need no LLM at all - answering them in code is instant and exact,
    # and leaves a small model nothing to embellish.
    text = None
    if steps and all(s["observation"] == DENIED for s in steps):
        text = "I did not read the file because permission was denied, so I cannot analyse it."
    elif steps and all(s["tool"] == "list_domains" for s in steps):
        text = steps[-1]["observation"]  # the registry listing IS the answer
    if text:
        write({"type": "token", "text": text})
        return {"answer": text, "citations": [], "refused": False, "origin": "tools"}

    # A log report already takes ~700 tokens of the context: leave room for it.
    context = hits[: get_settings().context_k - (1 if others else 0)]
    passages = f"DOCUMENTATION PASSAGES:\n{format_context(context)}" if context else ""
    observations = "\n\n".join(filter(None, [*others, passages]))
    model = state.get("model") or None
    # "always": ONE answer in which the model combines the passages with what it knows.
    combined = not others and mode == "always"
    prompt = COMBINED_ANSWER_PROMPT if combined else AGENT_ANSWER_PROMPT
    chain = prompt | get_llm(max_tokens=260 if combined else 300, model=model) | StrOutputParser()
    parts: list[str] = []
    for token in chain.stream({"observations": observations, "question": state["question"]}):
        parts.append(token)
        write({"type": "token", "text": token})
    raw = "".join(parts)

    if is_refusal(raw):
        # The passages looked relevant but did not contain the answer. In "always" the
        # model was already free to use its own knowledge, so this is final.
        if not others and mode == "fallback":
            write({"type": "token", "text": "\n\n"})
            return _from_memory_only(state["question"], write, model)
        return {"answer": REFUSAL, "citations": [], "refused": True, "origin": "none"}

    # Citations by code: a sentence a passage supports gets that passage's citation; a
    # sentence the model added from its own knowledge gets none. That also tells us where
    # the answer came from.
    text, citations, support = attribute(tidy(raw), context)
    origin = "documents"
    if combined and support < 1:
        origin = "documents+model" if citations else "model"
    return {"answer": text, "citations": citations, "refused": False, "origin": origin}


def _usable(raw: str) -> str:
    raw = raw.strip()
    unsure = is_refusal(raw) or raw.lower().startswith(DONT_KNOW.lower().rstrip("."))
    return "" if not raw or unsure else tidy(raw)


def _recall(question: str, write, max_tokens: int, model: str | None = None) -> str:
    """What the model knows by itself, streamed; '' when it says it does not know."""
    chain = GENERAL_PROMPT | get_llm(max_tokens=max_tokens, model=model) | StrOutputParser()
    parts: list[str] = []
    for token in chain.stream({"question": question}):
        parts.append(token)
        write({"type": "token", "text": token})
    return _usable("".join(parts))


def _from_memory_only(question: str, write, model: str | None = None) -> dict:
    """No answer in the documents: let the model use its own memory - and say so."""
    recalled = _recall(question, write, max_tokens=220, model=model)
    if not recalled:
        return {"answer": REFUSAL, "citations": [], "refused": True, "origin": "none"}
    return {"answer": recalled, "citations": [], "refused": False, "origin": "model"}


def collect_hits(steps: list[Step]) -> list[Hit]:
    """Best passages across all searches, de-duplicated, capped to fit the context."""
    best: dict[str, dict] = {}
    for step in steps:
        if step["tool"] == "search_docs" and isinstance(step["artifact"], list):
            for h in step["artifact"]:
                if h["chunk_id"] not in best or h["score"] > best[h["chunk_id"]]["score"]:
                    best[h["chunk_id"]] = h
    ranked = sorted(best.values(), key=lambda h: h["score"], reverse=True)[:MAX_PASSAGES]
    return [Hit(**{k: v for k, v in h.items() if k != "citation"}) for h in ranked]


# --------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------
def build_graph(checkpointer=None):
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_node("respond", respond)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges(
        "plan", lambda s: "act" if s.get("pending") else "respond", ["act", "respond"]
    )
    graph.add_edge("act", "plan")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


# One in-process checkpointer: it is what lets a paused (interrupted) run be
# resumed by a later HTTP request. Single-process only - see README roadmap.
_GRAPH = build_graph(MemorySaver())


def run_agent(
    question: str,
    domain: str = "",
    attachment: str = "",
    thread_id: str | None = None,
    personal: str = "",
    model: str = "",
) -> Iterator[dict]:
    """Run the agent, yielding events: tool_call, tool_result, token, confirm, final."""
    thread_id = thread_id or uuid.uuid4().hex
    state: AgentState = {
        "question": question,
        "domain": domain,
        "attachment": attachment,
        "personal": personal,
        "model": model,
        "steps": [],
    }
    yield from _drive(state, thread_id)


def resume_agent(thread_id: str, approved: bool) -> Iterator[dict]:
    """Continue a run that paused for confirmation."""
    config = {"configurable": {"thread_id": thread_id}}
    if not _GRAPH.get_state(config).next:
        yield {"type": "error", "detail": "nothing to resume for this thread_id"}
        return
    yield from _drive(Command(resume={"approved": approved}), thread_id)


def _drive(graph_input, thread_id: str) -> Iterator[dict]:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 3 * MAX_STEPS + 5}
    for mode, chunk in _GRAPH.stream(graph_input, config, stream_mode=["custom", "updates"]):
        if mode == "custom":
            yield chunk
        elif "__interrupt__" in chunk:
            yield {"type": "confirm", "thread_id": thread_id, **chunk["__interrupt__"][0].value}
            return
    final = _GRAPH.get_state(config).values
    yield {
        "type": "final",
        "thread_id": thread_id,
        "answer": final.get("answer", ""),
        "citations": final.get("citations", []),
        "refused": final.get("refused", False),
        "origin": final.get("origin", "none"),
        "model": final.get("model") or get_settings().gen_model,
        "sources": [h.to_dict() for h in collect_hits(final.get("steps", []))],
        "steps": [{"tool": s["tool"], "args": s["args"]} for s in final.get("steps", [])],
    }


def ask(question: str, domain: str = "", attachment: str = "", auto_approve: bool = False) -> dict:
    """Blocking convenience wrapper (CLI, tests, evals): returns the final event."""
    events = run_agent(question, domain, attachment)
    while True:
        last = next(iter(deque(events, maxlen=1)), None)  # drain the stream, keep the last event
        if last and last["type"] == "confirm":
            events = resume_agent(last["thread_id"], approved=auto_approve)
            continue
        return last or {"type": "error", "detail": "no events"}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Ask the agent (interactive confirmation).")
    parser.add_argument("question")
    parser.add_argument("--domain", default="")
    args = parser.parse_args()

    events = run_agent(args.question, args.domain)
    while events is not None:
        pending = None
        for event in events:
            if event["type"] == "tool_call":
                print(f"\n[tool] {event['tool']}({event['args']})")
            elif event["type"] == "tool_result":
                print(f"[result] {event['summary'][:300]}\n")
            elif event["type"] == "token":
                print(event["text"], end="", flush=True)
            elif event["type"] == "confirm":
                pending = event
            elif event["type"] == "final" and event["citations"]:
                print("\n\nSources:", ", ".join(event["citations"]))
        events = None
        if pending:
            reply = input(f"\n[confirm] {pending['reason']} Allow? [y/N] ")
            events = resume_agent(pending["thread_id"], reply.strip().lower() == "y")
    print()


if __name__ == "__main__":
    main()
