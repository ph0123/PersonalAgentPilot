"""Streamlit chat UI - a thin client of the API (it imports nothing from papilot).

python scripts/run_ui.py        # HTTPS, https://localhost:8501

Unlike the simple chat page at https://localhost:8000/, this one shows HOW an answer
was produced: every tool call, the retrieved passages with their scores, where the
answer came from and how long each step took.
"""

from __future__ import annotations

import json
import os
import ssl
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import streamlit as st

API = os.environ.get("API_BASE_URL", "https://localhost:8000").rstrip("/")
# The API's certificate is signed by a local authority (storage/certs/ca.pem) that no
# system trusts by default. Trust exactly that file - never switch verification off.
_CA = Path(os.environ.get("API_CA_CERT") or Path(__file__).parents[1] / "storage/certs/ca.pem")
VERIFY: ssl.SSLContext | bool = True
if API.startswith("https://") and _CA.exists():
    VERIFY = ssl.create_default_context(cafile=str(_CA))
TIMEOUT = httpx.Timeout(600, connect=5)  # CPU inference on a small box is slow, not broken
REFRESH_EARLY_S = 60

st.set_page_config(page_title="PersonalAgentPilot", page_icon="🛰️", layout="centered")
state = st.session_state
state.setdefault("tokens", None)  # access + refresh token after a login
state.setdefault("api_key", "")  # alternative: an API key pasted by the user
state.setdefault("messages", [])  # {"role", "content", "tools": [...], "sources": [...]}
state.setdefault("pending", None)  # a paused run waiting for Approve / Deny
state.setdefault("notice", "")  # shown above the sign-in form (e.g. "session expired")


# --------------------------------------------------------------------------
# session: access token (15 min) + refresh token (60 min)
# --------------------------------------------------------------------------
def remember(body: dict) -> None:
    state.tokens = {**body, "access_until": time.time() + body["expires_in"]}


def signed_in() -> bool:
    return bool(state.tokens or state.api_key)


def refresh_tokens() -> bool:
    """Swap the refresh token for a new pair (the old pair stops working). False = session over."""
    if not state.tokens:
        return False
    r = httpx.post(
        f"{API}/auth/refresh",
        json={"refresh_token": state.tokens["refresh_token"]},
        timeout=10,
        verify=VERIFY,
    )
    if r.status_code == 200:
        remember(r.json())
        return True
    state.tokens = None
    return False


def auth_headers() -> dict:
    """Credentials for one request; swaps the token pair shortly before it expires."""
    if state.api_key:
        return {"X-API-Key": state.api_key}
    if state.tokens and time.time() > state.tokens["access_until"] - REFRESH_EARLY_S:
        refresh_tokens()
    return {"Authorization": f"Bearer {state.tokens['access_token']}"} if state.tokens else {}


def call(method: str, path: str, **kwargs) -> httpx.Response:
    """One API request. A 401 on the access token -> refresh once and retry; only when the
    refresh itself fails is the session over (the caller then shows the sign-in form)."""
    kwargs.setdefault("timeout", 30)
    response = httpx.request(method, API + path, headers=auth_headers(), verify=VERIFY, **kwargs)
    if response.status_code == 401 and not state.api_key and refresh_tokens():
        response = httpx.request(
            method, API + path, headers=auth_headers(), verify=VERIFY, **kwargs
        )
    return response


def sign_out() -> None:
    if state.tokens:
        httpx.post(f"{API}/auth/logout", headers=auth_headers(), timeout=10, verify=VERIFY)
    state.tokens, state.api_key, state.messages, state.pending = None, "", [], None


def sse(path: str, payload: dict) -> Iterator[dict]:
    """POST and yield the server-sent events as dicts (refresh + retry once on a 401)."""
    for attempt in (1, 2):
        with httpx.stream(
            "POST", API + path, json=payload, headers=auth_headers(), timeout=TIMEOUT, verify=VERIFY
        ) as r:
            if r.status_code == 401 and attempt == 1 and not state.api_key and refresh_tokens():
                continue
            if r.status_code != 200:
                r.read()
                if r.status_code == 401:
                    state.tokens = None
                    yield {"type": "error", "detail": "Your session has expired - sign in again."}
                else:
                    yield {"type": "error", "detail": f"HTTP {r.status_code}: {r.text[:300]}"}
                return
            for line in r.iter_lines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])
            return


ORIGINS = {
    "documents": "📚 from the indexed documents",
    "documents+model": "📚 from the documents  +  🧠 the model's own knowledge (unverified)",
    "model": "🧠 the model's own knowledge - not in the documents, unverified",
    "tools": "🔧 from a tool result",
    "none": "∅ no answer found",
}


def render_extras(message: dict) -> None:
    """The flow behind an answer: steps with timings, then the passages used."""
    if message.get("origin") or message.get("seconds"):
        took = f" · {message['seconds']:.0f} s" if message.get("seconds") else ""
        which = f" · `{message['model']}`" if message.get("model") else ""
        st.caption(ORIGINS.get(message.get("origin", ""), "") + took + which)
    if message.get("tools"):
        with st.expander(f"Flow: {len(message['tools'])} step(s)"):
            for number, t in enumerate(message["tools"], start=1):
                took = f" · {t['seconds']:.1f} s" if "seconds" in t else ""
                st.markdown(f"**{number}. {t['tool']}**{took} `{json.dumps(t['args'])[:300]}`")
                st.code(t.get("summary", ""), language=None)
    if message.get("sources"):
        with st.expander(f"Retrieved passages ({len(message['sources'])})"):
            for s in message["sources"]:
                st.markdown(f"**{s['citation']}** · score {s['score']:.2f}")
                st.caption(" ".join(s["text"].split())[:500] + "…")


def consume(events: Iterator[dict], message: dict) -> None:
    """Render one agent run (or its continuation) into the current chat bubble."""
    started = message.setdefault("started", time.time())
    step_started = time.time()
    status = st.status("Thinking…", expanded=False)
    placeholder = st.empty()
    text = ""
    for event in events:
        kind = event["type"]
        if kind == "tool_call":
            status.update(label=f"Running {event['tool']}…")
            message["tools"].append({"tool": event["tool"], "args": event["args"]})
            step_started = time.time()
        elif kind == "tool_result":
            took = time.time() - step_started
            if message["tools"] and "summary" not in message["tools"][-1]:
                message["tools"][-1].update(summary=event["summary"], seconds=took)
            else:  # e.g. "denied by user": no tool_call preceded it
                message["tools"].append({"tool": event["tool"], "args": {}, **event})
            status.write(f"**{event['tool']}** ({took:.1f} s) → {event['summary'][:200]}")
        elif kind == "token":
            status.update(label="Writing answer…")
            text += event["text"]
            placeholder.markdown(text + "▌")
        elif kind == "confirm":
            state.pending = {**event, "message": message}
            status.update(label="Waiting for your approval", state="complete")
            return
        elif kind == "final":
            message["content"] = event["answer"]  # citations expanded server-side
            message["sources"] = event["sources"]
            message["origin"] = event.get("origin", "")
            message["model"] = event.get("model", "")
        elif kind == "error":
            message["content"] = f"⚠️ {event['detail']}"
    message["seconds"] = time.time() - started
    status.update(label=f"Done in {message['seconds']:.0f} s", state="complete")
    placeholder.markdown(message["content"])
    render_extras(message)
    state.messages.append(message)


# --------------------------------------------------------------------------
# sidebar: sign in, domain, log attachment
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("🛰️ PersonalAgentPilot")
    try:
        health = httpx.get(f"{API}/health", timeout=5, verify=VERIFY).json()
        llm = health["llm"]
        model_state = "✅" if llm["ok"] else "❌ " + llm["detail"]
        st.caption(f"API ✅ · model `{llm['model']}` {model_state}")
    except (httpx.HTTPError, ValueError):
        st.error(f"API not reachable at {API}. Start it with:\n\n`python -m papilot.serve`")
        st.stop()

    if not signed_in():
        if state.notice:
            st.warning(state.notice)
            state.notice = ""
        tab_login, tab_key = st.tabs(["Log in", "I have an API key"])
        with tab_login, st.form("login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in") and username and password:
                r = httpx.post(
                    f"{API}/auth/token",  # OAuth2 password flow
                    data={"grant_type": "password", "username": username, "password": password},
                    timeout=10,
                    verify=VERIFY,
                )
                if r.status_code == 200:
                    remember(r.json())
                    st.rerun()
                else:
                    st.error(r.json().get("detail", "login failed"))
        with tab_key, st.form("key"):
            pasted = st.text_input("API key", type="password", placeholder="pp_…")
            if st.form_submit_button("Use key") and pasted:
                state.api_key = pasted.strip()
                st.rerun()
        st.stop()

    me = call("GET", "/auth/me")
    if me.status_code != 200:
        # the refresh was already tried inside call(): the session is really over
        state.tokens, state.api_key = None, ""
        state.notice = "Your session has expired - please sign in again."
        st.rerun()
    me = me.json()
    r = call("GET", "/domains")
    ready = [d for d in r.json() if d["ingested"]]
    st.caption(f"Signed in as **{me['username']}** · role `{me['role']}`")
    domain = st.selectbox("Domain", ["(all)"] + [d["name"] for d in ready])
    offered = call("GET", "/models").json()
    model = st.selectbox("Model", offered["models"], disabled=len(offered["models"]) < 2)
    for d in ready:
        st.caption(f"**{d['name']}** — {d['chunks']} chunks")
    if not ready:
        st.warning("No domain ingested yet: `python scripts/ingest.py --domain protocols`")
    upload = st.file_uploader("Attach a log file (optional)", type=["log", "txt"])

    with st.expander("📎 My files (only you can search them)"):
        mine = st.file_uploader(
            "PDF, Word, text, HTML - or images (stored, not searchable)",
            type=["pdf", "docx", "txt", "md", "html", "png", "jpg", "jpeg", "gif", "webp", "bmp"],
            accept_multiple_files=True,
            key="my_files",
        )
        if st.button("Add to my files") and mine:
            with st.spinner("Indexing…"):
                r = call(
                    "POST",
                    "/files",
                    files=[("files", (f.name, f.getvalue())) for f in mine],
                    timeout=TIMEOUT,
                )
            if r.status_code == 201:
                done = r.json()
                st.success(
                    f"Indexed: {', '.join(done['indexed']) or '-'} · "
                    f"stored only: {', '.join(done['stored_only']) or '-'}"
                )
                if done.get("no_text"):
                    st.warning(f"No readable text found in: {', '.join(done['no_text'])}")
            else:
                st.error(r.json().get("detail", f"HTTP {r.status_code}"))
        listed = call("GET", "/files")
        for f in listed.json() if listed.status_code == 200 else []:
            st.caption(f"{f['name']} · {'searchable' if f['searchable'] else 'stored only'}")

    if me["role"] == "admin":
        with st.expander("➕ Add documents to the shared knowledge base (admin)"):
            st.caption("PDF, Word, text. Indexed into the chosen domain, for every user.")
            target = st.text_input("Domain", value="mydocs", help="a-z, 0-9, _ ; created if new")
            new_docs = st.file_uploader(
                "Files", type=["pdf", "docx", "txt", "md", "html"], accept_multiple_files=True
            )
            if st.button("Add and index") and new_docs:
                with st.spinner("Indexing… (about 7 chunks per second)"):
                    r = call(
                        "POST",
                        "/documents",
                        data={"domain": target.strip()},
                        files=[("files", (d.name, d.getvalue())) for d in new_docs],
                        timeout=TIMEOUT,
                    )
                if r.status_code == 201:
                    done = r.json()
                    st.success(
                        f"Added {len(done['added'])} file(s): '{done['domain']}' now has "
                        f"{done['chunks']} chunks. You can ask about them right away."
                    )
                else:
                    st.error(r.json().get("detail", f"HTTP {r.status_code}"))
    if st.button("Clear chat"):
        state.messages, state.pending = [], None
        st.rerun()
    if st.button("Sign out"):
        sign_out()
        st.rerun()

# --------------------------------------------------------------------------
# chat
# --------------------------------------------------------------------------
for past in state.messages:
    with st.chat_message(past["role"]):
        st.markdown(past["content"])
        render_extras(past)

if state.pending:
    pending = state.pending
    with st.chat_message("assistant"):
        st.warning(f"**Approval needed.** {pending['reason']}")
        approve, deny = st.columns(2)
        approved, denied = approve.button("✅ Approve"), deny.button("❌ Deny")
        decision = True if approved else False if denied else None
        if decision is not None:
            state.pending = None
            consume(
                sse("/chat/resume", {"thread_id": pending["thread_id"], "approved": decision}),
                pending["message"],
            )
            st.rerun()
    st.stop()

if question := st.chat_input("Ask about SIP, RTP, MQTT… or attach a log and ask what is wrong"):
    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        payload = {
            "question": question,
            "domain": "" if domain == "(all)" else domain,
            "model": model,
            "log_text": upload.getvalue().decode("utf-8", errors="replace") if upload else "",
        }
        consume(
            sse("/chat", payload),
            {"role": "assistant", "content": "", "tools": [], "sources": []},
        )
    if state.pending:
        st.rerun()
