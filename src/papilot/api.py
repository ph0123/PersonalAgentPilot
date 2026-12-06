"""FastAPI service: authenticated, streaming access to the agent.

    python -m papilot.serve          # HTTPS, https://localhost:8000

Nothing needed:  GET /  (web chat page), /openapi (API page), /health, /ca.crt
Login:           POST /auth/token (OAuth2 form) | /auth/login (JSON) -> access + refresh token
                 POST /auth/refresh -> new pair, old pair invalid;  POST /auth/logout
Any user:        GET /auth/me, GET /domains, GET /models, POST /chat, POST /chat/resume,
                 GET/POST/DELETE /files  (your own uploaded files, searched for you only)
Admin only:      /users (list, create, change), /auth/keys (API keys), POST /ingest, /documents

"Any user" and the last two admin routes accept an access token or an API key; managing
users and keys takes an access token (a person who logged in).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from papilot import auth, knowledge, registry, tls
from papilot.agent import resume_agent, run_agent
from papilot.auth import User
from papilot.config import get_settings
from papilot.llm import check_llm, selectable_models
from papilot.logging_setup import request_id, setup_logging

log = logging.getLogger("papilot.api")

# thread_id -> user id. A paused run may only be resumed by the user who started it.
_thread_owner: dict[str, int] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging(get_settings().log_level)
    auth.bootstrap_admin()
    log.info("startup", extra={"llm": check_llm()})
    yield


DESCRIPTION = """
Local, multi-domain agentic RAG assistant.

**To try a route here:** click **Authorize**, enter your username and password under
*OAuth2PasswordBearer* (leave `client_id` and `client_secret` empty), then *Authorize* and *Close*.
Every request you send from this page then carries your access token (valid 15 minutes;
when it expires, Authorize again). Role `user` may chat; role `admin` may also manage users,
API keys and documents.

Tired of the browser's certificate warning? Download [`/ca.crt`](/ca.crt) and import it as a
trusted root certificate.

Just want to chat? Open [the chat page](/).

Programs use an API key instead: an admin creates one with `POST /auth/keys`, then the
program sends it as the `X-API-Key` header.
"""

WEB_DIR = Path(__file__).parent / "web"
# The chat page may only load its own script and style and talk to this server: even if
# text from a document or from the model contained markup, it could not run or phone home.
WEB_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}

DOCS_URL = "/openapi"  # the interactive page; the raw document is /openapi.json

# The page itself is open, like a login screen: it shows which routes exist, nothing
# more. Every route that does or returns anything demands a login - on this page that
# is the "Authorize" button (OAuth2 password flow).
app = FastAPI(
    title="PersonalAgentPilot",
    version="0.1.0",
    description=DESCRIPTION,
    lifespan=lifespan,
    docs_url=DOCS_URL,
    redoc_url=None,
    openapi_url="/openapi.json",
)


app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Give every request an id, and log method/path/status/latency as JSON."""
    rid = uuid.uuid4().hex[:12]
    request_id.set(rid)
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    log.info(
        "request",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "ms": round((time.perf_counter() - started) * 1000, 1),  # time to first byte
            "key": getattr(request.state, "key_prefix", ""),
        },
    )
    return response


def api_user(request: Request, user: User = Depends(auth.current_user)) -> User:
    # For the access log: the key's public prefix (never the key), or who logged in.
    request.state.key_prefix = user.key_prefix or f"login:{user.username}"
    return user


# --------------------------------------------------------------------------
# schemas
# --------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=20, max_length=4096)


class UserCreate(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    password: str = Field(min_length=8, max_length=256)
    role: Literal["user", "admin"] = "user"


class UserUpdate(BaseModel):
    """Only the fields you send are changed."""

    role: Literal["user", "admin"] | None = None
    disabled: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=256)


class KeyRequest(BaseModel):
    name: str = Field(default="default", max_length=60)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    domain: str = Field(default="", max_length=64)
    log_text: str = Field(default="", max_length=500_000, description="optional attached log")
    model: str = Field(default="", max_length=80, description="one of GET /models; empty = default")


class ResumeRequest(BaseModel):
    thread_id: str = Field(min_length=8, max_length=64)
    approved: bool


class IngestRequest(BaseModel):
    domain: str = Field(pattern=r"^[a-z0-9_]{1,64}$")
    collect: bool = True


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.get("/health", tags=["public"])
def health() -> dict:
    return {"status": "ok", "llm": check_llm()}


@app.get("/ca.crt", tags=["public"])
def ca_certificate() -> FileResponse:
    """Download the local certificate authority that signed this server's HTTPS certificate.

    Import it into the browser / operating system as a *trusted root* and the certificate
    warning disappears. It is public information (no private key is in it, and the
    authority's private key no longer exists), so this route needs no login.
    """
    ca = tls.cert_files().ca
    if not ca.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "this server runs without a certificate")
    return FileResponse(
        ca, media_type="application/x-x509-ca-cert", filename="papilot-local-ca.crt"
    )


@app.get("/", include_in_schema=False)
def web_chat() -> FileResponse:
    """The simple chat page: sign in, ask, read the answer. It is a client of this API."""
    return FileResponse(WEB_DIR / "index.html", media_type="text/html", headers=WEB_HEADERS)


@app.get("/docs", include_in_schema=False)
def old_docs_address() -> RedirectResponse:
    return RedirectResponse(DOCS_URL)


@app.post("/auth/token", tags=["auth"])
def token(request: Request, form: OAuth2PasswordRequestForm = Depends()) -> dict:
    """OAuth2 password flow (RFC 6749, 4.3): form-encoded username + password -> tokens.

    Returns an access token (15 min) and a refresh token (60 min). This is the endpoint
    the **Authorize** button and any standard OAuth2 client use.
    """
    return auth.issue_tokens(auth.login(request, form.username, form.password))


@app.post("/auth/login", tags=["auth"])
def login(body: LoginRequest, request: Request) -> dict:
    """The same login with a JSON body - convenient for scripts."""
    return auth.issue_tokens(auth.login(request, body.username, body.password))


@app.post("/auth/refresh", tags=["auth"])
def refresh(body: RefreshRequest) -> dict:
    """Swap a refresh token for a new access + refresh pair.

    The old pair is written to `jwt_invalid` and stops working immediately, so a
    refresh token can be used exactly once.
    """
    tokens = auth.rotate_tokens(body.refresh_token)
    if tokens is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "invalid, expired or already used refresh token"
        )
    return tokens


@app.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT, tags=["auth"])
def logout(claims: dict = Depends(auth.access_claims)) -> None:
    """Withdraw this access token and its refresh token."""
    auth.end_session(claims)


@app.get("/auth/me", tags=["auth"])
def me(user: User = Depends(api_user)) -> dict:
    """Who am I, and with which role - as the database says right now."""
    return {"username": user.username, "role": user.role}


# --- users: admin only ----------------------------------------------------------
def _user_view(user: User) -> dict:
    return {"username": user.username, "role": user.role, "disabled": user.disabled}


@app.get("/users", tags=["admin"])
def list_users(_: User = Depends(auth.admin_from_jwt)) -> list[dict]:
    return [_user_view(u) for u in auth.list_users()]


@app.post("/users", status_code=status.HTTP_201_CREATED, tags=["admin"])
def create_user(body: UserCreate, _: User = Depends(auth.admin_from_jwt)) -> dict:
    try:
        return _user_view(auth.create_user(body.username, body.password, body.role))
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@app.patch("/users/{username}", tags=["admin"])
def update_user(username: str, body: UserUpdate, _: User = Depends(auth.admin_from_jwt)) -> dict:
    """Change role, disable/enable, or set a new password (admin only)."""
    try:
        return _user_view(auth.update_user(username, body.role, body.disabled, body.password))
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


# --- API keys (for programs): admin only ------------------------------------------
@app.post("/auth/keys", status_code=status.HTTP_201_CREATED, tags=["admin"])
def create_key(body: KeyRequest, user: User = Depends(auth.admin_from_jwt)) -> dict:
    created = auth.create_api_key(user.id, body.name)
    return {**created, "note": "Store this key now - it cannot be shown again."}


@app.get("/auth/keys", tags=["admin"])
def list_keys(user: User = Depends(auth.admin_from_jwt)) -> list[dict]:
    return auth.list_api_keys(user.id)


@app.delete("/auth/keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["admin"])
def revoke_key(key_id: int, user: User = Depends(auth.admin_from_jwt)) -> None:
    if not auth.revoke_api_key(user.id, key_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such active key")


@app.get("/domains", tags=["assistant"])
def domains(user: User = Depends(api_user)) -> list[dict]:
    """The shared domains, plus the caller's own personal one - never anyone else's."""
    mine = registry.personal_domain(user.id)
    return [d.to_dict() for d in registry.list_domains() if registry.visible(d.name, mine)]


@app.get("/models", tags=["assistant"])
def models(_: User = Depends(api_user)) -> dict:
    """The models you may choose for a question (`model` in POST /chat)."""
    available = selectable_models()
    return {"default": available[0], "models": available}


@app.post("/chat", tags=["assistant"])
def chat(body: ChatRequest, user: User = Depends(api_user)) -> StreamingResponse:
    thread_id = uuid.uuid4().hex
    _thread_owner[thread_id] = user.id
    mine = registry.personal_domain(user.id)  # their uploaded files are searched too
    domain = body.domain if registry.visible(body.domain, mine) else ""
    if body.model and body.model not in selectable_models():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "unknown model - see GET /models")
    events = run_agent(body.question, domain, body.log_text, thread_id, mine, body.model)
    return _sse(events, thread_id)


@app.post("/chat/resume", tags=["assistant"])
def chat_resume(body: ResumeRequest, user: User = Depends(api_user)) -> StreamingResponse:
    if _thread_owner.get(body.thread_id) != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no paused run with this thread_id")
    return _sse(resume_agent(body.thread_id, body.approved), body.thread_id)


# --- the caller's own files (any user) ---------------------------------------------
@app.get("/files", tags=["assistant"])
def my_files(user: User = Depends(api_user)) -> list[dict]:
    """The files in your personal folder."""
    return knowledge.list_personal_files(registry.personal_domain(user.id))


@app.post("/files", status_code=status.HTTP_201_CREATED, tags=["assistant"])
def upload_my_files(
    files: list[UploadFile] = File(..., description="PDF, Word, text, HTML - or images"),
    user: User = Depends(api_user),
) -> dict:
    """Put files into your personal folder (`data/domains/user_<id>/raw/manual/`).

    Documents are indexed at once and searched for **you only**. Images are kept but
    not searchable: the text model cannot read pictures.
    """
    try:
        payload = [(f.filename or "", f.file.read(knowledge.MAX_FILE_BYTES + 1)) for f in files]
        return knowledge.add_personal_files(payload, registry.personal_domain(user.id))
    except knowledge.KnowledgeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@app.delete("/files/{name}", tags=["assistant"])
def delete_my_file(name: str, user: User = Depends(api_user)) -> dict:
    try:
        return knowledge.delete_personal_file(registry.personal_domain(user.id), name)
    except knowledge.KnowledgeError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc


@app.post("/ingest", tags=["admin"])
def ingest_domain(body: IngestRequest, _: User = Depends(auth.current_admin)) -> dict:
    """Synchronous on purpose (POC): the request returns when indexing is done."""
    from papilot.collect import collect
    from papilot.ingest import ingest

    try:
        failures = len(collect(body.domain)["failures"]) if body.collect else 0
        return {**ingest(body.domain), "download_failures": failures}
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc


@app.post("/documents", status_code=status.HTTP_201_CREATED, tags=["admin"])
def upload_documents(
    files: list[UploadFile] = File(..., description="PDF, DOCX, TXT, MD or HTML files"),
    domain: str = Form(default=knowledge.DEFAULT_DOMAIN),
    _: User = Depends(auth.current_admin),
) -> dict:
    """Add documents to a domain and re-index it. The new knowledge is live on return.

    Admin only: whoever can add documents controls what the assistant says.
    """
    try:
        # read(limit + 1): never buffer more than the cap, yet still detect "too big"
        payload = [(f.filename or "", f.file.read(knowledge.MAX_FILE_BYTES + 1)) for f in files]
        result = knowledge.add_documents(payload, domain)
    except knowledge.KnowledgeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return {k: result[k] for k in ("domain", "chunks", "added")}


# --------------------------------------------------------------------------
# server-sent events
# --------------------------------------------------------------------------
def _sse(events: Iterator[dict], thread_id: str) -> StreamingResponse:
    rid = request_id.get()

    def stream() -> Iterator[str]:
        started = time.perf_counter()
        outcome = "error"
        try:
            for event in events:
                outcome = event["type"]
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001 - the stream must end with a readable event
            log.exception("chat failed", extra={"rid": rid})
            detail = {"type": "error", "detail": f"{type(exc).__name__}: {exc}"}
            yield f"event: error\ndata: {json.dumps(detail)}\n\n"
        finally:
            if outcome != "confirm":  # a paused run stays resumable; anything else is over
                _thread_owner.pop(thread_id, None)
            log.info(
                "chat done",
                extra={
                    "rid": rid,
                    "outcome": outcome,
                    "ms": round((time.perf_counter() - started) * 1000),
                },
            )

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
