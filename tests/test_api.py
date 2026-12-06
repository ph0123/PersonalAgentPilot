"""Auth and API behaviour through FastAPI's TestClient (agent and Ollama faked)."""

import sqlite3
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from papilot import api, auth


@pytest.fixture
def client(sandbox, monkeypatch):
    monkeypatch.setattr(api, "check_llm", lambda: {"ok": True, "model": "fake", "detail": "ready"})
    with TestClient(api.app) as c:  # runs the lifespan: bootstraps the admin from env
        yield c


def login(client, username="admin", password="admin-password-1") -> dict:
    r = client.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def new_key(client, bearer) -> dict:
    r = client.post("/auth/keys", json={"name": "test"}, headers=bearer)
    assert r.status_code == 201
    return r.json()


def test_health_is_public(client):
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize(
    "path,method",
    [("/domains", "get"), ("/chat", "post"), ("/chat/resume", "post"), ("/ingest", "post")],
)
def test_functional_routes_reject_missing_and_bad_keys(client, path, method):
    assert getattr(client, method)(path).status_code == 401
    assert getattr(client, method)(path, headers={"X-API-Key": "pp_dead_beef"}).status_code == 401


def test_wrong_password_and_unknown_user_look_identical(client):
    a = client.post("/auth/login", json={"username": "admin", "password": "nope-nope"})
    b = client.post("/auth/login", json={"username": "ghost", "password": "nope-nope"})
    assert a.status_code == b.status_code == 401
    assert a.json() == b.json()


def test_login_key_lifecycle(client):
    bearer = login(client)
    created = new_key(client, bearer)
    key = created["key"]
    assert key.startswith("pp_") and len(key) > 40

    assert client.get("/domains", headers={"X-API-Key": key}).status_code == 200

    listed = client.get("/auth/keys", headers=bearer).json()
    assert listed[0]["prefix"].endswith("...") and key not in str(listed)  # never shown again

    assert client.delete(f"/auth/keys/{created['id']}", headers=bearer).status_code == 204
    assert client.get("/domains", headers={"X-API-Key": key}).status_code == 401  # revoked


def test_only_hashes_are_stored(client):
    key = new_key(client, login(client))["key"]
    raw = auth.get_settings().auth_db.read_bytes()
    assert key.encode() not in raw
    assert b"admin-password-1" not in raw
    assert b"$argon2id$" in raw


def test_key_routes_need_a_login_token_not_an_api_key(client):
    key = new_key(client, login(client))["key"]
    assert client.get("/auth/keys", headers={"X-API-Key": key}).status_code == 401
    assert client.get("/auth/keys", headers={"Authorization": "Bearer junk"}).status_code == 401


def test_ingest_is_admin_only(client):
    auth.create_user("alice", "alice-password-1")
    alice = login(client, "alice", "alice-password-1")
    r = client.post("/ingest", json={"domain": "protocols"}, headers=alice)
    assert r.status_code == 403

    admin_key = new_key(client, login(client))["key"]
    r = client.post("/ingest", json={"domain": "nope"}, headers={"X-API-Key": admin_key})
    assert r.status_code == 404  # authorised, but no such pack
    r = client.post("/ingest", json={"domain": "../etc"}, headers={"X-API-Key": admin_key})
    assert r.status_code == 422  # rejected by validation before touching the filesystem


def test_disabled_user_loses_access_immediately(client):
    auth.create_user("bob", "bob-password-12", role="admin")
    bearer = login(client, "bob", "bob-password-12")
    key = new_key(client, bearer)["key"]
    auth.set_disabled("bob", True)
    assert client.get("/domains", headers={"X-API-Key": key}).status_code == 401
    assert client.get("/domains", headers=bearer).status_code == 401
    r = client.post("/auth/login", json={"username": "bob", "password": "bob-password-12"})
    assert r.status_code == 401


def test_repeated_failed_logins_are_throttled(client):
    for _ in range(auth.MAX_FAILURES):
        client.post("/auth/login", json={"username": "admin", "password": "wrong-wrong"})
    r = client.post("/auth/login", json={"username": "admin", "password": "admin-password-1"})
    assert r.status_code == 429  # even the right password is refused while locked
    assert 0 < int(r.headers["Retry-After"]) <= auth.LOCKOUT_S


def test_lockout_lasts_five_minutes_from_the_fifth_failure(client, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: now[0])
    login = lambda pw: client.post("/auth/login", json={"username": "admin", "password": pw})  # noqa: E731
    for _ in range(auth.MAX_FAILURES - 1):
        assert login("wrong-wrong").status_code == 401
    now[0] += 3600  # failures do not expire by themselves ...
    assert login("wrong-wrong").status_code == 401  # ... this 5th one locks
    now[0] += auth.LOCKOUT_S - 1
    assert login("admin-password-1").status_code == 429
    now[0] += 2
    assert login("admin-password-1").status_code == 200  # lock over


def test_a_successful_login_resets_the_failure_count(client):
    login = lambda pw: client.post("/auth/login", json={"username": "admin", "password": pw})  # noqa: E731
    for _ in range(auth.MAX_FAILURES - 1):
        login("wrong-wrong")
    assert login("admin-password-1").status_code == 200
    assert login("wrong-wrong").status_code == 401  # counting starts again, no lock


def test_chat_streams_agent_events_as_sse(client, monkeypatch):
    def fake_agent(question, domain, log_text, thread_id, *_):
        yield {"type": "tool_call", "tool": "search_docs", "args": {"query": question}}
        yield {"type": "token", "text": "Hello"}
        yield {"type": "final", "thread_id": thread_id, "answer": "Hello", "citations": []}

    monkeypatch.setattr(api, "run_agent", fake_agent)
    key = new_key(client, login(client))["key"]
    r = client.post("/chat", json={"question": "hi"}, headers={"X-API-Key": key})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-request-id"]
    assert r.text.count("event: ") == 3
    assert 'event: final\ndata: {"type": "final"' in r.text


def test_agent_crash_becomes_an_error_event_not_a_broken_stream(client, monkeypatch):
    def broken(*args):
        yield {"type": "token", "text": "partial"}
        raise RuntimeError("ollama went away")

    monkeypatch.setattr(api, "run_agent", broken)
    key = new_key(client, login(client))["key"]
    r = client.post("/chat", json={"question": "hi"}, headers={"X-API-Key": key})
    assert "event: error" in r.text and "ollama went away" in r.text


def test_paused_run_can_only_be_resumed_by_its_owner(client, monkeypatch):
    def pausing(question, domain, log_text, thread_id, *_):
        yield {
            "type": "confirm",
            "thread_id": thread_id,
            "tool": "analyze_log",
            "args": {},
            "reason": "read file",
        }

    monkeypatch.setattr(api, "run_agent", pausing)
    monkeypatch.setattr(
        api, "resume_agent", lambda tid, ok: iter([{"type": "final", "answer": str(ok)}])
    )
    owner = {"X-API-Key": new_key(client, login(client))["key"]}
    auth.create_user("mallory", "mallory-password")
    other = login(client, "mallory", "mallory-password")

    text = client.post("/chat", json={"question": "analyze x.log"}, headers=owner).text
    thread_id = text.split('"thread_id": "')[1].split('"')[0]
    body = {"thread_id": thread_id, "approved": True}

    assert client.post("/chat/resume", json=body, headers=other).status_code == 404
    assert "event: final" in client.post("/chat/resume", json=body, headers=owner).text
    # consumed: a second resume finds nothing
    assert client.post("/chat/resume", json=body, headers=owner).status_code == 404


def test_question_length_is_validated(client):
    key = new_key(client, login(client))["key"]
    r = client.post("/chat", json={"question": "x" * 5000}, headers={"X-API-Key": key})
    assert r.status_code == 422


# --------------------------------------------------------------------------
# API page (open) and the OAuth2 password flow behind its "Authorize" button
# --------------------------------------------------------------------------
def test_api_page_opens_without_a_browser_password_prompt(client):
    for path in ("/openapi", "/openapi.json"):
        r = client.get(path)
        assert r.status_code == 200
        assert "www-authenticate" not in r.headers  # no pop-up: login is the Authorize button
    assert "swagger" in client.get("/openapi").text.lower()


def test_old_addresses_lead_to_the_api_page(client):
    assert client.get("/redoc").status_code == 404
    r = client.get("/docs", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/openapi"


def test_every_route_except_the_public_ones_demands_a_login(client):
    """The page is open, so this is the guarantee that matters: nothing works without login."""
    public = {
        ("/health", "get"),
        ("/ca.crt", "get"),
        ("/auth/token", "post"),
        ("/auth/login", "post"),
        ("/auth/refresh", "post"),  # carries its own credential: the refresh token
    }
    spec = client.get("/openapi.json").json()
    checked = 0
    for path, methods in spec["paths"].items():
        for method, operation in methods.items():
            if (path, method) in public:
                assert "security" not in operation
                continue
            assert operation["security"], f"{method} {path} is not marked as protected"
            url = (
                path.replace("{key_id}", "1")
                .replace("{username}", "admin")
                .replace("{name}", "a.txt")
            )
            assert getattr(client, method)(url).status_code == 401, f"{method} {path} is open!"
            checked += 1
    assert checked >= 13


def test_openapi_declares_oauth2_password_flow_and_api_key(client):
    spec = client.get("/openapi.json").json()
    schemes = spec["components"]["securitySchemes"]
    assert schemes["OAuth2PasswordBearer"]["flows"]["password"]["tokenUrl"] == "auth/token"
    assert schemes["APIKeyHeader"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-API-Key",
        "description": schemes["APIKeyHeader"]["description"],
    }
    assert spec["paths"]["/chat"]["post"]["security"]  # "Authorize" applies to the work routes
    assert "security" not in spec["paths"]["/health"]["get"]
    assert "/openapi" not in spec["paths"] and "/openapi.json" not in spec["paths"]


def test_oauth2_token_endpoint_takes_a_form_and_the_token_opens_work_routes(client):
    form = {"grant_type": "password", "username": "admin", "password": "admin-password-1"}
    r = client.post("/auth/token", data=form)
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == 15 * 60
    assert body["refresh_expires_in"] == 60 * 60 and body["refresh_token"] != body["access_token"]
    assert body["role"] == "admin" and body["username"] == "admin"

    bearer = {"Authorization": f"Bearer {body['access_token']}"}
    assert client.get("/domains", headers=bearer).status_code == 200
    assert client.get("/domains", headers={"Authorization": "Bearer junk"}).status_code == 401

    bad = client.post("/auth/token", data={**form, "password": "nope-nope"})
    assert bad.status_code == 401
    assert client.post("/auth/token", json=form).status_code == 422  # JSON is /auth/login's job


def test_login_token_of_a_plain_user_is_not_admin(client):
    auth.create_user("carol", "carol-password-1")
    bearer = login(client, "carol", "carol-password-1")
    assert client.get("/domains", headers=bearer).status_code == 200
    assert client.post("/ingest", json={"domain": "protocols"}, headers=bearer).status_code == 403


def test_token_of_a_disabled_user_stops_working(client):
    auth.create_user("dave", "dave-password-12")
    bearer = login(client, "dave", "dave-password-12")
    auth.set_disabled("dave", True)
    assert client.get("/domains", headers=bearer).status_code == 401


def test_ca_certificate_is_downloadable_without_login_and_holds_no_private_key(client):
    assert client.get("/ca.crt").status_code == 404  # no certificate yet (plain-HTTP run)

    from papilot import tls

    files = tls.ensure_cert()
    r = client.get("/ca.crt")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/x-x509-ca-cert"
    assert "papilot-local-ca.crt" in r.headers["content-disposition"]
    assert r.content == files.ca.read_bytes()
    assert b"PRIVATE KEY" not in r.content and r.content != files.key.read_bytes()


# --------------------------------------------------------------------------
# simple web chat page
# --------------------------------------------------------------------------
def test_web_chat_page_is_served_with_a_strict_content_policy(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert 'id="login-form"' in r.text and 'id="ask-form"' in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp and "connect-src 'self'" in csp
    assert "<script>" not in r.text  # no inline script: the policy would block it anyway

    for name, kind in (("app.js", "javascript"), ("style.css", "text/css")):
        asset = client.get(f"/web/{name}")
        assert asset.status_code == 200 and kind in asset.headers["content-type"]
    assert client.get("/web/../auth.py").status_code == 404


def test_web_chat_script_never_builds_html_from_server_text(client):
    script = client.get("/web/app.js").text
    assert "innerHTML" not in script.replace("never innerHTML", "")
    assert "document.write" not in script and "eval(" not in script
    assert "/auth/token" in script and "/chat" in script and "Bearer" in script
    assert "localStorage" not in script  # the token does not outlive the browser tab


def test_the_page_holds_no_data_and_the_api_behind_it_still_needs_the_login(client):
    assert client.post("/chat", json={"question": "hi"}).status_code == 401
    form = {"grant_type": "password", "username": "admin", "password": "admin-password-1"}
    token = client.post("/auth/token", data=form).json()["access_token"]  # what the page does
    r = client.get("/domains", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200


# --------------------------------------------------------------------------
# access + refresh tokens, rotation, the self-cleaning jwt_invalid table
# --------------------------------------------------------------------------
def tokens(client, username="admin", password="admin-password-1") -> dict:
    r = client.post("/auth/token", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def invalid_rows() -> list[tuple]:
    with sqlite3.connect(auth.get_settings().auth_db) as conn:
        return conn.execute("SELECT jti, token_type, expires_at FROM jwt_invalid").fetchall()


def test_tokens_state_their_type_and_validity_window(client):
    pair = tokens(client)
    opts = {"verify_signature": False}
    access = jwt.decode(pair["access_token"], options=opts)
    refresh = jwt.decode(pair["refresh_token"], options=opts)
    assert (access["typ"], refresh["typ"]) == ("access", "refresh")
    for claims, minutes in ((access, 15), (refresh, 60)):
        assert claims["nbf"] == claims["iat"] and abs(claims["iat"] - time.time()) < 5
        assert claims["exp"] - claims["iat"] == minutes * 60
        assert claims["sub"] and claims["jti"]
    assert access["pair"] == refresh["jti"] and refresh["pair"] == access["jti"]


def test_a_refresh_token_is_not_an_access_token_and_vice_versa(client):
    pair = tokens(client)
    assert client.get("/domains", headers=bearer(pair["refresh_token"])).status_code == 401
    r = client.post("/auth/refresh", json={"refresh_token": pair["access_token"]})
    assert r.status_code == 401


def test_refresh_gives_a_new_pair_and_kills_the_old_one(client):
    old = tokens(client)
    assert client.get("/domains", headers=bearer(old["access_token"])).status_code == 200

    r = client.post("/auth/refresh", json={"refresh_token": old["refresh_token"]})
    assert r.status_code == 200
    new = r.json()
    assert new["access_token"] != old["access_token"]
    assert new["refresh_token"] != old["refresh_token"]

    assert client.get("/domains", headers=bearer(new["access_token"])).status_code == 200
    assert client.get("/domains", headers=bearer(old["access_token"])).status_code == 401
    again = client.post("/auth/refresh", json={"refresh_token": old["refresh_token"]})
    assert again.status_code == 401  # a refresh token works exactly once
    assert sorted(kind for _, kind, _ in invalid_rows()) == ["access", "refresh"]


def test_logout_invalidates_both_tokens(client):
    pair = tokens(client)
    assert client.post("/auth/logout", headers=bearer(pair["access_token"])).status_code == 204
    assert client.get("/domains", headers=bearer(pair["access_token"])).status_code == 401
    r = client.post("/auth/refresh", json={"refresh_token": pair["refresh_token"]})
    assert r.status_code == 401
    assert client.post("/auth/logout", headers=bearer(pair["access_token"])).status_code == 401


def test_expired_and_forged_tokens_are_rejected(client):
    admin = auth.get_user("admin")
    past = int(time.time()) - 3600
    expired = auth._encode(admin, auth.ACCESS, "old-id", "old-pair", past, 60)
    assert client.get("/domains", headers=bearer(expired)).status_code == 401

    claims = jwt.decode(tokens(client)["access_token"], options={"verify_signature": False})
    forged = jwt.encode(claims, "x" * 48, algorithm="HS256")  # right claims, wrong secret
    assert client.get("/domains", headers=bearer(forged)).status_code == 401

    no_type = jwt.encode(
        {k: v for k, v in claims.items() if k != "typ"}, auth._jwt_secret(), algorithm="HS256"
    )
    assert client.get("/domains", headers=bearer(no_type)).status_code == 401


def test_jwt_invalid_table_cleans_itself_on_every_write(client):
    """Triggers drop expired rows on insert, update and delete - nothing else has to."""
    admin = auth.get_user("admin")
    now = int(time.time())
    db = auth.get_settings().auth_db

    def raw_insert(jti: str, expires_at: int) -> None:
        # bypass the trigger's effect on the row itself by writing an expiry in the past
        with sqlite3.connect(db) as conn:
            conn.execute("DROP TRIGGER jwt_invalid_clean_after_insert")
            conn.execute(
                "INSERT INTO jwt_invalid VALUES (?, 'access', ?, ?, ?)",
                (jti, admin.id, expires_at, now),
            )
        auth.init_db()  # puts the trigger back (CREATE TRIGGER IF NOT EXISTS)

    # insert
    raw_insert("expired-1", now - 10)
    assert auth.invalidate_token("live-1", auth.ACCESS, admin.id, now + 600)
    assert [r[0] for r in invalid_rows()] == ["live-1"]

    # update
    raw_insert("expired-2", now - 10)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE jwt_invalid SET invalidated_at = ? WHERE jti = 'live-1'", (now + 1,))
    assert [r[0] for r in invalid_rows()] == ["live-1"]

    # delete
    auth.invalidate_token("live-2", auth.ACCESS, admin.id, now + 600)
    raw_insert("expired-3", now - 10)
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM jwt_invalid WHERE jti = 'live-2'")
    assert [r[0] for r in invalid_rows()] == ["live-1"]

    assert auth.is_invalidated("live-1") and not auth.is_invalidated("expired-1")
    assert not auth.invalidate_token("live-1", auth.ACCESS, admin.id, now + 600)  # no duplicates


def test_a_demoted_user_loses_admin_rights_although_the_token_says_admin(client):
    """The role is read from the database on every request, never from the token."""
    auth.create_user("erin", "erin-password-1", role="admin")
    erin = bearer(tokens(client, "erin", "erin-password-1")["access_token"])
    assert client.get("/users", headers=erin).status_code == 200
    auth.update_user("erin", role="user")
    assert client.get("/users", headers=erin).status_code == 403
    assert client.get("/auth/me", headers=erin).json() == {"username": "erin", "role": "user"}
    assert client.get("/domains", headers=erin).status_code == 200  # still allowed to chat


# --------------------------------------------------------------------------
# roles: admin manages users; user may only chat
# --------------------------------------------------------------------------
def test_admin_creates_lists_and_changes_users(client):
    admin = bearer(tokens(client)["access_token"])
    r = client.post(
        "/users", json={"username": "frank", "password": "frank-password"}, headers=admin
    )
    assert r.status_code == 201
    assert r.json() == {"username": "frank", "role": "user", "disabled": False}
    assert "frank" in [u["username"] for u in client.get("/users", headers=admin).json()]
    assert "password" not in str(client.get("/users", headers=admin).json())

    dup = client.post(
        "/users", json={"username": "frank", "password": "frank-password"}, headers=admin
    )
    assert dup.status_code == 409
    weak = client.post("/users", json={"username": "gina", "password": "short"}, headers=admin)
    assert weak.status_code == 422
    odd = client.post(
        "/users", json={"username": "a b/../c", "password": "long-enough-1"}, headers=admin
    )
    assert odd.status_code == 422

    frank = tokens(client, "frank", "frank-password")
    r = client.patch("/users/frank", json={"disabled": True}, headers=admin)
    assert r.status_code == 200 and r.json()["disabled"] is True
    assert client.get("/domains", headers=bearer(frank["access_token"])).status_code == 401
    r = client.post("/auth/refresh", json={"refresh_token": frank["refresh_token"]})
    assert r.status_code == 401  # a disabled user cannot refresh either

    client.patch(
        "/users/frank", json={"disabled": False, "password": "new-password-123"}, headers=admin
    )
    short = client.patch("/users/frank", json={"password": "short"}, headers=admin)
    assert short.status_code == 422
    assert (
        client.post(
            "/auth/token", data={"username": "frank", "password": "frank-password"}
        ).status_code
        == 401
    )
    tokens(client, "frank", "new-password-123")
    assert client.patch("/users/ghost", json={"role": "admin"}, headers=admin).status_code == 404


def test_plain_user_can_chat_but_manage_nothing(client, monkeypatch):
    monkeypatch.setattr(
        api, "run_agent", lambda q, d, log, tid, *_: iter([{"type": "final", "answer": "hi"}])
    )
    auth.create_user("hana", "hana-password-1")
    hana = bearer(tokens(client, "hana", "hana-password-1")["access_token"])

    assert client.get("/domains", headers=hana).status_code == 200
    assert client.post("/chat", json={"question": "hi"}, headers=hana).status_code == 200
    assert client.get("/auth/me", headers=hana).json()["role"] == "user"

    forbidden = [
        ("get", "/users", None),
        ("post", "/users", {"username": "x", "password": "long-enough-1", "role": "admin"}),
        ("patch", "/users/hana", {"role": "admin"}),  # cannot promote herself
        ("patch", "/users/admin", {"disabled": True}),
        ("get", "/auth/keys", None),
        ("post", "/auth/keys", {"name": "mine"}),
        ("post", "/ingest", {"domain": "protocols"}),
    ]
    for method, path, body in forbidden:
        r = client.request(method.upper(), path, json=body, headers=hana)
        assert r.status_code == 403, f"{method} {path} -> {r.status_code}"
    r = client.post(
        "/documents", data={"domain": "mydocs"}, files={"files": ("a.txt", b"x")}, headers=hana
    )
    assert r.status_code == 403


def test_the_last_active_admin_cannot_be_removed(client):
    admin = bearer(tokens(client)["access_token"])
    for change in ({"role": "user"}, {"disabled": True}):
        r = client.patch("/users/admin", json=change, headers=admin)
        assert r.status_code == 409 and "last active admin" in r.json()["detail"]
    client.post(
        "/users",
        json={"username": "root2", "password": "root2-password", "role": "admin"},
        headers=admin,
    )
    assert client.patch("/users/admin", json={"role": "user"}, headers=admin).status_code == 200


def test_user_management_needs_a_login_not_an_api_key(client):
    key = {"X-API-Key": new_key(client, login(client))["key"]}
    assert client.get("/domains", headers=key).status_code == 200  # programs: work routes
    assert client.get("/users", headers=key).status_code == 401  # but not account management


# --------------------------------------------------------------------------
# model selection
# --------------------------------------------------------------------------
def test_models_lists_the_default_and_only_configured_pulled_extras(client, monkeypatch):
    from papilot import llm

    monkeypatch.setenv("GEN_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("EXTRA_MODELS", "qwen2.5:0.5b, not-pulled:1b")
    llm.get_settings.cache_clear()
    monkeypatch.setattr(llm, "_installed", lambda: {"qwen2.5:1.5b", "qwen2.5:0.5b", "other:7b"})
    headers = login(client)
    assert client.get("/models", headers=headers).json() == {
        "default": "qwen2.5:1.5b",
        "models": ["qwen2.5:1.5b", "qwen2.5:0.5b"],  # not "other:7b": pulled but not offered
    }
    assert client.get("/models").status_code == 401


def test_chat_passes_a_selectable_model_and_rejects_any_other(client, monkeypatch):
    from papilot import llm

    monkeypatch.setenv("EXTRA_MODELS", "qwen2.5:0.5b")
    llm.get_settings.cache_clear()
    monkeypatch.setattr(llm, "_installed", lambda: {"qwen2.5:1.5b", "qwen2.5:0.5b", "huge:70b"})
    seen = []

    def fake_agent(question, domain, log_text, thread_id, personal, model):
        seen.append(model)
        yield {"type": "final", "answer": "ok"}

    monkeypatch.setattr(api, "run_agent", fake_agent)
    headers = login(client)
    for model in ("", "qwen2.5:0.5b"):
        r = client.post("/chat", json={"question": "hi", "model": model}, headers=headers)
        assert r.status_code == 200
    r = client.post("/chat", json={"question": "hi", "model": "huge:70b"}, headers=headers)
    assert r.status_code == 400  # a client cannot make the server load an arbitrary model
    assert seen == ["", "qwen2.5:0.5b"]


def test_forgotten_password_is_reset_from_the_command_line(client, monkeypatch, capsys):
    from papilot import admin

    monkeypatch.setattr(
        "sys.argv", ["papilot.admin", "set-password", "admin", "--password", "brand-new-pass-1"]
    )
    assert admin.main() == 0
    assert "changed" in capsys.readouterr().out
    old = client.post("/auth/token", data={"username": "admin", "password": "admin-password-1"})
    new = client.post("/auth/token", data={"username": "admin", "password": "brand-new-pass-1"})
    assert (old.status_code, new.status_code) == (401, 200)

    monkeypatch.setattr(
        "sys.argv", ["papilot.admin", "set-password", "ghost", "--password", "brand-new-pass-1"]
    )
    assert admin.main() == 1  # unknown user: an error, not a new account
    monkeypatch.setattr(
        "sys.argv", ["papilot.admin", "set-password", "admin", "--password", "short"]
    )
    assert admin.main() == 1


# --------------------------------------------------------------------------
# fresh installation: default account database
# --------------------------------------------------------------------------
@pytest.fixture
def fresh(sandbox, monkeypatch):
    """A machine where nothing was configured and no account database exists yet."""
    from tests.conftest import REAL_FIRST_PASSWORD

    monkeypatch.setattr(auth, "generate_first_password", REAL_FIRST_PASSWORD)  # random again
    monkeypatch.delenv("ADMIN_USER")
    auth.get_settings.cache_clear()
    monkeypatch.setattr(api, "check_llm", lambda: {"ok": True, "model": "fake", "detail": "ready"})
    assert not auth.get_settings().auth_db.exists()


def _printed_password(out: str) -> str:
    line = next(x for x in out.splitlines() if "password:" in x)
    return line.split("password:")[1].split("<-")[0].strip()


def test_fresh_install_creates_an_admin_with_a_random_password_shown_once(fresh, capsys):
    with TestClient(api.app) as c:
        out = capsys.readouterr().out
        assert "First run: the account database was created" in out
        assert "username: admin" in out and "shown only this once" in out
        password = _printed_password(out)
        assert len(password) >= 12 and password != "admin"
        assert auth.get_settings().auth_db.exists()
        r = c.post("/auth/token", data={"username": "admin", "password": password})
        assert r.status_code == 200 and r.json()["role"] == "admin"
        for guess in ("admin", "password", "admin123"):  # no well-known default exists
            assert (
                c.post("/auth/token", data={"username": "admin", "password": guess}).status_code
                == 401
            )
        assert password.encode() not in auth.get_settings().auth_db.read_bytes()  # only its hash


def test_every_fresh_install_gets_a_different_password(fresh, capsys):
    with TestClient(api.app):
        first = _printed_password(capsys.readouterr().out)
    auth.get_settings().auth_db.unlink()
    with TestClient(api.app):
        second = _printed_password(capsys.readouterr().out)
    assert first != second


def test_the_password_is_not_printed_again_on_later_starts(fresh, capsys):
    with TestClient(api.app):
        capsys.readouterr()
    with TestClient(api.app):  # second start, same database
        out = capsys.readouterr().out
        assert "First run" not in out and "password:" not in out


def test_the_first_password_cannot_be_chosen_in_the_configuration(fresh, capsys, monkeypatch):
    """ADMIN_PASSWORD no longer exists: setting it changes nothing, the password is random."""
    monkeypatch.setenv("ADMIN_PASSWORD", "chosen-by-the-owner-1")
    auth.get_settings.cache_clear()
    assert not hasattr(auth.get_settings(), "admin_password")
    with TestClient(api.app) as c:
        password = _printed_password(capsys.readouterr().out)
        assert password != "chosen-by-the-owner-1"
        r = c.post("/auth/token", data={"username": "admin", "password": "chosen-by-the-owner-1"})
        assert r.status_code == 401
        assert (
            c.post("/auth/token", data={"username": "admin", "password": password}).status_code
            == 200
        )


def test_an_existing_database_is_never_reset(client, capsys):
    """Only a missing database is created: real accounts are left alone."""
    auth.create_user("zoe", "zoe-password-12")
    capsys.readouterr()
    auth.bootstrap_admin()
    assert "First run" not in capsys.readouterr().out
    assert sorted(u.username for u in auth.list_users()) == ["admin", "zoe"]
    assert (
        client.post(
            "/auth/token", data={"username": "admin", "password": "admin-password-1"}
        ).status_code
        == 200
    )


def test_web_page_refreshes_on_401_and_only_then_signs_out(client):
    """Static check of app.js: 401 -> refresh -> retry; sign-out only when the refresh fails;
    an active user is kept signed in in the background."""
    script = client.get("/web/app.js").text
    api_fn = script[script.index("async function api(") : script.index("async function detail(")]
    assert "response.status === 401" in api_fn and "refreshSession()" in api_fn
    assert api_fn.index("refreshSession()") < api_fn.index("signOut(")
    assert "response = await send();" in api_fn.split("response.status === 401")[1]  # retried
    assert "function keepAlive()" in script
    assert "ACTIVE_WINDOW_MS = 14 * 60 * 1000" in script  # active = something in the last 14 min
    assert "REFRESH_EARLY_MS = 60 * 1000" in script  # renewed in the 14th of 15 minutes
    assert "visibilitychange" in script


def test_a_lockout_only_affects_that_user(client):
    auth.create_user("bob", "bob-password-12")
    for _ in range(auth.MAX_FAILURES):
        client.post("/auth/login", json={"username": "admin", "password": "wrong-wrong"})
    locked = client.post("/auth/login", json={"username": "admin", "password": "admin-password-1"})
    other = client.post("/auth/login", json={"username": "bob", "password": "bob-password-12"})
    assert locked.status_code == 429 and other.status_code == 200
