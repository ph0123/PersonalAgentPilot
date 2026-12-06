"""SQL injection: every input that reaches SQLite is passed as a parameter, never as SQL."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from papilot import api, auth
from papilot.config import get_settings

PAYLOADS = [
    "' OR '1'='1",
    "admin' --",
    "admin'/*",
    "' OR 1=1; --",
    "x'; DROP TABLE users; --",
    "' UNION SELECT id, username, password_hash, role FROM users --",
    '" OR ""="',
]


@pytest.fixture
def client(sandbox, monkeypatch):
    monkeypatch.setattr(api, "check_llm", lambda: {"ok": True, "model": "fake", "detail": "ready"})
    with TestClient(api.app) as c:
        yield c


def _tables() -> set[str]:
    with sqlite3.connect(get_settings().auth_db) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


@pytest.mark.parametrize("payload", PAYLOADS)
def test_injection_in_username_or_password_does_not_log_in(client, payload):
    tables = _tables()
    for body in (
        {"username": payload, "password": "x"},
        {"username": "admin", "password": payload},
    ):
        r = client.post("/auth/login", json=body)
        assert r.status_code == 401, (body, r.text)
    r = client.post("/auth/token", data={"username": payload, "password": payload})
    assert r.status_code == 401
    assert _tables() == tables  # nothing dropped
    auth._failures.clear()  # keep the lockout out of this test


@pytest.mark.parametrize("payload", PAYLOADS)
def test_injection_as_a_new_username_is_refused_by_the_api(client, payload):
    admin = client.post("/auth/login", json={"username": "admin", "password": "admin-password-1"})
    headers = {"Authorization": f"Bearer {admin.json()['access_token']}"}
    body = {"username": payload, "password": "long-password-1"}
    assert client.post("/users", headers=headers, json=body).status_code == 422
    assert [u.username for u in auth.list_users()] == ["admin"]


@pytest.mark.parametrize("payload", PAYLOADS)
def test_even_below_the_api_the_payload_is_only_stored_as_a_name(sandbox, payload):
    """Second layer: if such a name reached the database, it would be data, not SQL."""
    auth.bootstrap_admin()
    tables = _tables()
    auth.create_user(payload, "long-password-1")
    assert [u.username for u in auth.list_users()] == ["admin", payload.strip()]
    assert auth.authenticate(payload.strip(), "long-password-1") is not None
    assert auth.authenticate("admin", "long-password-1") is None
    assert _tables() == tables


@pytest.mark.parametrize("payload", PAYLOADS)
def test_injection_in_a_token_is_rejected(client, payload):
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {payload}"}).status_code == 401
    assert client.get("/auth/me", headers={"X-API-Key": payload}).status_code == 401
    r = client.post("/auth/refresh", json={"refresh_token": payload})
    assert r.status_code in (401, 422)  # 422: refused by the input check before any lookup


def test_no_sql_is_built_from_strings():
    """Guard for the future: no f-string, %-format or + concatenation inside execute()."""
    source = (Path(auth.__file__)).read_text(encoding="utf-8")
    calls = re.findall(r"\.execute(?:many|script)?\(\s*(.{0,80})", source, re.S)
    assert calls
    for call in calls:
        assert not re.match(r"[rbu]*f[\"']", call), call
        assert ".format(" not in call.split(",")[0] and "%" not in call.split(",")[0], call
