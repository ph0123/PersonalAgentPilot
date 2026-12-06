"""Authentication and authorisation: who you are, and what you may do.

Roles (stored in the database, read again on EVERY request - never trusted from a token):

* ``admin`` - the super-user: everything a user can do, plus manage users,
  manage API keys, ingest and upload documents.
* ``user``  - may chat (and list the domains). Nothing else.

Two ways to prove who you are, both starting from a username and password:

* a person:   POST /auth/token (OAuth2 password flow, RFC 6749 section 4.3) returns a
              pair of JWTs:
                access token   15 min   ``Authorization: Bearer`` on every request
                refresh token  60 min   sent only to POST /auth/refresh
              Each carries its type (``typ``), when it becomes valid (``nbf``/``iat``),
              when it expires (``exp``) and a unique id (``jti``).
* a program:  an admin creates an API key (POST /auth/keys, shown ONCE)
              -> ``X-API-Key`` on every call, until the key is revoked.

Rotation: POST /auth/refresh swaps a refresh token for a NEW pair and writes the ids
of the old pair into the table ``jwt_invalid``; POST /auth/logout does the same without
issuing anything. A token whose id is in that table is rejected. Rows are only needed
until the token would have expired anyway, so database triggers delete expired rows on
every insert, update or delete in that table - it cleans itself.

What is stored, and why:

* Passwords: **argon2id** hashes. Slow and memory-hard on purpose - a leaked
  database must not be brute-forceable.
* API keys: **SHA-256** hash + a short non-secret prefix for display. A fast
  hash is correct here: keys are 190+ bits of randomness, there is nothing to
  brute-force, and the lookup runs on every request.
* Tokens themselves are never stored - only the ids of the ones withdrawn early.
* The JWT secret, real keys and passwords are never written to the repo.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error, InvalidHashError
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer

from papilot.config import get_settings

log = logging.getLogger(__name__)

KEY_PREFIX = "pp"
JWT_ALGORITHM = "HS256"
_hasher = PasswordHasher()  # argon2id with the library's current recommended parameters
# Verified against when the username does not exist, so "unknown user" and
# "wrong password" take the same time (no user enumeration by timing).
_DUMMY_HASH = _hasher.hash("papilot-dummy-password")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    disabled      INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id),
    key_prefix TEXT NOT NULL,
    key_hash   TEXT NOT NULL UNIQUE,
    name       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT
);
-- Tokens withdrawn before their natural expiry (rotated by a refresh, or logged out).
CREATE TABLE IF NOT EXISTS jwt_invalid (
    jti            TEXT PRIMARY KEY,
    token_type     TEXT NOT NULL CHECK (token_type IN ('access', 'refresh')),
    user_id        INTEGER NOT NULL REFERENCES users(id),
    expires_at     INTEGER NOT NULL,   -- unix time; after it the token is dead anyway
    invalidated_at INTEGER NOT NULL
);
-- Self-cleaning: any write to the table drops the rows that are no longer needed.
CREATE TRIGGER IF NOT EXISTS jwt_invalid_clean_after_insert AFTER INSERT ON jwt_invalid
BEGIN
    DELETE FROM jwt_invalid WHERE expires_at < CAST(strftime('%s', 'now') AS INTEGER);
END;
CREATE TRIGGER IF NOT EXISTS jwt_invalid_clean_after_update AFTER UPDATE ON jwt_invalid
BEGIN
    DELETE FROM jwt_invalid WHERE expires_at < CAST(strftime('%s', 'now') AS INTEGER);
END;
CREATE TRIGGER IF NOT EXISTS jwt_invalid_clean_after_delete AFTER DELETE ON jwt_invalid
BEGIN
    DELETE FROM jwt_invalid WHERE expires_at < CAST(strftime('%s', 'now') AS INTEGER);
END;
"""


@dataclass(slots=True)
class User:
    id: int
    username: str
    role: str
    disabled: bool = False
    key_prefix: str = ""  # set when authenticated by API key (for logging)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    path = get_settings().auth_db
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with closing(_connect()) as conn, conn:
        conn.executescript(SCHEMA)


# --------------------------------------------------------------------------
# users
# --------------------------------------------------------------------------
def create_user(username: str, password: str, role: str = "user") -> User:
    username = username.strip()
    if not username or len(password) < 8:
        raise ValueError("username required and password must be at least 8 characters")
    if role not in ("user", "admin"):
        raise ValueError("role must be 'user' or 'admin'")
    init_db()
    try:
        with closing(_connect()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?,?,?,?)",
                (username, _hasher.hash(password), role, _now()),
            )
            return User(cur.lastrowid, username, role)
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"user {username!r} already exists") from exc


def list_users() -> list[User]:
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT id, username, role, disabled FROM users ORDER BY id").fetchall()
    return [User(r["id"], r["username"], r["role"], bool(r["disabled"])) for r in rows]


def set_disabled(username: str, disabled: bool) -> bool:
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "UPDATE users SET disabled = ? WHERE username = ?", (int(disabled), username)
        )
        return cur.rowcount > 0


def get_user(username: str) -> User | None:
    """Any user by name, disabled ones included (for administration)."""
    with closing(_connect()) as conn:
        r = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return User(r["id"], r["username"], r["role"], bool(r["disabled"])) if r else None


def update_user(
    username: str,
    role: str | None = None,
    disabled: bool | None = None,
    password: str | None = None,
) -> User:
    """Change a user's role, state or password. Never leaves the system without an admin."""
    user = get_user(username)
    if user is None:
        raise LookupError(f"no user {username!r}")
    if role is not None and role not in ("user", "admin"):
        raise ValueError("role must be 'user' or 'admin'")
    if password is not None and len(password) < 8:
        raise ValueError("password must be at least 8 characters")

    new_role = user.role if role is None else role
    new_disabled = user.disabled if disabled is None else disabled
    was_active_admin = user.role == "admin" and not user.disabled
    stays_active_admin = new_role == "admin" and not new_disabled
    if was_active_admin and not stays_active_admin:
        others = [
            u for u in list_users() if u.role == "admin" and not u.disabled and u.id != user.id
        ]
        if not others:
            raise ValueError("this is the last active admin: it cannot be demoted or disabled")

    with closing(_connect()) as conn, conn:
        conn.execute(
            "UPDATE users SET role = ?, disabled = ? WHERE id = ?",
            (new_role, int(new_disabled), user.id),
        )
        if password is not None:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (_hasher.hash(password), user.id),
            )
    return User(user.id, user.username, new_role, new_disabled)


def authenticate(username: str, password: str) -> User | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    try:
        _hasher.verify(row["password_hash"] if row else _DUMMY_HASH, password)
    except (Argon2Error, InvalidHashError):
        return None
    if row is None or row["disabled"]:
        return None
    return User(row["id"], row["username"], row["role"])


def generate_first_password() -> str:
    """The only way the first admin password comes into existence (tests replace this)."""
    return secrets.token_urlsafe(12)


def bootstrap_admin() -> None:
    """First run only: create the account database with one admin, and say how to sign in.

    A fresh installation has no account database. It is created here with ONE account,
    ``admin`` (ADMIN_USER), whose password is always GENERATED at random - it cannot be
    chosen in a configuration file, so no installation starts with a known or reused
    password. It is printed once, where only the person starting the service can read it;
    afterwards an admin changes passwords and users in the web page (Users tab).
    An existing database is never touched.
    """
    init_db()
    if list_users():
        return
    s = get_settings()
    password = generate_first_password()
    create_user(s.admin_user, password, role="admin")
    # Printed, never written to the structured log, never stored in clear.
    print(
        f"\n{'=' * 70}\n"
        f"  First run: the account database was created. Sign in with\n"
        f"      username: {s.admin_user}\n"
        f"      password: {password}   <- generated, shown only this once\n"
        f"  Keep it somewhere safe, or change it after signing in (Users -> Set password).\n"
        f"{'=' * 70}\n",
        flush=True,
    )


# --------------------------------------------------------------------------
# JWT (login session)
# --------------------------------------------------------------------------
@lru_cache
def _jwt_secret() -> str:
    secret = get_settings().jwt_secret
    if len(secret) >= 32:
        return secret
    # No usable secret configured: use a random one for this process instead of
    # a guessable default. Logins simply do not survive a restart.
    log.warning("JWT_SECRET missing or shorter than 32 chars - using an ephemeral secret")
    return secrets.token_urlsafe(48)


ACCESS, REFRESH = "access", "refresh"


def _encode(user: User, typ: str, jti: str, pair: str, now: int, ttl: int) -> str:
    payload = {
        "sub": str(user.id),
        "name": user.username,
        "role": user.role,  # informative only: the server re-reads the role from the database
        "typ": typ,  # token type: "access" or "refresh"
        "jti": jti,  # unique id of this token - what jwt_invalid stores
        "pair": jti if pair == jti else pair,  # id of the token issued together with this one
        "iat": now,  # issued at
        "nbf": now,  # valid from
        "exp": now + ttl,  # valid until
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=JWT_ALGORITHM)


def issue_tokens(user: User) -> dict:
    """A fresh access + refresh pair, in OAuth2's response shape (RFC 6749, 5.1)."""
    s = get_settings()
    now = int(time.time())
    access_ttl, refresh_ttl = s.access_token_minutes * 60, s.refresh_token_minutes * 60
    access_id, refresh_id = secrets.token_urlsafe(16), secrets.token_urlsafe(16)
    return {
        "access_token": _encode(user, ACCESS, access_id, refresh_id, now, access_ttl),
        "refresh_token": _encode(user, REFRESH, refresh_id, access_id, now, refresh_ttl),
        "token_type": "bearer",
        "expires_in": access_ttl,
        "refresh_expires_in": refresh_ttl,
        "username": user.username,
        "role": user.role,
    }


def invalidate_token(jti: str, typ: str, user_id: int, expires_at: int) -> bool:
    """Withdraw one token. False if it was withdrawn already (e.g. a refresh used twice)."""
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(
                "INSERT INTO jwt_invalid (jti, token_type, user_id, expires_at, invalidated_at) "
                "VALUES (?,?,?,?,?)",
                (jti, typ, user_id, int(expires_at), int(time.time())),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def is_invalidated(jti: str) -> bool:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT 1 FROM jwt_invalid WHERE jti = ?", (jti,)).fetchone()
    return row is not None


def decode_token(token: str | None, typ: str) -> dict | None:
    """The claims of a genuine, unexpired, not-withdrawn token of the expected type."""
    if not token:
        return None
    try:
        payload = jwt.decode(
            token,
            _jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "typ", "jti", "pair", "iat", "nbf", "exp"]},
        )
        int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        return None
    if payload["typ"] != typ or is_invalidated(payload["jti"]):
        return None
    return payload


def rotate_tokens(refresh_token: str) -> dict | None:
    """Swap a refresh token for a new pair; the old pair stops working at once."""
    payload = decode_token(refresh_token, REFRESH)
    user = _user_by_id(int(payload["sub"])) if payload else None
    if payload is None or user is None:
        return None
    # The insert is the lock: of two requests racing with the same token, one wins.
    if not invalidate_token(payload["jti"], REFRESH, user.id, payload["exp"]):
        return None
    access_ttl = get_settings().access_token_minutes * 60
    invalidate_token(payload["pair"], ACCESS, user.id, payload["iat"] + access_ttl)
    return issue_tokens(user)


def end_session(access_payload: dict) -> None:
    """Log out: withdraw the access token and the refresh token issued with it."""
    user_id = int(access_payload["sub"])
    refresh_ttl = get_settings().refresh_token_minutes * 60
    invalidate_token(access_payload["jti"], ACCESS, user_id, access_payload["exp"])
    invalidate_token(access_payload["pair"], REFRESH, user_id, access_payload["iat"] + refresh_ttl)


def _user_by_id(user_id: int) -> User | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None or row["disabled"]:
        return None
    return User(row["id"], row["username"], row["role"])


# --------------------------------------------------------------------------
# API keys
# --------------------------------------------------------------------------
def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_api_key(user_id: int, name: str) -> dict:
    """Mint a key. The full key is in the return value and nowhere else, ever."""
    prefix = secrets.token_hex(4)
    key = f"{KEY_PREFIX}_{prefix}_{secrets.token_urlsafe(24)}"
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO api_keys (user_id, key_prefix, key_hash, name, created_at) "
            "VALUES (?,?,?,?,?)",
            (user_id, prefix, _hash_key(key), name.strip()[:60] or "default", _now()),
        )
    return {"id": cur.lastrowid, "key": key, "prefix": prefix, "name": name}


def list_api_keys(user_id: int) -> list[dict]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT id, key_prefix, name, created_at, revoked_at FROM api_keys "
            "WHERE user_id = ? ORDER BY id",
            (user_id,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "prefix": f"{KEY_PREFIX}_{r['key_prefix']}_...",
            "name": r["name"],
            "created_at": r["created_at"],
            "revoked": r["revoked_at"] is not None,
        }
        for r in rows
    ]


def revoke_api_key(user_id: int, key_id: int) -> bool:
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "UPDATE api_keys SET revoked_at = ? "
            "WHERE id = ? AND user_id = ? AND revoked_at IS NULL",
            (_now(), key_id, user_id),
        )
        return cur.rowcount > 0


def verify_api_key(key: str) -> User | None:
    if not key.startswith(f"{KEY_PREFIX}_"):
        return None
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT u.id, u.username, u.role, k.key_prefix FROM api_keys k "
            "JOIN users u ON u.id = k.user_id "
            "WHERE k.key_hash = ? AND k.revoked_at IS NULL AND u.disabled = 0",
            (_hash_key(key),),
        ).fetchone()
    if row is None:
        return None
    return User(row["id"], row["username"], row["role"], key_prefix=row["key_prefix"])


# --------------------------------------------------------------------------
# login throttling (in-memory; enough for a single-process LAN service)
# --------------------------------------------------------------------------
MAX_FAILURES = 5  # wrong passwords in a row for one username (from one address) ...
LOCKOUT_S = 300  # ... lock that login for 5 minutes, counted from the 5th failure
_failures: dict[str, int] = {}
_locked_until: dict[str, float] = {}


def login_blocked(identity: str) -> int:
    """Seconds left on a lockout, 0 when the login may be tried."""
    left = _locked_until.get(identity, 0.0) - time.monotonic()
    if left > 0:
        return int(left) + 1
    _locked_until.pop(identity, None)
    return 0


def record_failure(identity: str) -> None:
    _failures[identity] = _failures.get(identity, 0) + 1
    if _failures[identity] >= MAX_FAILURES:
        _locked_until[identity] = time.monotonic() + LOCKOUT_S
        _failures.pop(identity)  # after the lockout the count starts again from zero


def record_success(identity: str) -> None:
    _failures.pop(identity, None)


# --------------------------------------------------------------------------
# FastAPI dependencies
# --------------------------------------------------------------------------
# Declared as security schemes, so they appear in the OpenAPI document and the
# docs page gets an "Authorize" button. auto_error=False: this module decides
# the error, one message for "missing" and "wrong".
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="auth/token",
    auto_error=False,
    description="Log in with your username and password. Leave client_id/secret empty.",
)
api_key_scheme = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="For programs: a key an admin created with POST /auth/keys (starts with pp_).",
)


def login(request: Request, username: str, password: str) -> User:
    """Check a username/password, with throttling. The single door for every login."""
    identity = f"{request.client.host if request.client else '?'}|{username}"
    wait = login_blocked(identity)
    if wait:  # checked before the password, so a locked login cannot be probed
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"too many failed logins; try again in {(wait + 59) // 60} minute(s)",
            headers={"Retry-After": str(wait)},
        )
    user = authenticate(username, password)
    if user is not None:
        record_success(identity)
    if user is None:
        record_failure(identity)
        # Same message for unknown user and wrong password.
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def _user_from_token(token: str | None) -> User | None:
    """Access token -> the user as the DATABASE knows them now (role, disabled)."""
    payload = decode_token(token, ACCESS)
    return _user_by_id(int(payload["sub"])) if payload else None


_BAD_TOKEN = HTTPException(
    status.HTTP_401_UNAUTHORIZED,
    "invalid or expired login token",
    headers={"WWW-Authenticate": "Bearer"},
)


def access_claims(token: str | None = Depends(oauth2_scheme)) -> dict:
    """The claims of the caller's access token (for logout)."""
    payload = decode_token(token, ACCESS)
    if payload is None or _user_by_id(int(payload["sub"])) is None:
        raise _BAD_TOKEN
    return payload


def user_from_jwt(token: str | None = Depends(oauth2_scheme)) -> User:
    """``Authorization: Bearer <access token>`` only: a person who logged in with a password."""
    user = _user_from_token(token)
    if user is None:
        raise _BAD_TOKEN
    return user


def admin_from_jwt(user: User = Depends(user_from_jwt)) -> User:
    """Managing users and API keys: an admin who logged in - an API key is not enough."""
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admin role required")
    return user


def current_user(
    api_key: str | None = Depends(api_key_scheme),
    token: str | None = Depends(oauth2_scheme),
) -> User:
    """Every functional route: an API key (programs) or an access token (people)."""
    user = verify_api_key(api_key) if api_key else _user_from_token(token)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "log in (Authorization: Bearer <token>) or send a valid X-API-Key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def current_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admin role required")
    return user
