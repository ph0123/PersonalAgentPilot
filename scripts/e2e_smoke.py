"""End-to-end smoke test against a RUNNING service (native or docker compose).

    python scripts/e2e_smoke.py --password <admin password> [--base https://localhost:8000]

Checks the whole user journey: health -> API page with OAuth2 login -> 401 without
credentials -> OAuth2 login -> token refresh -> API key -> domains -> one real streamed /chat
answer with retrieved sources -> key revocation -> logout. Needs an admin account.

HTTPS is verified against the service's local authority, ``storage/certs/ca.pem``
(for docker compose: ``docker compose cp papilot:/app/storage/certs/ca.pem ca.pem``
and pass ``--ca ca.pem``).
"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import time
from pathlib import Path

import httpx

DEFAULT_CA = Path(__file__).resolve().parents[1] / "storage" / "certs" / "ca.pem"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="https://localhost:8000")
    parser.add_argument("--ca", default=str(DEFAULT_CA), help="CA file the service is signed by")
    parser.add_argument("--user", default="admin")
    parser.add_argument("--password", required=True)
    parser.add_argument("--question", default="What is the PRACK method used for?")
    parser.add_argument("--wait", type=int, default=60, help="seconds to wait for /health")
    args = parser.parse_args()
    verify: ssl.SSLContext | bool = True
    if args.base.startswith("https://") and Path(args.ca).exists():
        verify = ssl.create_default_context(cafile=args.ca)
    client = httpx.Client(base_url=args.base, timeout=httpx.Timeout(900, connect=5), verify=verify)

    deadline = time.monotonic() + args.wait
    while True:
        try:
            health = client.get("/health").json()
            if health["llm"]["ok"]:
                break
            reason = health["llm"]["detail"]
        except httpx.HTTPError as exc:
            reason = str(exc)
        if time.monotonic() > deadline:
            print(f"FAIL: service not ready: {reason}")
            return 1
        time.sleep(5)
    print(f"ok   health (model {health['llm']['model']})")

    spec = client.get("/openapi.json").json()
    assert "password" in spec["components"]["securitySchemes"]["OAuth2PasswordBearer"]["flows"]
    assert client.get("/openapi").status_code == 200
    print("ok   API page opens; it offers the OAuth2 username/password login")

    assert client.get("/domains").status_code == 401, "route open without credentials!"
    assert client.post("/chat", json={"question": "x"}).status_code == 401
    print("ok   401 without credentials")

    form = {"grant_type": "password", "username": args.user, "password": args.password}
    r = client.post("/auth/token", data=form)  # OAuth2 password flow
    assert r.status_code == 200, f"login failed: {r.text}"
    first = r.json()
    old_bearer = {"Authorization": f"Bearer {first['access_token']}"}
    assert client.get("/domains", headers=old_bearer).status_code == 200, "access token rejected"
    print(f"ok   OAuth2 login as {first['username']} (role {first['role']})")

    # Refresh: a new pair comes back and the old pair stops working at once.
    r = client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert r.status_code == 200, f"refresh failed: {r.text}"
    bearer = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.get("/domains", headers=bearer).status_code == 200
    assert client.get("/domains", headers=old_bearer).status_code == 401, "old access token works"
    again = client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert again.status_code == 401, "a refresh token was accepted twice"
    print("ok   refresh: new token pair, old pair rejected")

    created = client.post("/auth/keys", json={"name": "e2e-smoke"}, headers=bearer)
    assert created.status_code == 201, f"cannot create an API key (admin needed): {created.text}"
    created = created.json()
    key = {"X-API-Key": created["key"]}
    print("ok   API key created")

    domains = [d["name"] for d in client.get("/domains", headers=key).json() if d["ingested"]]
    assert domains, "no ingested domain - run scripts/ingest.py (or set AUTO_INGEST)"
    print(f"ok   domains: {', '.join(domains)}")

    started, final, tokens = time.monotonic(), None, 0
    with client.stream("POST", "/chat", json={"question": args.question}, headers=key) as stream:
        assert stream.status_code == 200
        for line in stream.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            tokens += event["type"] == "token"
            if event["type"] == "error":
                print(f"FAIL: {event['detail']}")
                return 1
            if event["type"] == "final":
                final = event
    assert final and final["answer"].strip(), "no final answer"
    assert final["sources"], "no sources retrieved"
    print(
        f"ok   chat: {tokens} streamed tokens in {time.monotonic() - started:.0f}s, "
        f"{len(final['sources'])} sources, citations: {final['citations'] or 'none'}"
    )
    print(f"     answer: {final['answer'][:300]}")

    client.delete(f"/auth/keys/{created['id']}", headers=bearer)
    assert client.get("/domains", headers=key).status_code == 401, "revoked key still works!"
    print("ok   revoked key rejected")

    assert client.post("/auth/logout", headers=bearer).status_code == 204
    assert client.get("/domains", headers=bearer).status_code == 401, "token works after logout"
    print("ok   logout invalidates the tokens\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
