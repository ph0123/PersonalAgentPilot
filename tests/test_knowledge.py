"""Adding documents: CLI helper and POST /documents (the embedding step is faked)."""

import pytest
from fastapi.testclient import TestClient

from papilot import api, auth, knowledge


@pytest.fixture
def fake_ingest(sandbox, monkeypatch):
    calls = []

    def ingest(domain, **kwargs):
        calls.append(domain)
        return {"domain": domain, "chunks": 7, "private_chunks": 0}

    def chunk_counts(domain):  # the fake ingest "finds text" in every stored document
        manual = knowledge.pack_dir(domain) / "raw" / "manual"
        return {p.name: 1 for p in manual.glob("*")} if manual.exists() else {}

    monkeypatch.setattr(knowledge, "ingest", ingest)
    monkeypatch.setattr(knowledge, "chunk_counts", chunk_counts)
    return calls


@pytest.mark.parametrize(
    "given,expected",
    [
        ("report.pdf", "report.pdf"),
        ("Q3 Report (final).DOCX", "Q3 Report _final_.DOCX"),
        ("..\\..\\secrets\\notes.txt", "notes.txt"),
        ("/etc/cron.d/evil.md", "evil.md"),
        ("C:\\Users\\me\\Desktop\\handbook.docx", "handbook.docx"),
    ],
)
def test_file_names_are_reduced_to_a_safe_base_name(given, expected):
    assert knowledge.safe_filename(given) == expected


@pytest.mark.parametrize("bad", ["malware.exe", "archive.zip", "noextension", ".env", "..", ""])
def test_unsupported_names_are_rejected(bad):
    with pytest.raises(knowledge.KnowledgeError):
        knowledge.safe_filename(bad)


def test_files_land_in_raw_manual_and_the_domain_is_indexed(fake_ingest):
    result = knowledge.add_documents([("guide.md", b"# Hello\nSome text.")])
    folder = knowledge.pack_dir("mydocs") / "raw" / "manual"
    assert (folder / "guide.md").read_bytes() == b"# Hello\nSome text."
    assert result["added"] == ["guide.md"] and result["chunks"] == 7
    assert fake_ingest == ["mydocs"]


def test_a_new_domain_is_created_on_the_fly(fake_ingest):
    knowledge.add_documents([("spec.txt", b"x" * 10)], domain="project_x")
    sources = knowledge.pack_dir("project_x") / "sources.yaml"
    assert "name: project_x" in sources.read_text(encoding="utf-8")


def test_nothing_is_written_when_one_file_of_a_batch_is_invalid(fake_ingest):
    with pytest.raises(knowledge.KnowledgeError):
        knowledge.add_documents([("ok.txt", b"fine"), ("bad.exe", b"MZ")])
    assert not (knowledge.pack_dir("mydocs") / "raw" / "manual" / "ok.txt").exists()
    assert fake_ingest == []


@pytest.mark.parametrize("domain", ["../etc", "My Docs", "UPPER", ""])
def test_bad_domain_names_are_rejected(fake_ingest, domain):
    with pytest.raises(knowledge.KnowledgeError):
        knowledge.add_documents([("a.txt", b"x")], domain=domain)


def test_oversized_and_empty_files_are_rejected(fake_ingest, monkeypatch):
    monkeypatch.setattr(knowledge, "MAX_FILE_BYTES", 10)
    with pytest.raises(knowledge.KnowledgeError, match="larger than"):
        knowledge.add_documents([("big.txt", b"x" * 11)])
    with pytest.raises(knowledge.KnowledgeError, match="empty"):
        knowledge.add_documents([("empty.txt", b"")])


# --- HTTP ------------------------------------------------------------------
@pytest.fixture
def client(fake_ingest, monkeypatch):
    monkeypatch.setattr(api, "check_llm", lambda: {"ok": True, "model": "fake", "detail": "ready"})
    with TestClient(api.app) as c:
        yield c


def key_for(client, username="admin", password="admin-password-1") -> dict:
    token = client.post("/auth/login", json={"username": username, "password": password}).json()
    bearer = {"Authorization": f"Bearer {token['access_token']}"}
    return {
        "X-API-Key": client.post("/auth/keys", json={"name": "t"}, headers=bearer).json()["key"]
    }


def test_upload_requires_an_admin_key(client):
    files = {"files": ("a.txt", b"hello")}
    assert client.post("/documents", files=files).status_code == 401
    auth.create_user("alice", "alice-password-1")
    login = {"username": "alice", "password": "alice-password-1"}
    user = {
        "Authorization": f"Bearer {client.post('/auth/login', json=login).json()['access_token']}"
    }
    assert client.post("/documents", files=files, headers=user).status_code == 403


def test_admin_upload_stores_files_and_reports_the_new_index(client):
    r = client.post(
        "/documents",
        headers=key_for(client),
        data={"domain": "mydocs"},
        files=[("files", ("a.txt", b"alpha")), ("files", ("..\\..\\b.md", b"beta"))],
    )
    assert r.status_code == 201, r.text
    assert r.json() == {"domain": "mydocs", "chunks": 7, "added": ["a.txt", "b.md"]}
    folder = knowledge.pack_dir("mydocs") / "raw" / "manual"
    assert sorted(p.name for p in folder.iterdir()) == ["a.txt", "b.md"]  # nothing escaped


def test_upload_of_an_unsupported_type_is_a_400(client):
    r = client.post("/documents", headers=key_for(client), files={"files": ("x.exe", b"MZ")})
    assert r.status_code == 400 and "unsupported file" in r.json()["detail"]


# --------------------------------------------------------------------------
# personal folders: each user's own uploaded files
# --------------------------------------------------------------------------
def bearer_for(client, username, password) -> dict:
    token = client.post("/auth/login", json={"username": username, "password": password}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def test_any_user_uploads_into_their_own_folder(client, sandbox):
    alice = auth.create_user("alice", "alice-password-1")
    headers = bearer_for(client, "alice", "alice-password-1")
    files = [
        ("files", ("My Report.pdf", b"%PDF-1.4 fake")),
        ("files", ("photo.PNG", b"\x89PNG fake")),
    ]
    r = client.post("/files", files=files, headers=headers)
    assert r.status_code == 201, r.text
    assert r.json()["indexed"] == ["My Report.pdf"] and r.json()["stored_only"] == ["photo.PNG"]

    folder = sandbox / "data" / "domains" / f"user_{alice.id}" / "raw" / "manual"
    assert sorted(p.name for p in folder.iterdir()) == ["My Report.pdf", "photo.PNG"]

    listed = client.get("/files", headers=headers).json()
    assert [(f["name"], f["searchable"]) for f in listed] == [
        ("My Report.pdf", True),
        ("photo.PNG", False),
    ]


def test_users_do_not_see_each_others_files(client):
    auth.create_user("alice", "alice-password-1")
    auth.create_user("bob", "bob-password-12")
    alice = bearer_for(client, "alice", "alice-password-1")
    bob = bearer_for(client, "bob", "bob-password-12")
    client.post("/files", files={"files": ("secret.txt", b"alice only")}, headers=alice)

    assert client.get("/files", headers=bob).json() == []
    assert client.delete("/files/secret.txt", headers=bob).status_code == 404
    assert [f["name"] for f in client.get("/files", headers=alice).json()] == ["secret.txt"]
    assert client.delete("/files/secret.txt", headers=alice).status_code == 200
    assert client.get("/files", headers=alice).json() == []


def test_personal_upload_cannot_escape_the_folder_or_bring_other_types(client, sandbox):
    auth.create_user("alice", "alice-password-1")
    headers = bearer_for(client, "alice", "alice-password-1")
    for name in ("run.exe", "page.svg", "noextension"):
        r = client.post("/files", files={"files": (name, b"x")}, headers=headers)
        assert r.status_code == 400, name
    r = client.post("/files", files={"files": ("..\\..\\..\\evil.txt", b"x")}, headers=headers)
    assert r.status_code == 201 and r.json()["indexed"] == ["evil.txt"]
    assert not (sandbox / "evil.txt").exists() and not (sandbox / "data" / "evil.txt").exists()
    assert client.delete("/files/..%5C..%5Cauth.sqlite3", headers=headers).status_code == 404
    assert client.post("/files", files={"files": ("a.txt", b"x")}).status_code == 401


def test_personal_domain_names_are_reserved(client):
    r = client.post(
        "/documents",
        headers=key_for(client),
        data={"domain": "user_1"},
        files={"files": ("a.txt", b"hello")},
    )
    assert r.status_code == 400 and "reserved" in r.json()["detail"]


def test_search_scope_never_includes_another_users_folder(monkeypatch):
    from papilot import retrieval

    existing = ["docs_protocols", "docs_user_1", "docs_user_2", "docs_user_21"]
    monkeypatch.setattr(retrieval, "existing_collections", lambda: existing)
    scope = retrieval.target_collections
    assert scope(None, False) == ["docs_protocols"]  # CLI / eval: shared knowledge only
    assert scope(None, False, "user_2") == ["docs_protocols", "docs_user_2"]
    assert scope("user_1", False, "user_2") == []  # asking for it by name does not help
    assert scope("user_2", False, "user_2") == ["docs_user_2"]
    assert scope("protocols", False, "user_2") == ["docs_protocols"]


def test_chat_searches_with_the_callers_own_folder_only(client, monkeypatch):
    seen = {}

    def fake_agent(question, domain, log_text, thread_id, personal, *_):
        seen.update(domain=domain, personal=personal)
        yield {"type": "final", "answer": "ok"}

    monkeypatch.setattr(api, "run_agent", fake_agent)
    alice = auth.create_user("alice", "alice-password-1")
    headers = bearer_for(client, "alice", "alice-password-1")
    client.post("/chat", json={"question": "hi", "domain": "user_999"}, headers=headers)
    assert seen == {"domain": "", "personal": f"user_{alice.id}"}  # someone else's: dropped


def test_upload_reports_a_document_without_text_honestly(client, sandbox, monkeypatch):
    monkeypatch.setattr(knowledge, "chunk_counts", lambda domain: {"good.txt": 2})
    auth.create_user("alice", "alice-password-1")
    headers = bearer_for(client, "alice", "alice-password-1")
    files = [
        ("files", ("good.txt", b"some text")),
        ("files", ("scan.pdf", b"%PDF-1.4 images only")),
    ]
    r = client.post("/files", files=files, headers=headers)
    assert r.status_code == 201
    assert r.json()["indexed"] == ["good.txt"] and r.json()["no_text"] == ["scan.pdf"]
