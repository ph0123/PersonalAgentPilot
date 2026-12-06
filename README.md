# PersonalAgentPilot

[![CI](https://github.com/ph0123/PersonalAgentPilot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ph0123/PersonalAgentPilot/actions/workflows/ci.yml)

A self-hosted assistant that answers questions from technical documents (SIP, RTP, MQTT, gRPC,
TLS, SSH and your own files) with citations, and checks log files for anomalies. Retrieval
augmented generation (RAG) over an open-source LLM, running on a CPU. Nothing leaves the machine.

[![System overview](assets/system_overview.png)](assets/system_overview.png)

## What is inside

**AI**
- RAG pipeline: document collection, chunking, embeddings (all-MiniLM-L6-v2), Chroma vector store.
- Hybrid retrieval: vector and BM25 scores fused per chunk, with a relevance gate that refuses
  instead of guessing.
- Open-source LLM `qwen2.5:1.5b` served by Ollama, about 1.2 GB RAM, no GPU.
- LangGraph agent with tools; reading a local file pauses the run until the user allows it.
- Log anomaly detection with an Isolation Forest trained on LogHub data.
- Evaluation script against a golden question set.

**Backend**
- FastAPI service with streamed answers (server-sent events) and an OpenAPI page.
- OAuth2 password flow with JWT access and refresh tokens; refresh tokens rotate and work once,
  revoked ids are kept in SQLite until they expire.
- Accounts and roles in SQLite, argon2id password hashes, admin user management.
- Brute force protection: after 5 wrong passwords in a row a login is locked for 5 minutes
  (HTTP 429 with `Retry-After`), even for the right password.
- Per-user document upload and indexing; nobody can search another user's files.
- HTTPS only: a local CA and certificate are created on first start, and a small gateway on the
  public port answers plain HTTP with a page pointing to HTTPS.
- Structured JSON logs, Docker Compose, CI with ruff (format check) and unit tests.

## Run with Docker

Needs Docker with Compose, about 4 GB free RAM and 13 GB disk.

```bash
git clone https://github.com/ph0123/PersonalAgentPilot.git
cd PersonalAgentPilot
docker compose up -d --build
docker compose logs -f papilot
```

The first start builds the image, downloads the model (about 1 GB) and indexes the documents.
It is ready when the log shows `PersonalAgentPilot API: https://localhost:8000`. The same log
prints the admin password once; it is always generated. Change it later under Users.

| Page | Address |
|---|---|
| Chat | https://localhost:8000/ |
| Streamlit (shows retrieval steps and timings) | https://localhost:8501 |
| API docs | https://localhost:8000/openapi |

The browser warns about the certificate the first time. Import https://localhost:8000/ca.crt
as a trusted root to stop that.

## Run without Docker

Needs Python 3.11+ and [Ollama](https://ollama.com/download).

```bash
ollama pull qwen2.5:1.5b
python -m venv .venv
.venv\Scripts\activate                # Linux/macOS: source .venv/bin/activate
pip install -e . -c requirements.lock.txt
python scripts/collect.py --domain protocols
python scripts/ingest.py --domain protocols
python -m papilot
```

## API

Sign in returns an access token (15 min) and a refresh token (60 min). Each refresh gives a new
pair and revokes the old one.

```bash
curl -s -o ca.crt http://localhost:8000/ca.crt
curl -s --cacert ca.crt https://localhost:8000/auth/token \
     -d username=admin --data-urlencode 'password=YOUR-PASSWORD' > tokens.json
TOKEN=$(python3 -c 'import json; print(json.load(open("tokens.json"))["access_token"])')

curl -N --cacert ca.crt https://localhost:8000/chat \
     -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
     -d '{"question": "What are the three QoS levels in MQTT?"}'

REFRESH=$(python3 -c 'import json; print(json.load(open("tokens.json"))["refresh_token"])')
curl -s --cacert ca.crt https://localhost:8000/auth/refresh \
     -H "Content-Type: application/json" -d "{\"refresh_token\": \"$REFRESH\"}" > tokens.json
```

On Windows use `curl.exe` and add `--ssl-no-revoke`.

## Add your own documents

PDF, DOCX, TXT, MD and HTML are indexed. There is no folder watcher: a file is only searchable
after it has been indexed, which each option below does for you.

| Option | Who sees it | Re-index needed |
|---|---|---|
| Chat page, paperclip button | only you | no, indexed on upload |
| `POST /documents` (admin) | everyone | no, indexed on upload |
| Copy into a folder, then `POST /ingest` (admin) | everyone | yes, the call does it |

Upload as admin, shared with all users (domain `mydocs` unless you set another):

```bash
curl -s --cacert ca.crt https://localhost:8000/documents -H "Authorization: Bearer $TOKEN" \
     -F files=@manual.pdf -F files=@notes.docx -F domain=mydocs
```

Or copy files to `data/domains/<domain>/raw/manual/` and index that folder (without Docker;
in Docker that folder is inside a volume, so upload instead). Only new or changed
text is embedded again.

```bash
curl -s --cacert ca.crt https://localhost:8000/ingest -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" -d '{"domain": "mydocs", "collect": false}'
```

Without Docker the same works from the command line:
`python scripts/add_knowledge.py manual.pdf --domain mydocs`.

In every case the running service uses the new index on the next question. No restart is
needed, also when the index was built by another process such as the command line above.

## Settings

Optional, in `.env` (see `.env.example`).

| Setting | Default | |
|---|---|---|
| `GEN_MODEL` | `qwen2.5:1.5b` | LLM used for answers |
| `EXTRA_MODELS` | empty | more models to pick in the chat |
| `GENERAL_KNOWLEDGE` | `always` | `always`, `fallback` or `off` (documents only) |
| `AUTO_INGEST` | `protocols` | packs indexed on first start |
| `TLS_HOSTS` | empty | extra host names for the certificate |

## Sources

Documents are downloaded from their public sources on first start and are not part of this
repository: [RFC Editor](https://www.rfc-editor.org/), [OASIS MQTT](https://docs.oasis-open.org/mqtt/mqtt/v5.0/os/mqtt-v5.0-os.html),
[grpc.io](https://grpc.io/docs/guides/), [wamp-proto.org](https://wamp-proto.org/),
[Asterisk](https://docs.asterisk.org/), [PJSIP](https://docs.pjsip.org/en/latest/),
[U.S. DOE](https://www.energy.gov/), [NASA PCoE](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/),
[LogHub](https://github.com/logpai/loghub). Models: qwen2.5 (Apache-2.0) via
[Ollama](https://ollama.com/library), all-MiniLM-L6-v2 (Apache-2.0).

## Author

Ngoc Phuong Chau. Built with help from Claude.

## Licence

MIT
