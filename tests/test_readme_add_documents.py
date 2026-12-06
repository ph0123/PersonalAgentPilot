"""The two admin ways in the README's 'Add your own documents' make text searchable at once."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from papilot import auth, retrieval
from papilot.api import app
from papilot.config import get_settings

pytestmark = pytest.mark.integration  # real embedding model, no LLM


def _admin_headers(client: TestClient) -> dict:
    auth.bootstrap_admin()
    r = client.post("/auth/token", data={"username": "admin", "password": "admin-password-1"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_upload_and_folder_ingest_are_searchable_without_restart(sandbox):
    client = TestClient(app)
    headers = _admin_headers(client)

    text = b"The Borealis-9 pump must be serviced every 750 operating hours."
    r = client.post(
        "/documents",
        headers=headers,
        files=[("files", ("pump.txt", text))],
        data={"domain": "mydocs"},
    )
    assert r.status_code == 201, r.text
    assert retrieval.search("Borealis-9 pump service interval")[0].source == "pump.txt"

    folder = get_settings().domains_dir / "mydocs" / "raw" / "manual"
    (folder / "valve.txt").write_text(
        "The Aurora-3 valve is replaced after 12000 switching cycles.", encoding="utf-8"
    )
    r = client.post("/ingest", headers=headers, json={"domain": "mydocs", "collect": False})
    assert r.status_code == 200, r.text
    assert retrieval.search("Aurora-3 valve replacement")[0].source == "valve.txt"


def test_a_running_service_sees_documents_indexed_by_another_process(sandbox):
    """The CLI runs in its own process; the service must pick that up without a restart."""
    import os
    import subprocess
    import sys

    def add_in_other_process(name: str, text: str) -> None:
        code = (
            "import sys; from papilot.knowledge import add_documents; "
            "add_documents([(sys.argv[1], sys.argv[2].encode())], 'mydocs')"
        )
        subprocess.run([sys.executable, "-c", code, name, text], env=os.environ, check=True)

    add_in_other_process(
        "pump.txt", "The Borealis-9 pump must be serviced every 750 operating hours."
    )
    assert retrieval.search("Borealis-9 pump service interval")[0].source == "pump.txt"
    add_in_other_process(
        "valve.txt", "The Aurora-3 valve is replaced after 12000 switching cycles."
    )
    assert retrieval.search("Aurora-3 valve replacement")[0].source == "valve.txt"
