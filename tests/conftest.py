"""Shared fixtures. Unit tests never touch the real index, Ollama or the network."""

from __future__ import annotations

import pytest

from papilot import auth, retrieval, store
from papilot.config import get_settings

REAL_FIRST_PASSWORD = auth.generate_first_password  # the random one, for tests that need it


def _clear_caches() -> None:
    get_settings.cache_clear()
    store.reset_client()
    retrieval.clear_caches()
    auth._jwt_secret.cache_clear()
    auth._failures.clear()
    auth._locked_until.clear()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point every path setting at a temp dir, so tests cannot see or damage real data."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-that-is-long-enough-0123456789")
    monkeypatch.setenv("ADMIN_USER", "admin")
    # The first admin password is always generated; tests pin it to a known value.
    monkeypatch.setattr(auth, "generate_first_password", lambda: "admin-password-1")
    monkeypatch.setenv("MIN_VECTOR_SCORE", "0.3")
    monkeypatch.setenv("GENERAL_KNOWLEDGE", "off")  # tests opt in explicitly
    monkeypatch.setenv("FAST_ROUTE", "false")  # most agent tests script the planner
    monkeypatch.setenv("HYBRID_ALPHA", "0.5")
    _clear_caches()
    (tmp_path / "data" / "logs").mkdir(parents=True)
    (tmp_path / "data" / "domains").mkdir(parents=True)
    yield tmp_path
    _clear_caches()
