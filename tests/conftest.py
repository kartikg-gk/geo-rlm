import pytest


@pytest.fixture(autouse=True)
def _no_ambient_admin_key(monkeypatch):
    # A GEO_RLM_ADMIN_KEY exported in the shell (for docker compose) must not change test
    # behaviour; tests that need a key set their own.
    monkeypatch.delenv("GEO_RLM_ADMIN_KEY", raising=False)
