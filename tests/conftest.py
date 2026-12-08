import pytest


@pytest.fixture(autouse=True)
def _no_ambient_admin_key(monkeypatch):
    # A GEO_RLM_ADMIN_KEY exported in the shell (for docker compose) must not change test
    # behaviour; tests that need a key set their own.
    monkeypatch.delenv("GEO_RLM_ADMIN_KEY", raising=False)
    # Admin routes fail closed without a key; tests that set none run in explicit dev mode.
    monkeypatch.setenv("GEO_RLM_INSECURE_NO_ADMIN", "1")
