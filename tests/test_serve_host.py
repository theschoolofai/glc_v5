"""`glc serve` must bind loopback unless the operator asks for more.

The gateway holds every provider credential and exposes `/v1/chat`, the budget
controls and the operator dashboards with no data-plane token. README,
docs/ARCHITECTURE.md and glc/security/ssrf.py all state or assume that it
listens on 127.0.0.1; these tests pin that to the value actually handed to
uvicorn, and keep the two documented escape hatches working.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from glc import cli


@pytest.fixture
def served(monkeypatch):
    """Run `glc serve ...` with uvicorn stubbed, and return its kwargs."""
    import uvicorn

    captured: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: captured.update(kw))

    def run(*argv: str) -> dict:
        monkeypatch.setattr("sys.argv", ["glc", "serve", *argv])
        assert cli.main() == 0
        return captured

    return run


def test_serve_binds_loopback_by_default(served, monkeypatch):
    monkeypatch.delenv("GLC_HOST", raising=False)
    assert served()["host"] == "127.0.0.1"


def test_glc_host_still_opens_the_gateway_up(served, monkeypatch):
    monkeypatch.setenv("GLC_HOST", "0.0.0.0")
    assert served()["host"] == "0.0.0.0"


def test_host_flag_beats_the_default(served, monkeypatch):
    monkeypatch.delenv("GLC_HOST", raising=False)
    assert served("--host", "192.168.1.10")["host"] == "192.168.1.10"


def test_module_entrypoint_uses_the_same_default():
    # `python -m glc.main` must not be a second way onto every interface.
    import glc.main

    source = Path(glc.main.__file__).read_text()
    assert 'host="0.0.0.0"' not in source
    assert "DEFAULT_HOST" in source
