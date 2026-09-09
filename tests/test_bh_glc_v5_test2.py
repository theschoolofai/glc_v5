"""GET /v1/channels/{name}/webhook must fail closed with no verify token.

The handler compares the caller-supplied `hub.verify_token` against
`os.environ.get(f"{NAME}_VERIFY_TOKEN", "")`. When the variable is unset or
empty, both sides are "" and `hmac.compare_digest("", "")` is True, so any
anonymous caller completes Meta's subscription handshake and gets the
challenge echoed back.

Compare `glc.channels.catalogue.whatsapp.adapter.verify_meta_signature`,
which fails closed on the same condition (`if not secret: return False`).
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from glc.routes.channels import router


@pytest.fixture()
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_unset_verify_token_does_not_verify(client, monkeypatch):
    monkeypatch.delenv("WHATSAPP_VERIFY_TOKEN", raising=False)
    r = client.get(
        "/v1/channels/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.challenge": "PWNED"},
    )
    assert r.status_code == 403, (r.status_code, r.text)


def test_empty_verify_token_does_not_verify(client, monkeypatch):
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "")
    r = client.get(
        "/v1/channels/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "", "hub.challenge": "PWNED"},
    )
    assert r.status_code == 403, (r.status_code, r.text)


def test_configured_token_still_verifies(client, monkeypatch):
    """Failing closed must not break the real handshake."""
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "s3cret")
    r = client.get(
        "/v1/channels/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "s3cret", "hub.challenge": "12345"},
    )
    assert r.status_code == 200
    assert r.text == "12345"


def test_wrong_token_is_rejected(client, monkeypatch):
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "s3cret")
    r = client.get(
        "/v1/channels/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "12345"},
    )
    assert r.status_code == 403
