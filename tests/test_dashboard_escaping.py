"""The dashboard must render ledger text as text, not as HTML.

`/v1/embed` writes the caller's `provider` string straight into the ledger,
and `static/dashboard.html` dropped ledger values into `innerHTML` with no
escaping — it was the only operator page without an escaper. One unauthenticated
POST could therefore leave script in the ledger that runs in the operator's
browser, on the gateway's own origin, every time they open the dashboard, and
it persists because the ledger is on disk.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "static"
PAYLOAD = "<img src=x onerror=alert(1)>"

#: Ledger fields the calls table interpolates. Every one is caller- or
#: provider-influenced, and every one must go through the escaper.
LEDGER_SINKS = (
    "provider|model|status|override|error|attempted|tool_dialect|router_decision"
)
#: One `${...}` interpolation from a template string.
INTERPOLATION = re.compile(r"\$\{([^{}]*)\}")


@pytest.fixture
def dashboard() -> str:
    return (STATIC / "dashboard.html").read_text()


def test_the_dashboard_has_an_escaper(dashboard):
    assert "const esc =" in dashboard, "dashboard.html defines no HTML escaper"


def test_no_ledger_field_is_interpolated_raw(dashboard):
    calls_table = dashboard[dashboard.index("async function loadCalls") :]
    field = re.compile(r"\bc\.(?:" + LEDGER_SINKS + r")\b")
    raw = [
        expr
        for expr in INTERPOLATION.findall(calls_table)
        if field.search(expr)
        # `${c.status === 'ok' ? 'ok' : 'err'}` only ever yields a fixed
        # literal, so a comparison is the one safe way to touch a field raw.
        and "esc(" not in expr
        and "===" not in expr
    ]
    assert not raw, f"rendered into innerHTML without escaping: {raw}"


def test_the_error_title_attribute_is_escaped(dashboard):
    # A quote in the error text would otherwise break out of title="...".
    assert 'title="${esc(' in dashboard


def test_a_posted_payload_reaches_the_dashboard_feed(app_client):
    # The delivery path: unauthenticated POST -> ledger -> GET /v1/calls -> page.
    app_client.post("/v1/embed", json={"text": "hi", "provider": PAYLOAD})
    row = app_client.get("/v1/calls").json()[0]
    assert PAYLOAD in row["provider"]
    assert PAYLOAD in row["override"]
    assert PAYLOAD in row["error"]


def test_every_operator_page_escapes(dashboard):
    # observability.html and channels.html already did; dashboard.html was the gap.
    for page in ("observability.html", "channels.html"):
        assert "esc" in (STATIC / page).read_text()
    assert "esc" in dashboard
