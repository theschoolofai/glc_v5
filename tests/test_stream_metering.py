"""A streamed /v1/chat call must cost what it cost.

`gen()` metered every stream with an empty `Usage()`, so the ledger recorded
$0.00 and zero tokens for a call the provider really billed. Because the budget
controller derives spend from that ledger, `"stream": true` was a way around
any ceiling: the projection was checked, but the spend never accumulated, so
the next call always looked like the first.
"""

from __future__ import annotations

import inspect
import json

import pytest
from fastapi.testclient import TestClient

from glc import db
from glc import providers as P
from glc.economics import budget as B

MODEL = "gemini-2.5-flash"  # priced in the shipped pricing.yaml


class FakeProvider:
    """Answers with real token counts, streamed and unstreamed alike."""

    model = MODEL
    capabilities = {"tools": True, "reasoning": True, "structured": True, "vision": True}

    def _result(self):
        return {
            "text": "hello world",
            "model": self.model,
            "tool_calls": [],
            "stop_reason": "end_turn",
            "input_tokens": 200_000,
            "output_tokens": 200_000,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "tool_call_dialect": "none",
            "reasoning_applied": False,
        }

    async def chat(self, messages, **kw):
        return self._result()

    async def stream(self, messages, **kw):
        # Exactly what BaseProvider.stream does: text, then the usage sentinel.
        yield "hello world"
        r = self._result()
        yield P._usage_chunk(
            input_tokens=r["input_tokens"],
            output_tokens=r["output_tokens"],
            model=r["model"],
        )


@pytest.fixture
def client():
    import glc.main as m

    with TestClient(m.app) as c:
        c.app.state.router.providers["ollama"] = FakeProvider()  # cooldown 0 in LIMITS
        c.app.state.router.order = ["ollama"]
        yield c


def _chat(client, **extra):
    body = {"prompt": "hi", "provider": "ollama", "model": MODEL,
            "max_tokens": 1000, "session": "run-1"}
    body.update(extra)
    return client.post("/v1/chat", json=body)


def test_a_streamed_call_reaches_the_ledger(client):
    assert _chat(client, stream=True).status_code == 200
    row = db.recent(limit=1)[0]
    assert row["input_tokens"] == 200_000
    assert row["output_tokens"] == 200_000
    assert row["usd"] > 0, "a streamed call was recorded as free"


def test_the_budget_ceiling_binds_for_streams_too(client):
    B.get_controller().set_limit("session:run-1", 0.50, period="lifetime")
    codes = [_chat(client, stream=True).status_code for _ in range(6)]
    assert 402 in codes, f"the ceiling never refused a stream: {codes}"


def test_streaming_and_non_streaming_cost_the_same(client):
    assert _chat(client, session="a").status_code == 200
    assert _chat(client, stream=True, session="b").status_code == 200
    assert db.spend_usd("session", "b", since=0.0) == pytest.approx(
        db.spend_usd("session", "a", since=0.0)
    )


def test_the_usage_sentinel_is_never_sent_to_the_client(client):
    body = _chat(client, stream=True).text
    assert P.USAGE_CHUNK_PREFIX not in body
    frames = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    deltas = "".join(f.get("delta", "") for f in frames)
    assert deltas == "hello world"
    done = frames[-1]
    assert done["done"] is True
    assert done["input_tokens"] == 200_000
    assert done["cost"]["total_usd"] > 0


def test_the_openai_stream_asks_the_server_for_token_counts():
    source = inspect.getsource(P.OpenAICompatProvider.stream)
    # The server only reports usage on a stream if you ask for it.
    assert "stream_options" in source and "include_usage" in source
    # And a server that does not know the option must not lose its stream.
    assert "400" in source
