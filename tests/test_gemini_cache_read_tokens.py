"""Gemini's reported cached-token count must win over the gateway's estimate.

On a prompt-cache hit the adapter pre-filled `cache_read_tokens` with
`len(cacheable_text) // 4` — a guess — and then only replaced it with the
number Gemini actually reported *if the guess had been zero*. So on every real
cache hit the guess won. That figure is priced by glc.economics.pricing and
written to the ledger's cache_read_tokens column, so the bill was computed from
a character count rather than from what the provider said it charged for.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from glc import providers

MODEL = "gemini-2.5-flash"
SYSTEM = "S" * 4000  # over the 1000-char threshold; // 4 == 1000 estimated tokens
ESTIMATE = len(SYSTEM) // 4
REPORTED = 137  # what "Gemini" says it actually read from cache


class _CacheHit:
    """A cache store that always reports a hit (create_tokens == 0)."""

    async def get_or_create(self, api_key, model, text, base_url):
        return "cachedContents/existing", 0


def _gemini_response(cached_content_token_count):
    usage = {"promptTokenCount": 10, "candidatesTokenCount": 5}
    if cached_content_token_count is not None:
        usage["cachedContentTokenCount"] = cached_content_token_count
    return {
        "candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
        "usageMetadata": usage,
    }


@pytest.fixture
def gemini(monkeypatch):
    """Run GeminiProvider.chat against a stubbed endpoint; return the result."""

    async def run(cached_content_token_count):
        class FakeClient:
            def __call__(self, *a, **kw):
                return self

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, json=None):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: _gemini_response(cached_content_token_count),
                    text="",
                )

        monkeypatch.setattr(providers.httpx, "AsyncClient", FakeClient())
        p = providers.GeminiProvider("key-one", MODEL, _CacheHit())
        return await p.chat([{"role": "user", "content": "hi"}], system_blocks=SYSTEM, cache_system=True)

    return run


async def test_the_reported_count_wins_over_the_estimate(gemini):
    result = await gemini(REPORTED)
    assert result["cache_read_input_tokens"] == REPORTED, (
        "the character estimate displaced the count Gemini actually reported"
    )


async def test_the_estimate_is_only_a_fallback(gemini):
    # A response with no cachedContentTokenCount at all: the estimate stands in
    # rather than reporting zero cached reads on a call that had a cache hit.
    result = await gemini(None)
    assert result["cache_read_input_tokens"] == ESTIMATE


async def test_a_reported_zero_means_zero(gemini):
    # "The cache was not used" is an answer, not a missing value — it must not
    # resurrect the guess and bill for a cache read that did not happen.
    result = await gemini(0)
    assert result["cache_read_input_tokens"] == 0
