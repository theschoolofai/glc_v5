"""A Gemini prompt-cache entry belongs to the key that created it.

`build_providers` gives every numbered key of the Gemini pool the *same*
GeminiCache instance, and the cache key was SHA-256(model, system_text) — no
credential in it. So a `cachedContents` handle minted under GEMINI_API_KEY_1
was handed to a request authenticated with GEMINI_API_KEY_2. Those resources
belong to the project of the key that created them, so Gemini rejects the
reuse and the call fails.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from glc import providers
from glc.cache import GeminiCache
from glc.cache import gemini as gemini_cache_module

MODEL = "gemini-2.5-flash"
SYSTEM = "S" * 2000  # over the 1000-char threshold that turns caching on


class _FakeGemini:
    """Stands in for the cachedContents endpoint. Mints one handle per API key,
    the way the real service does — a resource belongs to its key's project."""

    def __init__(self) -> None:
        self.mints: list[str] = []

    def __call__(self, *a, **kw):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None):
        api_key = url.split("key=", 1)[1]
        self.mints.append(api_key)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "name": f"cachedContents/for-{api_key}",
                "usageMetadata": {"totalTokenCount": 500},
            },
        )


async def test_a_handle_minted_by_one_key_is_never_reused_by_another(monkeypatch):
    """The bug, end to end, through the public API only."""
    fake = _FakeGemini()
    monkeypatch.setattr(gemini_cache_module.httpx, "AsyncClient", fake)
    cache = GeminiCache(ttl_seconds=300)
    endpoint = "https://generativelanguage.googleapis.com/v1beta"

    first, _ = await cache.get_or_create("key-one", MODEL, SYSTEM, endpoint)
    assert first == "cachedContents/for-key-one"

    # gemini_2 asks for the same prompt with its own credential.
    second, _ = await cache.get_or_create("key-two", MODEL, SYSTEM, endpoint)

    assert second != first, (
        "gemini_2 was handed a cachedContents handle minted with gemini_1's key; "
        "Gemini rejects it because the resource belongs to the other key's project"
    )
    assert second == "cachedContents/for-key-two"
    assert fake.mints == ["key-one", "key-two"], "the second key never minted its own entry"


def test_the_key_is_part_of_the_cache_key():
    assert GeminiCache._key("key-one", MODEL, SYSTEM) != GeminiCache._key("key-two", MODEL, SYSTEM)
    assert GeminiCache._key("key-one", MODEL, SYSTEM) == GeminiCache._key("key-one", MODEL, SYSTEM)


def test_the_raw_key_is_never_stored_in_the_cache_key():
    assert "key-one" not in GeminiCache._key("key-one", MODEL, SYSTEM)


async def test_a_second_key_does_not_reuse_the_first_keys_handle():
    cache = GeminiCache(ttl_seconds=300)
    minted = "cachedContents/minted-by-key-one"
    cache._store[GeminiCache._key("key-one", MODEL, SYSTEM)] = (minted, 1e18)

    # key-one still gets its own entry back, for free.
    assert await cache.get_or_create("key-one", MODEL, SYSTEM, "https://example.invalid") == (
        minted,
        0,
    )

    # key-two must NOT be handed key-one's handle. With no reachable endpoint
    # the mint fails and it correctly falls back to no cache.
    name, _tokens = await cache.get_or_create("key-two", MODEL, SYSTEM, "https://example.invalid")
    assert name != minted


def test_the_pool_shares_one_cache_object(monkeypatch):
    # Not a bug on its own — it is why the key has to be in the cache key.
    monkeypatch.setenv("GEMINI_API_KEY_1", "key-one")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key-two")
    pool = providers.build_providers(GeminiCache(ttl_seconds=300))
    assert {"gemini_1", "gemini_2"} <= set(pool)
    assert pool["gemini_1"].cache_store is pool["gemini_2"].cache_store
    assert pool["gemini_1"].api_key != pool["gemini_2"].api_key


@pytest.mark.parametrize("field", ["model", "text"])
def test_model_and_prompt_still_separate_entries(field):
    base = GeminiCache._key("k", MODEL, SYSTEM)
    other = (
        GeminiCache._key("k", "gemini-2.5-pro", SYSTEM)
        if field == "model"
        else GeminiCache._key("k", MODEL, SYSTEM + "!")
    )
    assert base != other
