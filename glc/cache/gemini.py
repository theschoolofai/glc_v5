"""Gemini prompt cache: SHA-256-keyed reuse of cached system content.

Implicit prefix caching on OpenAI-compat providers does not need a module —
the gateway just keeps system byte-stable across calls and the upstream takes
care of the rest. So this module is Gemini-only.
"""

from __future__ import annotations

import asyncio
import hashlib
import time

import httpx


class GeminiCache:
    """Maps SHA-256(api_key, model, system_text) -> (cache_resource_name, expires_at).

    One instance is shared by every provider in the gateway, including each
    numbered key of the Gemini pool. A `cachedContents` resource belongs to the
    project of the key that created it, so the key has to be part of the
    identity of a cache entry — otherwise `gemini_2` reuses a handle minted by
    `gemini_1` and Gemini rejects the call.
    """

    def __init__(self, ttl_seconds: int = 300):
        self.ttl = ttl_seconds
        self._store: dict[str, tuple[str, float]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _key(api_key: str, model: str, text: str) -> str:
        # The key is hashed in, never stored: this dict must not become a
        # second place credentials live.
        h = hashlib.sha256()
        h.update((api_key or "").encode())
        h.update(b"\x00")
        h.update(model.encode())
        h.update(b"\x00")
        h.update(text.encode())
        return h.hexdigest()

    async def get_or_create(
        self, api_key: str, model: str, text: str, base_url: str
    ) -> tuple[str | None, int]:
        """Returns (cache_resource_name|None, cache_creation_input_tokens).
        cache_creation_input_tokens is non-zero only when we mint a fresh entry.
        """
        key = self._key(api_key, model, text)
        now = time.time()
        async with self._lock:
            if key in self._store:
                name, exp = self._store[key]
                if exp > now + 5:
                    return name, 0
                self._store.pop(key, None)

        # Mint a new cached content. Gemini requires the content list.
        url = f"{base_url}/cachedContents?key={api_key}"
        body = {
            "model": f"models/{model}",
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "ttl": f"{self.ttl}s",
        }
        try:
            async with httpx.AsyncClient(timeout=60) as c:
                r = await c.post(url, json=body)
                if r.status_code != 200:
                    return None, 0
                d = r.json()
                name = d.get("name")  # "cachedContents/<id>"
                usage = d.get("usageMetadata") or {}
                tokens = usage.get("totalTokenCount", 0) or len(text) // 4
                if not name:
                    return None, 0
                async with self._lock:
                    self._store[key] = (name, now + self.ttl)
                return name, tokens
        except Exception:
            return None, 0
