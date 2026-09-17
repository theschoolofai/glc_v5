"""`reasoning: "off"` must actually turn Gemini thinking off.

gemini-2.5-flash thinks by default, and its thinking tokens are charged against
`maxOutputTokens`. The adapter used to emit no `thinkingConfig` for "off", so the
model kept thinking: S17Code's researcher (max_tokens 1600, reasoning "off") got
replies cut off mid-JSON, finishReason MAX_TOKENS, and discarded readable
evidence as "research assessment was not valid JSON" — 6/6 in one live run.
"""

from __future__ import annotations

import pytest

from glc import providers as P


class _R:
    status_code = 200
    text = ""

    def json(self):
        return {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1},
        }


def _capture(monkeypatch) -> list[dict]:
    seen: list[dict] = []

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, **kw):
            seen.append(json)
            return _R()

    monkeypatch.setattr(P.httpx, "AsyncClient", lambda **kw: _Client())
    return seen


def _provider(model: str) -> P.GeminiProvider:
    return P.GeminiProvider("k", model, cache_store=None)


@pytest.mark.asyncio
async def test_off_sets_a_zero_thinking_budget_on_a_budget_model(monkeypatch):
    seen = _capture(monkeypatch)
    out = await _provider("gemini-2.5-flash").chat(
        [{"role": "user", "content": "hi"}], reasoning="off", max_tokens=1600
    )
    assert seen[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert out["reasoning_applied"] is True


@pytest.mark.asyncio
async def test_off_asks_for_the_lowest_level_on_a_level_model(monkeypatch):
    seen = _capture(monkeypatch)
    await _provider("gemini-3-flash-preview").chat(
        [{"role": "user", "content": "hi"}], reasoning="off", max_tokens=1600
    )
    assert seen[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-4-pro"])
async def test_off_reaches_a_model_published_after_this_list(monkeypatch, model):
    """A named-release list cannot know next quarter's model. gemini-3.5-flash
    fell through to "no thinking knob", so "off" sent nothing and it kept
    thinking: 1600-token researcher replies came back cut off mid-JSON."""
    seen = _capture(monkeypatch)
    out = await _provider(model).chat([{"role": "user", "content": "hi"}], reasoning="off", max_tokens=1600)
    assert seen[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert out["reasoning_applied"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-2.0-flash"])
async def test_off_stays_silent_for_a_model_with_no_thinking_knob(monkeypatch, model):
    seen = _capture(monkeypatch)
    out = await _provider(model).chat([{"role": "user", "content": "hi"}], reasoning="off")
    assert "thinkingConfig" not in seen[0]["generationConfig"]
    assert out["reasoning_applied"] is False


@pytest.mark.asyncio
async def test_no_dial_still_sends_nothing(monkeypatch):
    seen = _capture(monkeypatch)
    await _provider("gemini-2.5-flash").chat([{"role": "user", "content": "hi"}])
    assert "thinkingConfig" not in seen[0]["generationConfig"]
