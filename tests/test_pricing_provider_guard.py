"""Unit test for pricing provider null check guard in glc_v5."""

from glc.pricing import estimate_usd


def test_estimate_usd_null_provider_returns_zero():
    """Verify empty or None provider returns 0.0 USD without throwing error."""
    assert estimate_usd("", 100, 100) == 0.0
    assert estimate_usd(None, 100, 100) == 0.0
