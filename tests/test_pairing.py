"""Pairing flow — code generation, expiry, validation."""

from __future__ import annotations

import secrets
import time

import pytest

from glc.security.pairing import CODE_TTL_SECONDS, PairingCodeSpaceExhausted, PairingStore


def test_issue_code_is_six_digits():
    store = PairingStore()
    code, exp = store.issue_code("telegram", "42", "me")
    assert len(code) == 6 and code.isdigit()
    assert exp > time.time()


def test_confirm_creates_pairing():
    store = PairingStore()
    code, _ = store.issue_code("telegram", "42", "me", requested_trust_level="user_paired")
    rec = store.confirm_code(code)
    assert rec is not None
    assert rec.trust_level == "user_paired"
    assert store.lookup("telegram", "42") is not None


def test_expired_code_is_rejected(monkeypatch):
    store = PairingStore()
    code, _ = store.issue_code("telegram", "42", "me")
    # Move time forward past the TTL
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + CODE_TTL_SECONDS + 1)
    assert store.confirm_code(code) is None


def test_unknown_code_returns_none():
    store = PairingStore()
    assert store.confirm_code("000000") is None


def test_owner_paired_classification():
    store = PairingStore()
    rec = store.force_pair_owner("webui", "owner-1")
    assert rec.trust_level == "owner_paired"
    found = store.lookup("webui", "owner-1")
    assert found is not None
    assert found.trust_level == "owner_paired"


def test_owners_only_returns_owner_paired():
    store = PairingStore()
    store.force_pair_owner("telegram", "owner-1")
    code, _ = store.issue_code("telegram", "user-1", requested_trust_level="user_paired")
    store.confirm_code(code)
    owners = store.owners(channel="telegram")
    assert len(owners) == 1
    assert owners[0].channel_user_id == "owner-1"


def test_revoke_removes_pairing():
    store = PairingStore()
    store.force_pair_owner("matrix", "owner-1")
    assert store.revoke("matrix", "owner-1") is True
    assert store.lookup("matrix", "owner-1") is None


def test_code_collision_replaces_pending():
    store = PairingStore()
    code1, _ = store.issue_code("slack", "U1")
    code2, _ = store.issue_code("slack", "U1")
    # Two requests for the same user: latest pending wins (sane UX —
    # the user shouldn't have to remember which old code is live).
    if code1 != code2:
        assert store.confirm_code(code2) is not None


def _fixed_candidates(monkeypatch, *values: int):
    """Force secrets.randbelow to hand out `values` in order, repeating the
    last one forever so retry loops stay deterministic."""
    remaining = list(values)

    def fake_randbelow(_n: int) -> int:
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    monkeypatch.setattr(secrets, "randbelow", fake_randbelow)


def test_colliding_candidate_does_not_steal_another_users_pending_code(monkeypatch):
    # Both users draw 123456 first; the second issuance must retry instead of
    # overwriting U1's pending row, which would hand U1's code to U2.
    _fixed_candidates(monkeypatch, 123456, 123456, 654321)
    store = PairingStore()

    code1, _ = store.issue_code("slack", "U1", "one")
    code2, _ = store.issue_code("slack", "U2", "two")

    assert code1 == "123456"
    assert code2 == "654321"

    rec1 = store.confirm_code(code1)
    assert rec1 is not None
    assert rec1.channel_user_id == "U1"

    rec2 = store.confirm_code(code2)
    assert rec2 is not None
    assert rec2.channel_user_id == "U2"


def test_reissue_for_same_user_still_replaces_pending(monkeypatch):
    _fixed_candidates(monkeypatch, 111111, 222222)
    store = PairingStore()

    code1, _ = store.issue_code("slack", "U1")
    code2, _ = store.issue_code("slack", "U1")

    assert code1 != code2
    assert store.confirm_code(code1) is None
    rec = store.confirm_code(code2)
    assert rec is not None
    assert rec.channel_user_id == "U1"


def test_expired_colliding_code_is_reclaimed(monkeypatch):
    _fixed_candidates(monkeypatch, 424242)
    store = PairingStore()
    code1, _ = store.issue_code("slack", "U1")

    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + CODE_TTL_SECONDS + 1)

    code2, _ = store.issue_code("slack", "U2")
    assert code2 == code1
    rec = store.confirm_code(code2)
    assert rec is not None
    assert rec.channel_user_id == "U2"


def test_exhausted_code_space_fails_explicitly(monkeypatch):
    _fixed_candidates(monkeypatch, 999999)
    store = PairingStore()
    store.issue_code("slack", "U1")

    with pytest.raises(PairingCodeSpaceExhausted):
        store.issue_code("slack", "U2")

    # U1's live code survives the failed issuance.
    rec = store.confirm_code("999999")
    assert rec is not None
    assert rec.channel_user_id == "U1"
