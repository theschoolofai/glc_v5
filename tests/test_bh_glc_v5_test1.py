"""A deny rule must not be evadable by respelling the same path.

`_normalize_path_for_glob` expands `~` so that "the same file spelled
absolutely" still hits a tilde deny rule (see
tests/test_policy_matcher_hardening.py::test_absolute_path_matches_tilde_rule).
It does not collapse `..`, so the same file spelled with one traversal
segment walks straight past the rule and lands on default-allow.
"""

from __future__ import annotations

import os
import threading

from glc.policy.engine import PolicyEngine
from glc.policy.schemas import PolicyConfig, PolicyRule

OWNER = {"channel": "telegram", "trust_level": "owner_paired"}


def _engine(rule: PolicyRule) -> PolicyEngine:
    eng = PolicyEngine.__new__(PolicyEngine)
    eng._lock = threading.Lock()
    eng.config = PolicyConfig(rules=[rule])
    return eng


def _deny_documents(pattern: str = "~/Documents/**") -> PolicyEngine:
    return _engine(
        PolicyRule(
            tool="file.delete",
            trust_level="*",
            action="deny",
            reason="no deleting Documents",
            condition={"path_glob": pattern},
        )
    )


def test_dotdot_respelling_does_not_evade_glob():
    """`~/Downloads/../Documents/x` IS `~/Documents/x` and must be denied."""
    eng = _deny_documents()
    direct = os.path.expanduser("~/Documents/taxes.pdf")
    sneaky = os.path.expanduser("~/Downloads/../Documents/taxes.pdf")
    assert os.path.normpath(sneaky) == os.path.normpath(direct)

    assert eng.evaluate({"name": "file.delete", "arguments": {"path": direct}}, OWNER).action == "deny"
    v = eng.evaluate({"name": "file.delete", "arguments": {"path": sneaky}}, OWNER)
    assert v.action == "deny", v


def test_dotdot_respelling_does_not_evade_single_star_glob():
    """Same bypass with a single-`*` rule, which takes the fnmatch branch."""
    eng = _deny_documents("~/Documents/*")
    sneaky = os.path.expanduser("~/Downloads/../Documents/taxes.pdf")
    v = eng.evaluate({"name": "file.delete", "arguments": {"path": sneaky}}, OWNER)
    assert v.action == "deny", v


def test_unrelated_path_still_allowed():
    """Normalising must not over-deny: a genuinely different path still passes."""
    eng = _deny_documents()
    v = eng.evaluate(
        {"name": "file.delete", "arguments": {"path": os.path.expanduser("~/Downloads/cat.png")}},
        OWNER,
    )
    assert v.action == "allow", v
