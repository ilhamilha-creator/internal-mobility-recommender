"""Chat engine: deterministic intent routing + answer validation.

The LLM is OFF in tests (no Ollama) — these tests pin the grounded fallback:
intent classification, entity extraction, clarify messages, and the ID
re-validation that prevents hallucinated citations.
"""
from __future__ import annotations

import pytest

from src.explain.chat import ChatEngine, _extract_ids, classify


@pytest.mark.parametrize("q,expected", [
    ("pourquoi PRJ-0003 pour USR-0005 ?", "explain"),
    ("why PRJ-0003 for USR-0005", "explain"),
    ("projets pour USR-0005", "reco"),
    ("que recommander à USR-0005", "reco"),
    ("PRJ-0003", "match"),
    ("est-ce que PRJ-0003 matche USR-0005", "match"),
    ("formations Rust", "search"),
    ("combien de projets tremplin ?", "stats"),
    ("parcours pour devenir data engineer USR-0005", "path"),
    ("bonjour", "help"),
    ("USR-0005 PRJ-0003", "explain"),   # bare pair → richest intent
    ("blabla sans rapport", "unknown"),
])
def test_classify(q, expected):
    assert classify(q)[0] == expected


def test_extract_ids():
    assert _extract_ids("pour USR-0005 voir PRJ-0003 et FRM-0007") == \
        ["USR-0005", "PRJ-0003", "FRM-0007"]


def test_validate_rejects_hallucinated_ids():
    facts = {"user": "USR-0005", "project": "PRJ-0003"}
    assert ChatEngine._validate("PRJ-0003 correspond à USR-0005.", facts)
    assert not ChatEngine._validate("PRJ-9999 est idéal pour USR-0005.", facts)
    assert not ChatEngine._validate("", facts)


def test_unknown_gets_help_not_crash():
    # classify unknown → _f_help template; no store needed if we bypass engine
    intent, _ = classify("xyzzy")
    assert intent == "unknown"
