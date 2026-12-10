"""Tests for src/greeting_phrases.py selection and time-of-day routing."""
from __future__ import annotations

import datetime
import random

import pytest

import greeting_phrases as gp


def test_phrase_catalogs_are_populated_and_clean():
    assert len(gp.GREETING_PHRASES) >= 100
    assert len(gp.GLADOS_GREETINGS) >= 25
    for phrase in gp.GREETING_PHRASES + gp.GLADOS_GREETINGS:
        assert isinstance(phrase, str)
        assert phrase.strip() == phrase
        assert len(phrase) > 0


def test_get_random_greeting_draws_from_combined_pool():
    all_phrases = set(gp.GREETING_PHRASES + gp.GLADOS_GREETINGS)
    random.seed(42)
    for _ in range(50):
        assert gp.get_random_greeting() in all_phrases


def test_get_glados_greeting_draws_only_from_glados_pool():
    glados_set = set(gp.GLADOS_GREETINGS)
    random.seed(7)
    for _ in range(30):
        assert gp.get_glados_greeting() in glados_set


@pytest.mark.parametrize(
    ("hour", "expected_keywords"),
    [
        (5, ("morning", "rise", "day", "dawn")),
        (11, ("morning", "rise", "day", "dawn")),
        (12, ("afternoon", "day", "midday")),
        (16, ("afternoon", "day", "midday")),
        (17, ("evening",)),
        (21, ("evening",)),
        (0, ("night", "midnight", "late", "nocturnal", "work")),
        (4, ("night", "midnight", "late", "nocturnal", "work")),
        (22, ("night", "midnight", "late", "nocturnal", "work")),
        (23, ("night", "midnight", "late", "nocturnal", "work")),
    ],
)
def test_get_time_aware_greeting_respects_hour_buckets(monkeypatch, hour, expected_keywords):
    class FixedDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 10, hour, 30, 0)

    monkeypatch.setattr(datetime, "datetime", FixedDateTime)
    random.seed(hour)
    for _ in range(15):
        greeting = gp.get_time_aware_greeting()
        assert isinstance(greeting, str)
        assert any(kw in greeting.lower() for kw in expected_keywords), (
            f"Unexpected greeting {greeting!r} for hour={hour}"
        )


def test_get_mixed_greeting_probability_branches(monkeypatch):
    monkeypatch.setattr(gp.random, "random", lambda: 0.1)
    assert gp.get_mixed_greeting() in gp.GLADOS_GREETINGS

    class MorningDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 10, 8, 0, 0)

    monkeypatch.setattr(datetime, "datetime", MorningDateTime)
    monkeypatch.setattr(gp.random, "random", lambda: 0.9)
    greeting = gp.get_mixed_greeting()
    assert any(k in greeting.lower() for k in ("morning", "rise", "day", "dawn"))
