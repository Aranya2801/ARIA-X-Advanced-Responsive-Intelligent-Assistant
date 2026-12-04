from datetime import datetime

import pytest

from aria.agents.task import clean_title
from aria.llm.offline import safe_eval
from aria.nlu.timeparse import parse_due
from aria.nlu.tone import detect_tone
from aria.security.auth import create_token, decode_token, hash_password, verify_password
from aria.security.middleware import TokenBucket
from aria.voice import speakable

FRI = datetime(2026, 12, 4, 15, 30)


@pytest.mark.parametrize("text,expected", [
    ("in 20 minutes to check the oven", datetime(2026, 12, 4, 15, 50)),
    ("at 7 pm to call mom", datetime(2026, 12, 4, 19, 0)),
    ("tomorrow at 9 to email ravi", datetime(2026, 12, 5, 9, 0)),
    ("on monday at 10", datetime(2026, 12, 7, 10, 0)),
    ("tonight", datetime(2026, 12, 4, 20, 0)),
    ("two hours from now", datetime(2026, 12, 4, 17, 30)),
    ("at 2 pm", datetime(2026, 12, 5, 14, 0)),  # already past today -> tomorrow
])
def test_parse_due(text, expected):
    due, _ = parse_due(text, FRI)
    assert due == expected


def test_parse_due_none():
    assert parse_due("buy milk", FRI) == (None, "buy milk")


@pytest.mark.parametrize("text,title", [
    ("remind me to call mom", "call mom"),
    ("add buy milk to my to do list", "buy milk"),
    ("please remind me about the meeting", "the meeting"),
])
def test_clean_title(text, title):
    assert clean_title(text) == title


def test_safe_eval():
    assert safe_eval("2 + 3 * 4") == 14
    with pytest.raises(ValueError):
        safe_eval("__import__('os')")
    with pytest.raises(ValueError):
        safe_eval("9 ** 9999")


def test_tone():
    assert detect_tone("ugh this is not working again") == "frustrated"
    assert detect_tone("what's the weather") == "neutral"


def test_password_roundtrip():
    h = hash_password("correct horse", rounds=4)
    assert verify_password("correct horse", h)
    assert not verify_password("wrong", h)


def test_jwt_roundtrip(settings):
    assert decode_token(create_token(42, settings), settings) == 42
    assert decode_token("garbage", settings) is None


def test_token_bucket():
    b = TokenBucket(per_minute=60, burst=2)
    assert b.allow("x", now=0)[0]
    assert b.allow("x", now=0)[0]
    assert not b.allow("x", now=0)[0]
    assert b.allow("x", now=1.1)[0]  # one token per second


def test_speakable_strips_markdown():
    assert speakable("**Hi** see `x` and [docs](http://a.b) [1]") == "Hi see x and docs"
