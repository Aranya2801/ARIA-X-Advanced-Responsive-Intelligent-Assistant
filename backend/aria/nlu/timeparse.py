"""Parse the time part of reminders like "remind me in 20 minutes to ...".

Handles the phrasings people actually say to an assistant; it's not a
general date parser. Returns (due_datetime_or_None, text_with_time_removed).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
        "thirty": 30, "forty": 40, "forty five": 45, "half an": 0.5}
_UNITS = {"min": "minutes", "minute": "minutes", "minutes": "minutes", "mins": "minutes",
          "hour": "hours", "hours": "hours", "hr": "hours", "hrs": "hours",
          "day": "days", "days": "days", "week": "weeks", "weeks": "weeks",
          "second": "seconds", "seconds": "seconds", "sec": "seconds", "secs": "seconds"}
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_PARTS = {"morning": 9, "noon": 12, "afternoon": 15, "evening": 18, "tonight": 20, "night": 21}

_REL = re.compile(
    r"\b(?:in|after)\s+(\d+(?:\.\d+)?|" + "|".join(sorted(_NUM, key=len, reverse=True)) + r")\s+"
    r"(" + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")\b", re.I)
_FROM_NOW = re.compile(r"\b(\d+|" + "|".join(_NUM) + r")\s+(" + "|".join(_UNITS) + r")\s+from now\b", re.I)
_CLOCK = re.compile(r"\bat\s+(\d{1,2})(?:[:. ](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\b", re.I)
_BARE_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)
_DAY = re.compile(r"\b(?:on\s+)?(today|tonight|tomorrow|day after tomorrow|" + "|".join(_DAYS) + r")\b", re.I)
_PART = re.compile(r"\b(?:in the |this )?(morning|afternoon|evening|night|noon)\b", re.I)


def _num(s: str) -> float:
    s = s.lower()
    return float(_NUM[s]) if s in _NUM else float(s)


def parse_due(text: str, now: datetime) -> tuple[datetime | None, str]:
    rest = text
    if m := (_REL.search(rest) or _FROM_NOW.search(rest)):
        delta = timedelta(**{_UNITS[m.group(2).lower()]: _num(m.group(1))})
        return now + delta, _strip(rest, m)

    day_offset = None
    hour = minute = None

    if m := _DAY.search(rest):
        word = m.group(1).lower()
        if word in ("today", "tonight"):
            day_offset = 0
            if word == "tonight":
                hour = 20
        elif word == "tomorrow":
            day_offset = 1
        elif word == "day after tomorrow":
            day_offset = 2
        else:
            day_offset = (_DAYS.index(word) - now.weekday()) % 7 or 7
        rest = _strip(rest, m)

    if m := (_CLOCK.search(rest) or _BARE_CLOCK.search(rest)):
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        ampm = (m.group(3) or "").lower().replace(".", "")
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        elif not ampm and hour < 8:
            hour += 12  # "at 5" almost always means 5 pm
        rest = _strip(rest, m)
    elif m := _PART.search(rest):
        hour, minute = _PARTS[m.group(1).lower()], 0
        rest = _strip(rest, m)

    if day_offset is None and hour is None:
        return None, text.strip()

    if hour is None:
        hour, minute = 9, 0
    if hour > 23 or (minute or 0) > 59:
        return None, text.strip()
    due = (now + timedelta(days=day_offset or 0)).replace(hour=hour, minute=minute or 0,
                                                          second=0, microsecond=0)
    if day_offset is None and due <= now:
        due += timedelta(days=1)  # "at 7" when it's already 8 means tomorrow
    return due, rest.strip()


def _strip(text: str, m: re.Match) -> str:
    return re.sub(r"\s{2,}", " ", text[: m.start()] + text[m.end():]).strip()
