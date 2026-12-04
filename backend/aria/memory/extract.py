"""Pull memorable facts out of what the user says.

Pattern-based on purpose. An LLM extractor catches more, but it also
"remembers" things the user never said, and a wrong memory is worse than
a missing one. Patterns are conservative and the user can always say
"remember that ..." explicitly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Fact:
    text: str          # stored in second person-free form, e.g. "User's name is Rohan"
    kind: str          # name | identity | preference | relation | location | note
    importance: float
    slot: str | None = None  # facts with the same slot replace each other (e.g. "home")


_TAIL = r"(?:\s*(?:,|\.|!|$| and | so | but | remember| keep| last | since | now\b| these days| recently))"

_PATTERNS: list[tuple[str, str, float, str | None, str]] = [
    # (regex, kind, importance, slot, template)
    (r"\bmy name is ([a-z][a-z .'-]{1,40}?)" + _TAIL, "name", 0.95, "name", "User's name is {0}"),
    (r"\b(?:call me|i'm called|i am called) ([a-z][a-z'-]{1,20})\b", "name", 0.95, "name", "User's name is {0}"),
    (r"\bi (?:live|stay) in ([a-z][a-z ,'-]{1,40}?)" + _TAIL, "location", 0.8, "home", "User lives in {0}"),
    (r"\bi (?:just |recently )?moved to ([a-z][a-z ,'-]{1,40}?)" + _TAIL, "location", 0.8, "home", "User lives in {0}"),
    (r"\bi(?:'m| am) from ([a-z][a-z ,'-]{1,40}?)" + _TAIL, "identity", 0.6, "origin", "User is from {0}"),
    (r"\bi work (?:at|for) ([a-z0-9][a-z0-9 &.,'-]{1,40}?)" + _TAIL, "identity", 0.75, "employer", "User works at {0}"),
    (r"\bi work as (?:an? )?([a-z][a-z ,'-]{1,40}?)" + _TAIL, "identity", 0.75, "job", "User works as {0}"),
    (r"\bi(?:'m| am) (?:an? )(student|engineer|developer|doctor|nurse|teacher|designer|researcher|"
     r"data scientist|lawyer|accountant)\b", "identity", 0.7, "job", "User is a {0}"),
    (r"\bmy favou?rite ([a-z ]{2,25}?) is ([a-z0-9][a-z0-9 ,.'-]{1,40}?)" + _TAIL, "preference", 0.6, None,
     "User's favourite {0} is {1}"),
    (r"\bi (?:really )?(love|like|enjoy|hate|dislike|can't stand) ([a-z][a-z0-9 ,'-]{2,40}?)" + _TAIL,
     "preference", 0.5, None, "User {0}s {1}"),
    (r"\bmy (wife|husband|partner|girlfriend|boyfriend|brother|sister|mother|mom|father|dad|son|daughter|"
     r"friend|manager|boss|dog|cat)(?:'s name)? is (?:called |named )?([a-z][a-z'-]{1,20})\b",
     "relation", 0.75, None, "User's {0} is {1}"),
    (r"\bmy birthday is (?:on )?([a-z0-9 ]{3,20}?)" + _TAIL, "identity", 0.8, "birthday", "User's birthday is {0}"),
    (r"\bi(?:'m| am) allergic to ([a-z][a-z ,'-]{2,40}?)" + _TAIL, "identity", 0.9, None, "User is allergic to {0}"),
]
_COMPILED = [(re.compile(p, re.I), k, imp, slot, tpl) for p, k, imp, slot, tpl in _PATTERNS]

_EXPLICIT = re.compile(
    r"^(?:please\s+)?(?:remember|note|keep in mind|don't forget)(?: that)?[,:]?\s+(.{3,300}?)"
    r"(?:\s*,?\s*(?:ok|okay|thanks|please))?[.!]?$",
    re.I,
)
_EXPLICIT_TAIL = re.compile(r"^(.{3,300}?)[,.]?\s+(?:remember (?:that|it|this)|keep (?:that|it) in mind)[.!]?$", re.I)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" ,.'")


def _third_person(s: str) -> str:
    s = re.sub(r"\bmy\b", "user's", s, flags=re.I)
    s = re.sub(r"\bi am\b|\bi'm\b", "user is", s, flags=re.I)
    s = re.sub(r"\bi\b", "user", s, flags=re.I)
    s = re.sub(r"\bme\b", "user", s, flags=re.I)
    s = re.sub(r"\buser (do not|don't)\b", "user doesn't", s)
    s = re.sub(r"\buser have\b", "user has", s)
    return s[0].upper() + s[1:] if s else s


def extract_facts(text: str) -> list[Fact]:
    text = text.strip()
    if not text or text.endswith("?"):
        return []  # questions about memory are reads, not writes

    facts: list[Fact] = []
    for rx, kind, imp, slot, tpl in _COMPILED:
        for m in rx.finditer(text):
            groups = [_clean(g) for g in m.groups()]
            if kind == "name":
                groups = [g.title() for g in groups]
            if kind == "relation":
                groups[1] = groups[1].title()
            facts.append(Fact(tpl.format(*groups), kind, imp, slot))

    explicit = _EXPLICIT.match(text) or _EXPLICIT_TAIL.match(text)
    if explicit and not facts:
        facts.append(Fact(_third_person(_clean(explicit.group(1))), "note", 0.8))
    elif explicit:
        for f in facts:  # user asked for it, so bump it
            f.importance = max(f.importance, 0.85)
    return facts


_FORGET = re.compile(
    r"^(?:please\s+)?forget (?:what i (?:told|said to) you about |about |everything about |my )?(.+?)[.!]?$", re.I)


def forget_target(text: str) -> str | None:
    m = _FORGET.match(text.strip())
    return _clean(m.group(1)) if m else None


def guess_importance(text: str) -> float:
    """Rough importance for free-text notes when there is no LLM to rate them."""
    t = text.lower()
    if re.search(r"\b(allerg|medic|password|pin|blood group|emergency)\b", t):
        return 0.9
    if re.search(r"\b(birthday|anniversary|name|wife|husband|kid|son|daughter)\b", t):
        return 0.8
    if re.search(r"\b(prefer|favou?rite|love|hate|always|never)\b", t):
        return 0.6
    return 0.4
