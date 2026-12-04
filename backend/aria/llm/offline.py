"""A tiny rule-based 'model' used when no real LLM is configured.

It is not meant to be smart. It exists so that the whole pipeline (routing,
memory, tasks, voice, UI) can be run and tested without an API key, and so
the assistant degrades to something useful instead of an error when every
remote provider is down.
"""
from __future__ import annotations

import ast
import asyncio
import operator
import random
import re
from collections.abc import AsyncIterator
from datetime import datetime

from aria.llm.providers import ChatRequest

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float:
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval"))


_MATH = re.compile(r"(?:what is|what's|calculate|compute)?\s*([-+*/%().\d\s^]{3,})\??$", re.I)


class OfflineProvider:
    name = "offline"
    supports_vision = False

    def available(self) -> bool:
        return True

    async def complete(self, req: ChatRequest) -> str:
        return self.reply(req)

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        text = self.reply(req)
        for word in re.findall(r"\S+\s*", text):
            yield word
            await asyncio.sleep(0)  # let the event loop breathe, like a real stream

    def reply(self, req: ChatRequest) -> str:
        user = req.messages[-1]["content"].strip() if req.messages else ""
        low = user.lower()
        name = _find(r"User's name: (.+)", req.system)
        facts = re.findall(r"^- (.+)$", _section(req.system, "Things you remember"), re.M)

        if re.fullmatch(r"(hi|hello|hey|good (morning|afternoon|evening))\b.*", low):
            return f"Hello{', ' + name if name else ''}. How can I help?"
        if re.search(r"\b(thanks|thank you)\b", low):
            return random.choice(["You're welcome.", "Any time.", "Glad I could help."])
        if re.search(r"\bwhat('s| is) my name\b|\bwho am i\b", low):
            return f"You're {name}." if name else "You haven't told me your name yet."
        if re.search(r"\bwhat (time|day|date)\b", low):
            return datetime.now().strftime("It's %A, %d %B, %I:%M %p.")
        if m := _MATH.search(user):
            try:
                val = safe_eval(m.group(1).replace("^", "**"))
                return f"That's {val:g}."
            except (ValueError, SyntaxError, ZeroDivisionError):
                pass
        if facts and re.search(r"\b(my|me|i)\b", low):
            return "Here's what I have that seems relevant: " + "; ".join(facts[:3]) + "."
        return (
            "I'm running in offline mode, so I can only handle simple things right now "
            "(greetings, time, arithmetic, reminders and what you've asked me to remember). "
            "Add an OpenAI or Anthropic key, or point me at Ollama, for full answers."
        )


def _find(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text)
    return m.group(1).strip() if m else None


def _section(text: str, header: str) -> str:
    i = text.find(header)
    return text[i:] if i >= 0 else ""
