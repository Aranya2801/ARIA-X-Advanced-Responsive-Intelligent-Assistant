from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from aria.llm.providers import ChatRequest
from aria.nlu.tone import STYLE_HINT

PERSONA = """You are ARIA, a personal voice assistant. You speak with one person.
Your replies are usually read aloud, so unless the request is for written output
(code, a document, a plan), answer in two to four plain sentences with no markdown,
no lists and no emoji. Be direct. If you don't know something, say so instead of guessing.
Never claim to have done something (sent an email, booked a ticket) that you can't do."""


@dataclass
class AgentContext:
    user_id: int
    user_name: str | None
    text: str
    session_id: str
    history: list[dict]
    memories: list[Any]          # list[Recalled]
    profile: list[str]           # always-on facts (name, home, job)
    tone: str
    now: datetime
    images: list[str] = field(default_factory=list)
    has_llm: bool = False
    services: Any = None         # orchestrator services (store, db, http client)


@dataclass
class AgentReply:
    text: str | None = None              # final answer, no LLM needed
    request: ChatRequest | None = None   # stream this through the LLM chain
    meta: dict = field(default_factory=dict)


class Agent:
    name = "conversation"
    instructions = ""
    written_output = False   # True for agents whose output is meant to be read, not heard
    temperature = 0.6
    max_tokens = 600

    async def handle(self, ctx: AgentContext) -> AgentReply:
        return AgentReply(request=self.build_request(ctx))

    def system_prompt(self, ctx: AgentContext, extra: str = "") -> str:
        parts = [PERSONA]
        if self.instructions:
            parts.append(self.instructions)
        if self.written_output:
            parts.append("This answer will be shown on screen, so markdown and code blocks are fine.")
        parts.append(f"Current time: {ctx.now.strftime('%A %d %B %Y, %H:%M')}.")
        if ctx.user_name:
            parts.append(f"User's name: {ctx.user_name}")
        if hint := STYLE_HINT.get(ctx.tone):
            parts.append(hint)
        facts = list(dict.fromkeys(ctx.profile + [m.text for m in ctx.memories]))
        if facts:
            parts.append("Things you remember about the user (use only if relevant, "
                         "don't recite them):\n" + "\n".join(f"- {f}" for f in facts))
        if extra:
            parts.append(extra)
        return "\n\n".join(parts)

    def build_request(self, ctx: AgentContext, extra: str = "", user_text: str | None = None) -> ChatRequest:
        msgs = [*ctx.history, {"role": "user", "content": user_text or ctx.text}]
        return ChatRequest(system=self.system_prompt(ctx, extra), messages=msgs,
                           temperature=self.temperature, max_tokens=self.max_tokens,
                           images=list(ctx.images))
