"""One chat turn: route -> remember -> recall -> agent -> stream -> save."""
from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from sqlalchemy import select

from aria import metrics
from aria.agents.base import AgentContext, AgentReply
from aria.agents.memory_agent import MemoryAgent
from aria.agents.research import ResearchAgent
from aria.agents.simple import CodingAgent, ConversationAgent, DocumentAgent, PlanningAgent
from aria.agents.task import TaskAgent
from aria.agents.vision import VisionAgent
from aria.config import Settings
from aria.db import Database, Message, User
from aria.llm.chain import LLMChain, StreamInfo
from aria.llm.providers import ProviderError
from aria.memory.extract import extract_facts
from aria.memory.store import MemoryStore
from aria.nlu.router import HybridRouter, RouteDecision
from aria.nlu.tone import detect_tone

log = logging.getLogger(__name__)


def user_now(tz: str | None) -> datetime:
    """Current time in the user's zone. Reminders like "at 7 pm" must be read
    in the browser's timezone, not the server's (UTC inside Docker)."""
    if tz:
        try:
            return datetime.now(ZoneInfo(tz))
        except (ZoneInfoNotFoundError, ValueError):
            pass
    return datetime.now().astimezone()


@dataclass
class Services:
    settings: Settings
    db: Database
    llm: LLMChain
    memory: MemoryStore
    router: HybridRouter
    http: httpx.AsyncClient


class Orchestrator:
    def __init__(self, services: Services):
        self.sv = services
        agents = [ConversationAgent(), ResearchAgent(), CodingAgent(), DocumentAgent(),
                  TaskAgent(), MemoryAgent(), VisionAgent(), PlanningAgent()]
        self.agents = {a.name: a for a in agents}

    async def _history(self, user_id: int, session_id: str) -> list[dict]:
        n = self.sv.settings.short_term_messages
        async with self.sv.db.session() as s:
            rows = (await s.execute(
                select(Message).where(Message.user_id == user_id, Message.session_id == session_id)
                .order_by(Message.id.desc()).limit(n)
            )).scalars().all()
        return [{"role": m.role, "content": m.content} for m in reversed(rows)]

    async def handle(self, user: User, text: str, session_id: str,
                     images: list[str] | None = None, tz: str | None = None) -> AsyncIterator[dict]:
        t0 = time.perf_counter()
        text = text.strip()
        images = images or []

        if images:
            decision = RouteDecision("vision", "rule", 1.0)
        else:
            decision = await self.sv.router.route(text)
        metrics.ROUTE_LATENCY.observe(time.perf_counter() - t0)
        metrics.REQUESTS.labels(decision.intent, decision.stage).inc()
        yield {"type": "route", "intent": decision.intent, "stage": decision.stage,
               "confidence": round(decision.confidence, 3)}

        # Passive memory: pick up facts mentioned in passing. The memory agent
        # does its own writes, so skip it there to avoid storing twice.
        learned = []
        if decision.intent != "memory":
            for fact in extract_facts(text):
                mem, action = await self.sv.memory.add(user.id, fact)
                learned.append(mem.text)
                if fact.kind == "name" and not user.display_name:
                    await self._set_name(user, fact.text.removeprefix("User's name is ").strip())

        # sequential on purpose: search() writes access times, and SQLite
        # doesn't love a writer racing two readers on the same file
        recalled = await self.sv.memory.search(user.id, text, k=self.sv.settings.memory_top_k)
        history = await self._history(user.id, session_id)
        profile = await self.sv.memory.profile(user.id)

        ctx = AgentContext(
            user_id=user.id, user_name=user.display_name, text=text, session_id=session_id,
            history=history, memories=recalled, profile=[m.text for m in profile],
            tone=detect_tone(text), now=user_now(tz), images=images,
            has_llm=self.sv.llm.has_real_model, services=self.sv,
        )
        agent = self.agents.get(decision.intent, self.agents["conversation"])
        try:
            reply = await agent.handle(ctx)
        except Exception:
            log.exception("agent %s crashed", agent.name)
            reply = AgentReply(text="Something went wrong on my side. Try that again?")

        for saved in reply.meta.get("saved", []):
            if saved["text"].startswith("User's name is "):
                await self._set_name(user, saved["text"].removeprefix("User's name is "))

        info = StreamInfo()
        parts: list[str] = []
        if reply.text is not None:
            info.provider = f"agent:{agent.name}"
            info.first_token_ms = (time.perf_counter() - t0) * 1000
            for piece in re.findall(r"\S+\s*", reply.text):
                parts.append(piece)
                yield {"type": "token", "text": piece}
        else:
            try:
                async for piece in self.sv.llm.stream(reply.request, info):
                    parts.append(piece)
                    yield {"type": "token", "text": piece}
            except ProviderError as e:
                log.error("all providers failed: %s", e)
                msg = "I couldn't reach any language model just now."
                parts.append(msg)
                yield {"type": "token", "text": msg}
                info.provider = "error"

        answer = "".join(parts).strip()
        total_ms = (time.perf_counter() - t0) * 1000
        await self._save(user.id, session_id, text, answer, decision, info.provider, total_ms)

        yield {
            "type": "done",
            "intent": decision.intent,
            "stage": decision.stage,
            "provider": info.provider,
            "first_token_ms": round(info.first_token_ms or total_ms, 1),
            "total_ms": round(total_ms, 1),
            "memories_used": [m.text for m in recalled],
            "learned": learned,
            "tone": ctx.tone,
            "speak": not agent.written_output,
            **reply.meta,
        }

    async def _set_name(self, user: User, name: str) -> None:
        async with self.sv.db.session() as s:
            u = await s.get(User, user.id)
            u.display_name = name[:80]
            await s.commit()
        user.display_name = name[:80]

    async def _save(self, user_id, session_id, text, answer, d: RouteDecision, provider, ms) -> None:
        async with self.sv.db.session() as s:
            s.add(Message(user_id=user_id, session_id=session_id, role="user", content=text,
                          intent=d.intent, route_stage=d.stage))
            s.add(Message(user_id=user_id, session_id=session_id, role="assistant", content=answer,
                          intent=d.intent, provider=provider, latency_ms=ms))
            await s.commit()
