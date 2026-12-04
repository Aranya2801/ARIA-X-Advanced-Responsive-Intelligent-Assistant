from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlalchemy import delete, select

from aria import metrics
from aria.db import Database, Memory, as_utc, utcnow
from aria.memory.embeddings import tokens
from aria.memory.extract import Fact
from aria.memory.scoring import Weights, asks_about_past, score_all, top_k

log = logging.getLogger(__name__)


@dataclass
class Recalled:
    id: int
    text: str
    kind: str
    score: float
    relevance: float
    created_at: datetime


class MemoryStore:
    """Long-term memory per user, kept in the main SQL database.

    Vectors live in a BLOB column and search is a brute-force dot product in
    numpy. For one person's memories (hundreds, maybe a few thousand rows)
    that takes a few milliseconds, so a separate vector DB isn't worth it.
    """

    def __init__(self, db: Database, embedder, weights: Weights, dedup_threshold: float = 0.9,
                 temporal_cue: bool = True):
        self.db = db
        self.embedder = embedder
        self.w = weights
        self.dedup_threshold = dedup_threshold
        self.temporal_cue = temporal_cue

    async def _load(self, session, user_id: int) -> tuple[list[Memory], np.ndarray]:
        rows = (await session.execute(select(Memory).where(Memory.user_id == user_id))).scalars().all()
        if not rows:
            return [], np.zeros((0, 1), dtype=np.float32)
        return list(rows), np.stack([np.frombuffer(r.embedding, dtype=np.float32) for r in rows])

    async def add(self, user_id: int, fact: Fact) -> tuple[Memory, str]:
        """Insert a fact, or update an existing one if it is a near duplicate
        or fills the same slot (a new home address replaces the old one)."""
        vec = (await self.embedder.embed([fact.text]))[0]
        async with self.db.session() as s:
            rows, vecs = await self._load(s, user_id)
            target = None
            if fact.slot:
                target = next((r for r in rows if r.kind == fact.kind and _slot_of(r) == fact.slot), None)
            if target is None and rows:
                sims = vecs @ vec
                i = int(np.argmax(sims))
                if sims[i] >= self.dedup_threshold:
                    target = rows[i]

            now = utcnow()
            if target is not None:
                target.text = fact.text
                target.embedding = vec.astype(np.float32).tobytes()
                target.importance = max(target.importance, fact.importance)
                target.last_accessed_at = now
                action = "update"
            else:
                target = Memory(user_id=user_id, text=fact.text, kind=fact.kind,
                                importance=fact.importance, embedding=vec.astype(np.float32).tobytes(),
                                created_at=now, last_accessed_at=now)
                s.add(target)
                action = "insert"
            await s.commit()
        metrics.MEMORY_WRITES.labels(fact.kind, action).inc()
        return target, action

    async def search(self, user_id: int, query: str, k: int = 4, touch: bool = True) -> list[Recalled]:
        qv = (await self.embedder.embed([query]))[0]
        async with self.db.session() as s:
            rows, vecs = await self._load(s, user_id)
            if not rows:
                return []
            now = utcnow()
            scores, rel = score_all(
                qv, vecs, [as_utc(r.last_accessed_at) for r in rows],
                [r.importance for r in rows], now, self.w,
                past=self.temporal_cue and asks_about_past(query),
            )
            picked = top_k(scores, k)
            out = []
            for i in picked:
                r = rows[i]
                out.append(Recalled(r.id, r.text, r.kind, float(scores[i]), float(rel[i]), as_utc(r.created_at)))
                if touch:
                    r.access_count += 1
                    r.last_accessed_at = now
            if touch and picked:
                await s.commit()
            return out

    async def profile(self, user_id: int, limit: int = 8) -> list[Memory]:
        """Most important facts regardless of the query (name, home, job...)."""
        async with self.db.session() as s:
            q = (select(Memory).where(Memory.user_id == user_id, Memory.importance >= 0.75)
                 .order_by(Memory.importance.desc(), Memory.last_accessed_at.desc()).limit(limit))
            return list((await s.execute(q)).scalars().all())

    async def list(self, user_id: int) -> list[Memory]:
        async with self.db.session() as s:
            q = select(Memory).where(Memory.user_id == user_id).order_by(Memory.created_at.desc())
            return list((await s.execute(q)).scalars().all())

    async def delete(self, user_id: int, memory_id: int) -> bool:
        async with self.db.session() as s:
            res = await s.execute(delete(Memory).where(Memory.user_id == user_id, Memory.id == memory_id))
            await s.commit()
            return res.rowcount > 0

    async def forget(self, user_id: int, about: str) -> list[str]:
        """Delete memories that share content words with `about`."""
        want = set(tokens(about))
        if not want:
            return []
        async with self.db.session() as s:
            rows, _ = await self._load(s, user_id)
            gone = [r for r in rows if want & set(tokens(r.text))]
            for r in gone:
                await s.delete(r)
            await s.commit()
        return [r.text for r in gone]


def _slot_of(m: Memory) -> str | None:
    # Slots aren't stored as a column; derive them from the template text.
    t = m.text
    for prefix, slot in (("User's name is", "name"), ("User lives in", "home"), ("User is from", "origin"),
                         ("User works at", "employer"), ("User works as", "job"), ("User is a ", "job"),
                         ("User's birthday", "birthday")):
        if t.startswith(prefix):
            return slot
    return None
