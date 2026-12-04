"""Retrieval score for long-term memories.

score = w_rel * cosine(query, memory)
      + w_rec * 0.5 ** (hours_since_last_access / half_life)
      + w_imp * importance

This is the same three-signal idea as the memory stream in Park et al.,
"Generative Agents" (UIST 2023). Differences:

- recency uses a half-life in hours instead of a per-hour decay constant
  (easier to reason about);
- relevance has an absolute floor, so an unrelated memory never shows up;
- a relevance gate: recency and importance only reorder memories whose
  relevance is within a fraction of the best match. Additive scores are
  sensitive to how spread out the similarities are (averaged word vectors
  put almost everything at 0.5-0.8), and the gate makes the result much
  less dependent on the embedder;
- questions about the past ("my old flat", "where did I work before")
  flip the recency term, so the older memory wins the tie instead.

Importance is not in the default retrieval score: it lowered hit@1 in the
ablation. It still decides which facts are always in the prompt.

See docs/report.md for the numbers behind the default weights.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass
class Weights:
    relevance: float = 1.0
    recency: float = 0.5
    importance: float = 0.0
    half_life_hours: float = 24 * 14
    min_relevance: float = 0.12
    gate: float = 0.0  # 0 = off; 0.8 = only memories with rel >= 0.8 * best rel get boosted
    minmax: bool = False  # rescale relevance to [0, 1] per query, like Park et al.


_PAST = re.compile(r"\b(old|older|previous|previously|before|used to|former|formerly|earlier|"
                   r"last (year|time)|originally|back then|was my|were my)\b", re.I)


def asks_about_past(query: str) -> bool:
    return bool(_PAST.search(query))


def recency(last_access: datetime, now: datetime, half_life_hours: float) -> float:
    hours = max((now - last_access).total_seconds() / 3600, 0.0)
    return 0.5 ** (hours / half_life_hours)


def score_all(query_vec: np.ndarray, mem_vecs: np.ndarray, last_access: list[datetime],
              importance: list[float], now: datetime, w: Weights,
              past: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Returns (scores, relevance). Memories under the relevance floor get -inf.
    past=True means the question is about how things used to be."""
    if len(mem_vecs) == 0:
        return np.array([]), np.array([])
    rel = mem_vecs @ query_vec
    r = rel
    if w.minmax:
        ok = rel >= w.min_relevance
        if ok.sum() > 1:
            lo, hi = rel[ok].min(), rel[ok].max()
            r = np.where(ok, (rel - lo) / (hi - lo + 1e-9), rel)
    rec = np.array([recency(t, now, w.half_life_hours) for t in last_access])
    if past:
        rec = 1.0 - rec
    imp = np.asarray(importance, dtype=np.float32)
    s = w.relevance * r + w.recency * rec + w.importance * imp
    if w.gate > 0 and rel.max() > 0:
        # outside the gate: rank purely by relevance, below everything inside it
        inside = rel >= w.gate * rel.max()
        s = np.where(inside, s, rel - 10.0)
    s = np.where(rel >= w.min_relevance, s, -np.inf)
    return s, rel


def top_k(scores: np.ndarray, k: int) -> list[int]:
    if scores.size == 0:
        return []
    idx = np.argsort(-scores)[:k]
    return [int(i) for i in idx if np.isfinite(scores[i])]
