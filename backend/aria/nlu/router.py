"""Three-stage intent router.

1. Rules: a handful of regexes that I only add when they are close to 100%
   precise ("remind me ...", "remember that ..."). Cheap and predictable.
2. Classifier: TF-IDF over word 1-2 grams + char 2-5 grams, then logistic
   regression. Runs in well under a millisecond on a laptop CPU.
3. LLM: only when the classifier's top probability is below a threshold.
   If no real LLM is configured, the classifier's best guess is kept.

The point of the design is to keep the expensive call (stage 3) rare
without losing accuracy. eval/eval_router.py measures that trade-off.
"""
from __future__ import annotations

import csv
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

log = logging.getLogger(__name__)

INTENTS = {
    "conversation": "small talk, feelings, general knowledge questions, anything else",
    "research": "needs fresh or external info: news, prices, scores, reviews, papers, web search",
    "coding": "programming help: writing, explaining or debugging code, tools, errors",
    "document": "writing or editing prose: emails, letters, reports, posts, essays",
    "task": "reminders, alarms, timers, to-do lists",
    "memory": "the user tells ARIA a fact to remember, or asks what ARIA remembers about them",
    "vision": "questions about an image, photo, screenshot or camera frame",
    "planning": "plans, schedules, roadmaps, breaking a goal into steps",
}

DEFAULT_INTENT = "conversation"

_RULES: dict[str, list[str]] = {
    "task": [
        r"^(please |can you |could you )?remind me\b",
        r"^(please )?set (an? |the )?(reminder|alarm|timer)\b",
        r"\b(to-?do|todo) list\b",
        r"\bwhat('s| is| are)? (on |left on )?my (tasks|to-?dos?|reminders)\b",
    ],
    "memory": [
        r"^(please )?remember (that|this|my|i)\b",
        r"\b(keep that|keep it|remember that|remember it) in mind\b",
        r"\bwhat do you (know|remember) about me\b",
        r"^forget (what|everything|my|about)\b",
    ],
    "coding": [
        r"```",
        r"\b(traceback|stack ?trace|segfault|segmentation fault|syntaxerror|typeerror|"
        r"keyerror|valueerror|nullpointer(exception)?|npm err)\b",
    ],
    "research": [
        r"^(search|google|look up)\b",
        r"\b(latest|today'?s) (news|headlines)\b",
    ],
}
_COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in _RULES.items()}


@dataclass
class RouteDecision:
    intent: str
    stage: str  # rule | model | llm | default
    confidence: float
    probs: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0


def normalise(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(um+|uh+|hmm+|like|okay so|so)\b[,]?\s*", "", text)
    return re.sub(r"\s+", " ", text)


def match_rules(text: str) -> str | None:
    for intent, pats in _COMPILED.items():
        if any(p.search(text) for p in pats):
            return intent
    return None


def build_pipeline(C: float = 8.0) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    return Pipeline([("feats", feats), ("clf", clf)])


def load_tsv(path: Path) -> tuple[list[str], list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [r["text"] for r in rows], [r["intent"] for r in rows]


class HybridRouter:
    def __init__(self, model: Pipeline | None = None, threshold: float = 0.55,
                 use_rules: bool = True, llm=None, use_llm: bool = True):
        self.model = model
        self.threshold = threshold
        self.use_rules = use_rules
        self.llm = llm
        self.use_llm = use_llm

    # training / persistence -------------------------------------------------

    @classmethod
    def train(cls, texts: list[str], labels: list[str], **kw) -> HybridRouter:
        model = build_pipeline()
        model.fit([normalise(t) for t in texts], labels)
        return cls(model=model, **kw)

    @classmethod
    def load_or_train(cls, model_path: Path, train_path: Path, **kw) -> HybridRouter:
        if model_path.exists() and model_path.stat().st_mtime >= train_path.stat().st_mtime:
            try:
                return cls(model=joblib.load(model_path), **kw)
            except Exception as e:  # sklearn version mismatch etc.
                log.warning("could not load %s (%s), retraining", model_path, e)
        router = cls.train(*load_tsv(train_path), **kw)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(router.model, model_path)
        log.info("trained intent model on %s", train_path)
        return router

    # inference ---------------------------------------------------------------

    def predict_proba(self, text: str) -> dict[str, float]:
        p = self.model.predict_proba([normalise(text)])[0]
        return dict(zip(self.model.classes_, p.round(4).tolist()))

    def route_local(self, text: str) -> RouteDecision:
        """Stages 1 and 2 only. Synchronous, no network."""
        t0 = time.perf_counter()
        norm = normalise(text)
        if self.use_rules and (hit := match_rules(norm)):
            return RouteDecision(hit, "rule", 1.0, latency_ms=_ms(t0))
        probs = self.predict_proba(text)
        best = max(probs, key=probs.get)
        stage = "model" if probs[best] >= self.threshold else "default"
        intent = best if stage == "model" else DEFAULT_INTENT
        return RouteDecision(intent, stage, probs[best], probs, _ms(t0))

    async def route(self, text: str) -> RouteDecision:
        t0 = time.perf_counter()
        d = self.route_local(text)
        if d.stage != "default":
            return d
        if self.use_llm and self.llm and self.llm.has_real_model:
            if label := await self._ask_llm(text, d.probs):
                return RouteDecision(label, "llm", d.confidence, d.probs, _ms(t0))
        # No LLM to ask. On the held-out set, keeping the classifier's best
        # guess beats falling back to "conversation" (0.86 vs 0.76 accuracy at
        # tau=0.55, see docs/report.md), so keep the guess.
        best = max(d.probs, key=d.probs.get)
        return RouteDecision(best, "model", d.confidence, d.probs, _ms(t0))

    async def _ask_llm(self, text: str, probs: dict[str, float]) -> str | None:
        from aria.llm.providers import ChatRequest

        top = sorted(probs, key=probs.get, reverse=True)[:3]
        options = "\n".join(f"- {k}: {v}" for k, v in INTENTS.items())
        req = ChatRequest(
            system=(
                "You label requests sent to a voice assistant. Reply with exactly one "
                f"label from this list and nothing else:\n{options}\n"
                f"A small classifier thinks it's one of: {', '.join(top)}."
            ),
            messages=[{"role": "user", "content": text}],
            temperature=0.0,
            max_tokens=5,
        )
        try:
            out, _ = await self.llm.complete(req)
        except Exception as e:
            log.warning("llm routing failed: %s", e)
            return None
        label = re.sub(r"[^a-z]", "", out.lower())
        return label if label in INTENTS else None


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)


def entropy(probs: dict[str, float]) -> float:
    p = np.array(list(probs.values()))
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())
