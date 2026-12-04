"""Ablation of the memory retrieval score on a small hand-written benchmark.

    python eval/eval_memory.py
    python eval/eval_memory.py --embeddings openai   # needs OPENAI_API_KEY

Compares relevance-only retrieval against adding recency and importance,
broken down by question type, and times search as the store grows.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402

from aria.memory.embeddings import (  # noqa: E402
    HashingEmbedder,
    HybridEmbedder,
    OpenAIEmbedder,
    WordVecEmbedder,
)
from aria.memory.scoring import Weights, asks_about_past, score_all  # noqa: E402

OUT = ROOT / "eval" / "results"
NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)

# (weights, flip recency for past-tense questions)
VARIANTS = {
    "relevance only": (Weights(1.0, 0.0, 0.0), False),
    "+ importance": (Weights(1.0, 0.0, 0.3), False),
    "+ recency": (Weights(1.0, 0.5, 0.0), False),
    "+ recency + importance": (Weights(1.0, 0.5, 0.3), False),
    "+ recency + importance, gated 0.8": (Weights(1.0, 0.5, 0.3, gate=0.8), False),
    "+ recency, temporal cue": (Weights(1.0, 0.5, 0.0), True),
    "+ recency + importance, temporal cue": (Weights(1.0, 0.5, 0.3), True),
    "+ recency, min-max relevance": (Weights(1.0, 0.5, 0.0, minmax=True), False),
    "+ recency, gated 0.8": (Weights(1.0, 0.5, 0.0, gate=0.8), False),
    "+ recency, gated 0.8, temporal cue (default)": (Weights(1.0, 0.5, 0.0, gate=0.8), True),
}


def evaluate(qv, mv, times, imp, queries, ids, w: Weights, temporal: bool = False) -> dict:
    per_cat: dict[str, list] = {}
    hits1, hits3, rr = [], [], []
    for i, q in enumerate(queries):
        s, _ = score_all(qv[i], mv, times, imp, NOW, w, past=temporal and asks_about_past(q["q"]))
        order = [ids[j] for j in np.argsort(-s) if np.isfinite(s[j])]
        rank = next((r for r, mid in enumerate(order, 1) if mid in q["gold"]), None)
        h1, h3 = rank == 1, rank is not None and rank <= 3
        hits1.append(h1)
        hits3.append(h3)
        rr.append(1 / rank if rank else 0.0)
        per_cat.setdefault(q["category"], []).append(h1)
    return {
        "hit@1": round(float(np.mean(hits1)), 3),
        "hit@3": round(float(np.mean(hits3)), 3),
        "mrr": round(float(np.mean(rr)), 3),
        "hit@1_by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(per_cat.items())},
    }


def grid(qv, mv, times, imp, queries, ids) -> list[dict]:
    rows = []
    for rec, impw, hl, gate in itertools.product((0, 0.25, 0.5, 1.0), (0, 0.15, 0.3, 0.6), (7, 14, 60),
                                                 (0, 0.6, 0.7, 0.8, 0.9)):
        w = Weights(1.0, rec, impw, hl * 24, gate=gate)
        r = evaluate(qv, mv, times, imp, queries, ids, w)
        rows.append({"recency": rec, "importance": impw, "half_life_days": hl, "gate": gate,
                     **{k: r[k] for k in ("hit@1", "mrr")}})
    return sorted(rows, key=lambda r: (-r["mrr"], -r["hit@1"]))


def search_latency(dim=1024) -> dict:
    rng = np.random.default_rng(0)
    res = {}
    for n in (100, 1_000, 10_000):
        mv = rng.standard_normal((n, dim)).astype(np.float32)
        mv /= np.linalg.norm(mv, axis=1, keepdims=True)
        q = mv[0]
        times = [NOW - timedelta(days=float(d)) for d in rng.uniform(0, 365, n)]
        imp = rng.uniform(0, 1, n).tolist()
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            s, _ = score_all(q, mv, times, imp, NOW, Weights())
            np.argsort(-s)[:4]
            ts.append((time.perf_counter() - t0) * 1000)
        res[n] = round(float(np.median(ts)), 2)
    return res


def plot(results: dict, name: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = list(results["variants"])
    tune = [results["variants"][k]["hit@1"] for k in labels]
    held = [results["heldout"][k]["hit@1"] for k in labels] if "heldout" in results else None
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(y + 0.2, tune, 0.4, label=f"tuning set (n={results['n_queries']})", color="#1f77b4")
    if held:
        ax.barh(y - 0.2, held, 0.4, label="held-out (n=15)", color="#ff7f0e")
    ax.set_yticks(y, [lbl.replace("relevance", "rel.") for lbl in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("hit@1")
    ax.set_title(f"Memory retrieval ablation, {name} embeddings", pad=8)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.12))
    fig.tight_layout()
    fig.savefig(OUT / f"memory_{name}.png", dpi=150)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", choices=["hashing", "wordvec", "hybrid", "openai"], default="hashing")
    args = ap.parse_args()

    data = json.loads((ROOT / "backend" / "data" / "memory_eval.json").read_text())
    mems, queries = data["memories"], data["queries"]
    if args.embeddings == "openai":
        emb = OpenAIEmbedder(os.environ["OPENAI_API_KEY"])
        mv = await emb.embed([m["text"] for m in mems])
        qv = await emb.embed([q["q"] for q in queries])
    else:
        emb = {"hashing": HashingEmbedder, "wordvec": WordVecEmbedder, "hybrid": HybridEmbedder}[args.embeddings]()
        mv = emb.embed_sync([m["text"] for m in mems])
        qv = emb.embed_sync([q["q"] for q in queries])

    times = [NOW - timedelta(days=m["days"]) for m in mems]
    imp = [m["importance"] for m in mems]
    ids = [m["id"] for m in mems]

    results = {"embeddings": args.embeddings, "n_memories": len(mems), "n_queries": len(queries), "variants": {}}
    for name, (w, temporal) in VARIANTS.items():
        results["variants"][name] = r = evaluate(qv, mv, times, imp, queries, ids, w, temporal)
        print(f"{name:38s} hit@1 {r['hit@1']:.3f}  hit@3 {r['hit@3']:.3f}  MRR {r['mrr']:.3f}  "
              f"{r['hit@1_by_category']}")

    held = data.get("heldout_queries", [])
    if held:
        hv = await emb.embed([q["q"] for q in held])
        results["heldout"] = {}
        print(f"\nheld-out questions (n={len(held)}, not used for tuning):")
        for name, (w, temporal) in VARIANTS.items():
            results["heldout"][name] = r = evaluate(hv, mv, times, imp, held, ids, w, temporal)
            print(f"{name:38s} hit@1 {r['hit@1']:.3f}  hit@3 {r['hit@3']:.3f}  MRR {r['mrr']:.3f}  "
                  f"{r['hit@1_by_category']}")

    g = grid(qv, mv, times, imp, queries, ids)
    results["grid_top5"] = g[:5]
    print("best weights on this set (optimistic, tuned on the same data):", g[0])
    results["search_latency_ms"] = search_latency(mv.shape[1])
    print("brute-force search latency (ms) by store size:", results["search_latency_ms"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"memory_{args.embeddings}.json").write_text(json.dumps(results, indent=2))
    plot(results, args.embeddings)


if __name__ == "__main__":
    asyncio.run(main())
