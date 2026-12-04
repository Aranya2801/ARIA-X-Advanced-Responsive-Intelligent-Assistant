"""Evaluate the intent router.

    python eval/eval_router.py            # local stages only, no network
    python eval/eval_router.py --llm      # also send escalated items to the configured LLM

Writes eval/results/router.json, router_threshold_sweep.csv and two plots.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from aria.nlu.router import (  # noqa: E402
    DEFAULT_INTENT,
    HybridRouter,
    build_pipeline,
    load_tsv,
    match_rules,
    normalise,
)

DATA = ROOT / "backend" / "data" / "intents"
OUT = ROOT / "eval" / "results"
SEED = 13


def scores(y, pred) -> dict:
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, average="macro"), 4)}


def baselines(Xtr, ytr, Xte, yte) -> dict:
    Xtr_n, Xte_n = [normalise(x) for x in Xtr], [normalise(x) for x in Xte]
    out = {}
    majority = Counter(ytr).most_common(1)[0][0]
    out["majority class"] = scores(yte, [majority] * len(yte))
    out["rules only (else conversation)"] = scores(yte, [match_rules(x) or DEFAULT_INTENT for x in Xte_n])

    models = {
        "tfidf word + naive bayes": make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), MultinomialNB(alpha=0.3)),
        "tfidf word + logreg": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                             LogisticRegression(C=8, max_iter=3000, class_weight="balanced")),
        "tfidf word+char + linear svm": None,
        "tfidf word+char + logreg (used)": build_pipeline(),
    }
    from sklearn.pipeline import Pipeline
    svm = build_pipeline()
    models["tfidf word+char + linear svm"] = Pipeline([("feats", svm.named_steps["feats"]),
                                                       ("clf", LinearSVC(C=1.0))])
    for name, m in models.items():
        m.fit(Xtr_n, ytr)
        out[name] = scores(yte, m.predict(Xte_n))

    hybrid = HybridRouter.train(Xtr, ytr, threshold=0.0)
    out["rules + word+char logreg (hybrid, no threshold)"] = scores(
        yte, [hybrid.route_local(x).intent for x in Xte])
    return out


def pick_C(Xtr, ytr) -> dict:
    Xn = [normalise(x) for x in Xtr]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res = {}
    for C in (0.5, 1, 2, 4, 8, 16, 32):
        m = build_pipeline(C=C)
        res[C] = round(float(cross_val_score(m, Xn, ytr, cv=cv).mean()), 4)
    return res


def choose_tau(Xtr, ytr, target=0.95) -> dict:
    """Pick the threshold on out-of-fold predictions from the TRAIN set, so the
    test set is never used for tuning. Smallest tau whose selective accuracy
    reaches `target` (more coverage = fewer LLM calls)."""
    from sklearn.model_selection import cross_val_predict

    Xn = [normalise(x) for x in Xtr]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(build_pipeline(), Xn, ytr, cv=cv, method="predict_proba")
    classes = np.array(sorted(set(ytr)))
    conf, pred = proba.max(1), classes[proba.argmax(1)]
    y = np.array(ytr)
    for tau in np.round(np.arange(0.0, 0.91, 0.05), 2):
        keep = conf >= tau
        if keep.any() and (pred[keep] == y[keep]).mean() >= target:
            return {"tau": float(tau), "oof_coverage": round(float(keep.mean()), 4),
                    "oof_selective_accuracy": round(float((pred[keep] == y[keep]).mean()), 4)}
    return {"tau": 0.9}


def threshold_sweep(router: HybridRouter, Xte, yte) -> list[dict]:
    rows = []
    for tau in np.round(np.arange(0.0, 0.91, 0.05), 2):
        router.threshold = float(tau)
        ds = [router.route_local(x) for x in Xte]
        local = [(d, y) for d, y in zip(ds, yte) if d.stage != "default"]
        escalated = len(ds) - len(local)
        local_correct = sum(d.intent == y for d, y in local)
        rows.append({
            "threshold": float(tau),
            "coverage": round(len(local) / len(ds), 4),            # handled without an LLM
            "selective_accuracy": round(local_correct / max(len(local), 1), 4),
            "accuracy_default_fallback": round(sum(d.intent == y for d, y in zip(ds, yte)) / len(ds), 4),
            "accuracy_if_llm_perfect": round((local_correct + escalated) / len(ds), 4),
            "llm_calls_per_100": round(100 * escalated / len(ds), 1),
        })
    return rows


# --- simulated speech recognition noise ------------------------------------

_HOMOPHONES = {"to": "two", "for": "four", "write": "right", "your": "you're", "there": "their",
               "know": "no", "weather": "whether", "by": "buy", "here": "hear", "new": "knew"}


def asr_noise(text: str, rng: random.Random, p: float) -> str:
    """Cheap stand-in for ASR errors: drop words, swap homophones, merge words."""
    out = []
    for w in text.split():
        r = rng.random()
        if r < p * 0.4:
            continue                                   # deletion
        if r < p * 0.7 and w in _HOMOPHONES:
            w = _HOMOPHONES[w]                         # homophone substitution
        elif r < p and len(w) > 3:
            i = rng.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]    # character transposition
        out.append(w)
    return " ".join(out) or text


def noise_robustness(router: HybridRouter, Xte, yte, levels=(0.0, 0.1, 0.2, 0.3)) -> dict:
    router.threshold = 0.0
    res = {}
    for p in levels:
        accs = []
        for seed in range(5):
            rng = random.Random(SEED + seed)
            noisy = [asr_noise(x, rng, p) for x in Xte]
            accs.append(sum(router.route_local(x).intent == y for x, y in zip(noisy, yte)) / len(yte))
        res[str(p)] = {"mean_accuracy": round(statistics.mean(accs), 4), "std": round(statistics.pstdev(accs), 4)}
    return res


def latency(router: HybridRouter, Xte, repeats=20) -> dict:
    router.threshold = 0.45
    times = []
    for _ in range(repeats):
        for x in Xte:
            t0 = time.perf_counter()
            router.route_local(x)
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {"median_ms": round(statistics.median(times), 3),
            "p95_ms": round(times[int(0.95 * len(times))], 3), "n": len(times)}


async def with_llm(router: HybridRouter, Xte, yte, tau: float) -> dict:
    from aria.config import get_settings
    from aria.llm.chain import LLMChain

    llm = LLMChain(get_settings())
    if not llm.has_real_model:
        return {"skipped": "no LLM configured"}
    router.llm, router.use_llm, router.threshold = llm, True, tau
    ds = [await router.route(x) for x in Xte]
    esc = [(d, y) for d, y in zip(ds, yte) if d.stage == "llm"]
    await llm.aclose()
    return {"threshold": tau, "provider": llm.active()[0].name,
            "overall_accuracy": round(sum(d.intent == y for d, y in zip(ds, yte)) / len(yte), 4),
            "llm_accuracy_on_escalated": round(sum(d.intent == y for d, y in esc) / max(len(esc), 1), 4),
            "escalated": len(esc)}


def plot(sweep: list[dict], cm: np.ndarray, labels: list[str]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plots")
        return
    t = [r["threshold"] for r in sweep]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(t, [r["coverage"] for r in sweep], label="coverage (no LLM call)", color="#1f77b4")
    ax.plot(t, [r["selective_accuracy"] for r in sweep], label="accuracy on covered", color="#2ca02c")
    ax.plot(t, [r["accuracy_default_fallback"] for r in sweep], "--", label="overall, fallback = conversation",
            color="#7f7f7f")
    ax.set_xlabel("confidence threshold")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Router: coverage vs accuracy (held-out set, n=160)")
    fig.tight_layout()
    fig.savefig(OUT / "router_threshold_sweep.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Hybrid router confusion matrix")
    fig.tight_layout()
    fig.savefig(OUT / "router_confusion.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also run the LLM stage on escalated items")
    ap.add_argument("--tau", type=float, default=None, help="default: chosen by CV on train")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    Xtr, ytr = load_tsv(DATA / "train.tsv")
    Xte, yte = load_tsv(DATA / "test.tsv")
    print(f"train {len(Xtr)}  test {len(Xte)}  classes {len(set(ytr))}")

    results = {"cv_accuracy_by_C": pick_C(Xtr, ytr)}
    print("5-fold CV on train, by C:", results["cv_accuracy_by_C"])
    results["baselines"] = baselines(Xtr, ytr, Xte, yte)
    for k, v in results["baselines"].items():
        print(f"  {k:52s} acc {v['accuracy']:.3f}  macro-F1 {v['macro_f1']:.3f}")

    chosen = choose_tau(Xtr, ytr)
    results["chosen_threshold"] = chosen
    print("threshold chosen on train (out-of-fold):", chosen)
    if args.tau is None:
        args.tau = chosen["tau"]

    router = HybridRouter.train(Xtr, ytr)
    sweep = threshold_sweep(router, Xte, yte)
    results["threshold_sweep"] = sweep
    with open(OUT / "router_threshold_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sweep[0].keys())
        w.writeheader()
        w.writerows(sweep)

    router.threshold = 0.0
    pred = [router.route_local(x).intent for x in Xte]
    labels = sorted(set(ytr))
    cm = confusion_matrix(yte, pred, labels=labels)
    results["per_class_f1"] = dict(zip(labels, np.round(f1_score(yte, pred, labels=labels, average=None), 3).tolist()))
    router.threshold = args.tau
    ds = [router.route_local(x) for x in Xte]
    local = [(d, y) for d, y in zip(ds, yte) if d.stage != "default"]
    results["at_chosen_threshold"] = {
        "tau": args.tau,
        "stages": dict(Counter(d.stage for d in ds)),
        "coverage": round(len(local) / len(ds), 4),
        "selective_accuracy": round(sum(d.intent == y for d, y in local) / len(local), 4),
        "accuracy_default_fallback": round(sum(d.intent == y for d, y in zip(ds, yte)) / len(ds), 4),
    }
    print("on test at chosen threshold:", results["at_chosen_threshold"])
    results["errors"] = [{"text": x, "true": y, "pred": p} for x, y, p in zip(Xte, yte, pred) if y != p]
    results["asr_noise"] = noise_robustness(router, Xte, yte)
    results["latency"] = latency(router, Xte)
    if args.llm:
        results["llm_stage"] = asyncio.run(with_llm(router, Xte, yte, args.tau))
        print("LLM stage:", results["llm_stage"])

    print("per-class F1:", results["per_class_f1"])
    print("ASR noise:", results["asr_noise"])
    print("latency:", results["latency"])
    print("sweep (tau, coverage, selective acc):",
          [(r["threshold"], r["coverage"], r["selective_accuracy"]) for r in sweep[::2]])
    (OUT / "router.json").write_text(json.dumps(results, indent=2, default=dict))
    plot(sweep, cm, labels)


if __name__ == "__main__":
    main()
