"""Confidence intervals and paired significance tests from per-sentence predictions.

For each file in results/predictions/: micro precision, recall and F1 with a 95%
percentile bootstrap interval (sentences resampled with replacement). For each pair
of systems: the F1 difference with a paired bootstrap interval, and a two-sided
approximate randomization test (Yeh 2000): swap the two systems' outputs per sentence
at random and count how often the F1 gap is at least as large as observed.

Usage: python scripts/stats.py [--resamples 10000] [--out results/stats.json]
"""

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

from common import entity_key

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "results" / "predictions"


def counts(rec):
    """(tp, fp, fn) for one sentence, exact match on text and type, multiset."""
    gold = Counter(entity_key(e) for e in rec["gold"])
    pred = Counter(entity_key(e) for e in rec["pred"])
    tp = sum(min(gold[k], pred[k]) for k in gold | pred)
    return tp, sum(pred.values()) - tp, sum(gold.values()) - tp


def micro(rows):
    tp = sum(r[0] for r in rows)
    fp = sum(r[1] for r in rows)
    fn = sum(r[2] for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, round(q * (len(values) - 1))))]


def load(path):
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [counts(r) for r in recs], [tuple(sorted(map(tuple, (e.values() for e in r["gold"])))) for r in recs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stats.json")
    args = ap.parse_args()

    systems, gold_ref = {}, None
    for path in sorted(PRED_DIR.glob("*.jsonl")):
        rows, gold = load(path)
        if gold_ref is None:
            gold_ref = gold
        assert gold == gold_ref, f"{path.name}: different test sentences or gold labels"
        systems[path.stem] = rows
    n = len(gold_ref)
    rng = random.Random(args.seed)
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(args.resamples)]

    out = {"n_sentences": n, "resamples": args.resamples, "seed": args.seed, "systems": {}, "pairs": []}
    for name, rows in systems.items():
        p, r, f = micro(rows)
        boot = [micro([rows[i] for i in s]) for s in samples]
        out["systems"][name] = {
            metric: {"value": v, "ci95": [percentile([b[k] for b in boot], 0.025), percentile([b[k] for b in boot], 0.975)]}
            for k, (metric, v) in enumerate((("precision", p), ("recall", r), ("f1", f)))
        }

    for a, b in combinations(systems, 2):
        ra, rb = systems[a], systems[b]
        diff = micro(ra)[2] - micro(rb)[2]
        boot = [micro([ra[i] for i in s])[2] - micro([rb[i] for i in s])[2] for s in samples]
        hits = 0
        for _ in range(args.resamples):
            xa, xb = [], []
            for x, y in zip(ra, rb):
                if rng.random() < 0.5:
                    x, y = y, x
                xa.append(x)
                xb.append(y)
            if abs(micro(xa)[2] - micro(xb)[2]) >= abs(diff) - 1e-12:
                hits += 1
        out["pairs"].append({"a": a, "b": b, "f1_diff": diff,
                             "ci95": [percentile(boot, 0.025), percentile(boot, 0.975)],
                             "p_value": (hits + 1) / (args.resamples + 1)})

    dest = ROOT / args.out
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, s in out["systems"].items():
        lo, hi = s["f1"]["ci95"]
        print(f"{name:28s} F1 {s['f1']['value']:.3f}  [{lo:.3f}, {hi:.3f}]")
    for pr in out["pairs"]:
        lo, hi = pr["ci95"]
        print(f"{pr['a']} - {pr['b']}: {pr['f1_diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={pr['p_value']:.4f}")


if __name__ == "__main__":
    main()
