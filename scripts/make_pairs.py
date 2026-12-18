"""Preference pairs for DPO, from the fine-tuned model's own mistakes on training sentences.

For every training sentence the adapter gets wrong (different entities, or invalid JSON),
one pair: chosen = the gold answer, rejected = what the model said. No test data is used.

Usage (from the repo root):
    python scripts/make_pairs.py --adapter adapters_resume --n 1000 --out data/dpo_pairs.jsonl
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from common import entity_key, messages, parse_prediction

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n", type=int, default=1000, help="training sentences to try")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/dpo_pairs.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l)["messages"] for l in (ROOT / "data" / "train.jsonl").open(encoding="utf-8")]
    random.Random(args.seed).shuffle(rows)
    model, tok = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)
    kept = 0
    with (ROOT / args.out).open("w", encoding="utf-8") as out:
        for i, m in enumerate(rows[: args.n]):
            sentence, gold_text = m[1]["content"], m[2]["content"]
            prompt = tok.apply_chat_template(messages(sentence), add_generation_prompt=True)
            raw = generate(model, tok, prompt=prompt, max_tokens=400, sampler=sampler).strip()
            pred = parse_prediction(raw)
            gold = Counter(entity_key(e) for e in json.loads(gold_text))
            if pred is None or Counter(entity_key(e) for e in pred) != gold:
                pair = {"sentence": sentence, "chosen": gold_text, "rejected": raw,
                        "rejected_valid_json": pred is not None}
                out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                out.flush()
                kept += 1
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{args.n} sentences, {kept} pairs", flush=True)
    print(f"done: {kept} pairs from {args.n} sentences")


if __name__ == "__main__":
    main()
