"""German BERT baseline: token classification on the same sentences as the LLM runs.

Fine-tunes deepset/gbert-base (BIO tags, first sub-token of each word labelled) on the
3,000 training sentences, picks the epoch with the best validation F1, and scores the
500 test sentences exactly like scripts/evaluate.py: entity-level exact match on text
and type. The splits are rebuilt with prepare_data.py's seed and checked against
data/*.jsonl, so every model sees the same sentences.

Usage (PyTorch environment from requirements-dpo.txt):
    python scripts/bert_baseline.py --seed 13 --out results/bert_gbert_base.json \
        --predictions results/predictions/bert_gbert_base.jsonl
"""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import BertForTokenClassification, BertTokenizerFast, get_linear_schedule_with_warmup

from common import COARSE, bio_to_entities, entity_key
from evaluate import f1
from prepare_data import SEED, build

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["O"] + [f"{p}-{t}" for t in COARSE for p in ("B", "I")]
LABEL_ID = {label: i for i, label in enumerate(LABELS)}
MAX_LEN = 512


def splits():
    """Same sentences, in the same order, as data/train|valid|test.jsonl."""
    ds = load_dataset("elenanereiss/german-ler")
    rng = random.Random(SEED)
    out = {}
    for name, split, n in (("train", ds["train"], 3000), ("valid", ds["validation"], 300),
                           ("test", ds["test"], 500)):
        tagged = {}
        for r in split:
            tagged.setdefault(tuple(r["tokens"]), list(r["coarse-ner"]))
        chosen = build(split, n, rng)
        lines = (ROOT / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(chosen), name
        rows = []
        for (tokens, ents), line in zip(chosen, lines):
            m = json.loads(line)["messages"]
            assert m[1]["content"] == " ".join(tokens), f"{name}: sentence order differs"
            assert json.loads(m[2]["content"]) == ents, f"{name}: labels differ"
            rows.append((list(tokens), tagged[tuple(tokens)], ents))
        out[name] = rows
    return out


def encode(tok, rows):
    feats, truncated = [], 0
    for tokens, tags, _ in rows:
        enc = tok(tokens, is_split_into_words=True, truncation=True, max_length=MAX_LEN)
        word_ids = enc.word_ids()
        if max(w for w in word_ids if w is not None) < len(tokens) - 1:
            truncated += 1
        labels, prev = [], None
        for w in word_ids:
            labels.append(-100 if w is None or w == prev else LABEL_ID[tags[w]])
            prev = w
        feats.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels})
    return feats, truncated


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    def pad(key, value):
        return torch.tensor([b[key] + [value] * (n - len(b[key])) for b in batch])
    return {"input_ids": pad("input_ids", pad_id), "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", -100)}


class LengthBatches:
    """Random batches of sentences of similar length, so little padding is computed.

    Each epoch: shuffle, cut into pools of 50 batches, sort each pool by length,
    split it into batches, then shuffle the batch order.
    """

    def __init__(self, feats, batch_size, seed, pool=50):
        self.lengths = [len(f["input_ids"]) for f in feats]
        self.batch_size, self.pool = batch_size, pool
        self.rng = random.Random(seed)

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        self.rng.shuffle(idx)
        size = self.batch_size * self.pool
        batches = []
        for start in range(0, len(idx), size):
            chunk = sorted(idx[start:start + size], key=self.lengths.__getitem__)
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return -(-len(self.lengths) // self.batch_size)


@torch.no_grad()
def predict(model, tok, rows, device, batch_size=32):
    """Tag sentences in length-sorted batches; padding is masked, so the tags match one-at-a-time tagging."""
    model.eval()
    preds = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        sents = [rows[i][0] for i in idx]
        enc = tok(sents, is_split_into_words=True, truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        logits = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).logits
        ids = logits.argmax(-1).tolist()
        for b, i in enumerate(idx):
            tokens = rows[i][0]
            word_tags, prev = ["O"] * len(tokens), None
            for pos, w in enumerate(enc.word_ids(b)):
                if w is not None and w != prev:
                    word_tags[w] = LABELS[ids[b][pos]]
                prev = w
            preds[i] = bio_to_entities(tokens, word_tags)
    return preds


def score(rows, preds):
    tp, fp, fn = Counter(), Counter(), Counter()
    for (_, _, gold_ents), pred in zip(rows, preds):
        gold = Counter(entity_key(e) for e in gold_ents)
        pred_c = Counter(entity_key(e) for e in pred)
        for key in gold | pred_c:
            hit = min(gold[key], pred_c[key])
            tp[key[1]] += hit
            fp[key[1]] += pred_c[key] - hit
            fn[key[1]] += gold[key] - hit
    P, R, F = f1(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    per_type = {t: dict(zip(("precision", "recall", "f1"), f1(tp[t], fp[t], fn[t])), support=tp[t] + fn[t])
                for t in COARSE}
    return {"precision": P, "recall": R, "f1": F}, per_type


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepset/gbert-base")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2,
                    help="split each batch into this many smaller ones (same effective batch, less GPU memory)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--predictions", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    data = splits()
    tok = BertTokenizerFast.from_pretrained(args.model)  # gbert ships only vocab.txt
    model = BertForTokenClassification.from_pretrained(  # gbert config.json has no model_type
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL_ID).to(device)

    train_feats, truncated = encode(tok, data["train"])
    assert args.batch % args.accum == 0, "--batch must be divisible by --accum"
    loader = DataLoader(train_feats, batch_sampler=LengthBatches(train_feats, args.batch // args.accum, args.seed),
                        collate_fn=lambda b: collate(b, tok.pad_token_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = -(-len(loader) // args.accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best, history, t0 = None, [], time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for i, batch in enumerate(loader, 1):
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            (loss / args.accum).backward()
            if i % args.accum == 0 or i == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        if device == "mps":
            torch.mps.empty_cache()
        valid_micro, _ = score(data["valid"], predict(model, tok, data["valid"], device))
        history.append({"epoch": epoch, "valid_f1": valid_micro["f1"], "loss_last_batch": loss.item()})
        print(f"epoch {epoch}: valid F1 {valid_micro['f1']:.3f}", flush=True)
        if best is None or valid_micro["f1"] > best[0]:
            best = (valid_micro["f1"], epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
    train_minutes = (time.perf_counter() - t0) / 60

    model.load_state_dict(best[2])
    t1 = time.perf_counter()
    test_preds = predict(model, tok, data["test"], device)
    latency = (time.perf_counter() - t1) / len(data["test"])
    micro, per_type = score(data["test"], test_preds)
    result = {
        "model": args.model, "seed": args.seed, "device": device, "n_sentences": len(data["test"]),
        "hyperparameters": {"epochs": args.epochs, "lr": args.lr, "batch": args.batch, "accum": args.accum,
                            "max_len": MAX_LEN},
        "best_epoch": best[1], "history": history, "train_minutes": train_minutes,
        "train_sentences_truncated": truncated, "micro": micro, "per_type": per_type,
        "mean_latency_s": latency, "json_valid_rate": None,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.predictions:
        path = ROOT / args.predictions
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for i, ((_, _, gold), pred) in enumerate(zip(data["test"], test_preds)):
                f.write(json.dumps({"i": i, "valid": True, "gold": gold, "pred": pred}, ensure_ascii=False) + "\n")
    print(json.dumps({"micro": micro, "best_epoch": best[1], "train_minutes": round(train_minutes, 1)}, indent=2))


if __name__ == "__main__":
    main()
