"""Second training stage: DPO with TRL, on top of the LoRA fine-tuned model.

TRL trains PyTorch models, so the MLX adapter is first fused into a dequantized copy of
the 4-bit base model. That gives a plain Hugging Face checkpoint (bf16) with the
fine-tuning baked in. DPO then trains a new rank-8 LoRA on it; the reference model is
the same network with that LoRA switched off, so the 3B weights are in memory once.

Usage (from the repo root):
    python -m mlx_lm fuse --model mlx-community/Qwen2.5-3B-Instruct-4bit \
        --adapter-path adapters_resume --save-path work/sft-fused --dequantize
    python scripts/make_pairs.py --adapter adapters_resume --n 1000
    python scripts/train_dpo.py                                   # -> work/dpo-merged
    python scripts/train_dpo.py --report-to wandb                 # also log to W&B
    python -m mlx_lm convert --hf-path work/dpo-merged --mlx-path work/dpo-4bit -q
    python scripts/evaluate.py --model work/dpo-4bit --out results/dpo.json
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from common import messages

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="work/sft-fused")
    ap.add_argument("--pairs", default="data/dpo_pairs.jsonl")
    ap.add_argument("--out", default="work/dpo-merged")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N pairs")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: train N steps, save nothing")
    ap.add_argument(
        "--report-to",
        choices=["none", "wandb"],
        default="none",
        help="wandb: log loss, rewards and settings to Weights & Biases (pip install wandb; wandb login)",
    )
    ap.add_argument("--run-name", default=None, help="the run's name in W&B (default: beta and lr)")
    args = ap.parse_args()

    pairs = [json.loads(l) for l in (ROOT / args.pairs).open(encoding="utf-8")][: args.limit]
    dataset = Dataset.from_list(
        [
            {
                "prompt": messages(p["sentence"]),
                "chosen": [{"role": "assistant", "content": p["chosen"]}],
                "rejected": [{"role": "assistant", "content": p["rejected"]}],
            }
            for p in pairs
        ]
    )
    if args.report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", "LegalLoRA")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / args.base)
    model = AutoModelForCausalLM.from_pretrained(ROOT / args.base, dtype=torch.bfloat16)
    config = DPOConfig(
        output_dir=str(ROOT / "work" / "dpo-run"),
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_length=512,
        precompute_ref_log_probs=True,  # one reference pass up front, not one per step
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to=args.report_to,
        run_name=args.run_name or f"dpo-beta{args.beta}-lr{args.lr:g}",
        seed=args.seed,
    )
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    trainer = DPOTrainer(
        model=model, args=config, train_dataset=dataset, processing_class=tokenizer, peft_config=lora
    )
    trainer.train()

    log = trainer.state.log_history
    (ROOT / "work" / "dpo-run").mkdir(parents=True, exist_ok=True)
    (ROOT / "work" / "dpo-run" / "log.json").write_text(json.dumps(log, indent=1))
    steps = [e for e in log if "loss" in e]
    for e in steps[:1] + steps[-1:]:
        print({k: round(v, 4) for k, v in e.items() if isinstance(v, float)})

    if args.max_steps > 0:
        return
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(ROOT / args.out)
    tokenizer.save_pretrained(ROOT / args.out)
    print(f"{len(pairs)} pairs, merged model written to {args.out}")


if __name__ == "__main__":
    main()
