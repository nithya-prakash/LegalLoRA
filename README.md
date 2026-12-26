# LegalLoRA

LoRA fine-tuning of a 3B open model to extract German legal named entities as strict JSON, trained and evaluated entirely on an Apple M4 laptop (16 GB) with MLX. Compared honestly against the same base model with zero-shot and 5-shot prompting. A second stage tries DPO with Hugging Face TRL on the model's own mistakes; it did not help (see [Second stage: DPO](#second-stage-dpo-with-trl)). A fine-tuned German BERT tagger trained on the same 3,000 sentences does clearly better than every LLM setup: entity F1 0.92 against 0.72 (see [Baseline: German BERT](#baseline-german-bert)).

> Research/portfolio project. Not legal advice, not a production system.

## Demo

### Dashboard

![Dashboard: pick a held-out sentence, run the tuned model, compare with the expert labels, then browse the evaluation results](docs/dashboard.gif)

A Streamlit dashboard ([MP4](docs/dashboard.mp4)) with two tabs:

- **Try it:** pick a held-out test sentence (or type your own), run the tuned model live, and see its entities highlighted next to the expert labels, with an exact-match count.
- **Results:** F1 for zero-shot, 5-shot and the LoRA model, plus F1 per entity type.

The clip is a sequence of screenshots taken from a live session, not a continuous recording. It deliberately includes a failure: the second example (a labour-court sentence) scores 0/2, because the model labels "Zwickau" as a location instead of the court as an organisation and adds extra entities. The first example (two street names) is fully correct. Run it yourself:

```bash
.venv/bin/streamlit run app/dashboard.py
```

It needs the trained adapter in `adapters/` and the data from `scripts/prepare_data.py`.

### Terminal

![Terminal demo: the tuned model extracting entities from four held-out test sentences](docs/demo.gif)

A real terminal recording of `scripts/demo.py` ([MP4](docs/demo.mp4), [asciinema cast](docs/demo.cast)). The four sentences are picked by a fixed, model-independent rule (the longest test sentences of at most 140 characters with two or more expert entities), not by whether the model got them right. In sentence 2 the model adds one entity (`PKH`) that the expert labels do not have.

## Task

Input: one German sentence from a court decision.
Output: a JSON array of `{"text", "type"}` objects, with `type` one of

| Type | Meaning |
|---|---|
| `PER` | Person |
| `ORG` | Organisation (courts, companies, institutions) |
| `LOC` | Location |
| `NRM` | Norm: statute, regulation, contract |
| `REG` | Regulation (administrative rule, decree) |
| `RS` | Case law (court decision) |
| `LIT` | Legal literature |

Example output: `[{"text": "§ 17 BBesG", "type": "NRM"}, {"text": "Bundesverwaltungsgericht", "type": "ORG"}]`

## Results

Held-out test set: 500 sentences (625 gold entities). Base model: `mlx-community/Qwen2.5-3B-Instruct-4bit`. Scoring is entity-level **exact match** on text and type.

| Model | Entity F1 | 95% CI | Precision | Recall | Valid JSON | Latency / sentence |
|---|---|---|---|---|---|---|
| Zero-shot | 0.050 | 0.027–0.077 | 0.146 | 0.030 | 98.8% | 1.3 s |
| 5-shot prompt | 0.374 | 0.329–0.419 | 0.421 | 0.336 | 99.2% | 8.5 s |
| LoRA, step 250 of 750 | 0.694 | – | 0.687 | 0.701 | 97.8% | 3.0 s |
| **LoRA, resumed to step 750** | **0.721** | 0.680–0.762 | 0.733 | 0.709 | 96.8% | 3.1 s |
| LoRA resumed, fused and re-quantized | 0.729 | – | 0.740 | 0.718 | 96.4% | 2.9 s |
| + DPO with TRL | 0.728 | – | 0.729 | 0.726 | 97.2% | 2.7 s |
| LoRA resumed, fused, GGUF Q4_K_M in llama.cpp | 0.725 | – | 0.735 | 0.715 | 97.2% | [see below](#running-it-in-llamacpp-gguf) |
| **German BERT (gbert-base), mean of 3 seeds** | **0.921** | seeds: 0.903–0.931 | 0.902 | 0.941 | not JSON | 0.015 s (batches of 32) |

The 95% intervals come from a bootstrap over the 500 test sentences (`scripts/stats.py`). Rows marked – have no saved per-sentence predictions, so no interval. For BERT the range is the three seeds' F1; each seed's own interval is about ±0.025.

Per-type F1 (support in the test set):

| Type | Zero-shot | 5-shot | LoRA step 250 | LoRA resumed | German BERT (mean of 3) | n |
|---|---|---|---|---|---|---|
| NRM | 0.00 | 0.64 | 0.86 | 0.81 | 0.96 | 202 |
| PER | 0.00 | 0.00 | 0.77 | 0.79 | 0.97 | 45 |
| LIT | 0.00 | 0.16 | 0.74 | 0.56 | 0.91 | 38 |
| RS | 0.02 | 0.27 | 0.68 | 0.72 | 0.91 | 164 |
| ORG | 0.19 | 0.20 | 0.52 | 0.66 | 0.89 | 95 |
| LOC | 0.09 | 0.00 | 0.47 | 0.62 | 0.96 | 40 |
| REG | 0.00 | 0.05 | 0.42 | 0.51 | 0.76 | 41 |

The resumed adapter gains on ORG, LOC and REG and loses on LIT and NRM. With 38 LIT entities in the test set, the LIT drop could be partly noise.

Raw numbers: `results/*.json` (`bert_gbert_base_seed*.json` for BERT, `stats.json` for the intervals and paired tests, `predictions/*.jsonl` for every sentence's gold and predicted entities; `tuned_step250*.json` and `tuned_resumed_step750*.json`; the `_dedup` files exclude test sentences that also appear in train; `sft_fused_requantized.json` and `dpo.json` are the DPO comparison; `gguf_q4km.json` is the llama.cpp run). Latency is mean wall-clock per sentence on the M4 and includes the long prompt for the 5-shot run.

### Are the differences real?

Paired tests on the same 500 sentences (`results/stats.json`): bootstrap 95% interval of the F1 difference, and an approximate randomization test with 10,000 shuffles (p = 0.0001 is the smallest value it can give).

| Comparison | F1 difference | 95% CI | p |
|---|---|---|---|
| LoRA resumed − 5-shot prompt | +0.347 | +0.292 to +0.402 | < 0.001 |
| 5-shot prompt − zero-shot | +0.323 | +0.274 to +0.373 | < 0.001 |
| German BERT − LoRA resumed (each of the 3 seeds) | +0.182 to +0.210 | lowest bound +0.140 | < 0.001 for each |
| German BERT seed 14 − seeds 13 and 15 | −0.027, −0.028 | both exclude 0 | 0.005, < 0.001 |

The last row matters: two training runs that differ only in the random seed differ by almost 3 F1 points, and the test calls that difference significant. So the test only covers sampling noise from the 500 sentences, not run-to-run variation. Differences of a few points between single LLM runs in the table above (fused, DPO, GGUF) should not be read as real.

## Baseline: German BERT

A classic token tagger, to check whether an LLM is the right tool here at all. `deepset/gbert-base` (110M parameters) with a token-classification head, trained on the same 3,000 sentences with the dataset's own BIO tags and scored with the same exact-match entity scorer on the same 500 test sentences (`scripts/bert_baseline.py`). Settings, chosen once and not tuned: AdamW, learning rate 5e-5, batch 16 (two steps of 8 with gradient accumulation, to fit in GPU memory), 4 epochs with 10% warm-up, best epoch by validation F1 (epoch 4 for every seed), sentences up to 512 tokens (none were cut). Each seed trained in about 10 minutes on the M4 GPU.

It wins on every entity type, and by the most where the LLM was weakest (LOC 0.96 against 0.62, LIT 0.91 against 0.56). REG is the hardest type for both. For a fixed set of labels with 3,000 annotated sentences, a fine-tuned encoder is both more accurate and far cheaper to run. The LLM's advantages are elsewhere: one model and one prompt format for many tasks, no tagging scheme, and output that is already JSON.

## Method

- **Data:** [German Legal Entity Recognition](https://huggingface.co/datasets/elenanereiss/german-ler) (expert-annotated court decisions, CC BY 4.0), using its 7-class coarse scheme. BIO tags are converted to entity spans. Splits are subsampled with a fixed seed: 3,000 train / 300 validation / 500 test sentences, with about 25% of each split containing no entity. Labels are the dataset's own; none are LLM-generated.
- **Training:** LoRA (rank 8, scale 20, 16 layers, 6.65M trainable parameters = 0.22%) with `mlx-lm`, learning rate 1e-4, batch 4, max sequence length 768, loss on the JSON answer only. Config: `configs/lora_qwen3b.yaml`.
- **Baselines:** same base model, same system prompt. The 5-shot baseline prepends the first 5 training sentences that contain entities (deterministic).
- **Decoding:** greedy (temperature 0), at most 400 new tokens.

## Second stage: DPO with TRL

The fine-tuned model still gets 232 of 1,000 training sentences wrong, so I tried to teach it directly from its own mistakes with Direct Preference Optimization.

- **Pairs:** `scripts/make_pairs.py` runs the resumed adapter greedily on 1,000 shuffled training sentences. Wherever its entities differ from the gold ones (or the JSON is invalid), the gold answer becomes `chosen` and the model's answer `rejected`. That gave 232 pairs, 30 of them with invalid JSON on the rejected side. Only training sentences are used.
- **From MLX to PyTorch:** TRL trains PyTorch models, so the MLX adapter is fused into a dequantized copy of the 4-bit base (`mlx_lm fuse --dequantize`), giving a plain bf16 Hugging Face checkpoint.
- **Training:** `scripts/train_dpo.py` trains a new LoRA (rank 8, alpha 16, all attention and MLP projections) with TRL's `DPOTrainer` on the Mac's GPU (MPS): beta 0.1, learning rate 5e-5 with cosine decay and 10% warmup, batch 1 with 8 gradient-accumulation steps, one epoch (29 optimizer steps), sequences up to 512 tokens. The reference model is the same network with the new LoRA switched off, so the 3B weights are loaded only once. It took about 45 minutes.
- **Back to MLX:** the merged model is quantized to 4 bits again (`mlx_lm convert -q`) and scored with the same `evaluate.py`. The fine-tuned model went through the same fuse, dequantize and re-quantize path, so both rows are compared like for like.

During training the loss fell from 0.693 to 0.659, and on the last five steps the model preferred the gold answer in 73% of pairs, but the reward margin stayed small (0.07). The loss, rewards, reward margin and all settings of the run are logged on Weights & Biases: [DPO run on W&B](https://forge.coreweave.com/wandb/nithyaprakash1209-brandenburgische-technische-universit/LegalLoRA/runs/3atxpwq4). A second run with the same seed gave the same curves and the same scores (F1 0.728, 97.2% valid JSON).

**Result: no gain.** F1 is 0.728 against 0.729. Precision fell by a point, recall rose by a point, and valid JSON went from 96.4% to 97.2% (4 more of 500 sentences). Per type, PER went from 0.79 to 0.82 and LOC fell from 0.63 to 0.58; the other types moved by less than 0.01. On 500 sentences none of these differences is meaningful. The LoRA adapter stays the main model.

## Running it in llama.cpp (GGUF)

The fine-tuned model also runs outside MLX, as one GGUF file in llama.cpp:

- **Conversion:** the resumed adapter is fused into a dequantized copy of the base (the same command as the DPO stage), llama.cpp's `convert_hf_to_gguf.py` writes a 16-bit GGUF (5.7 GiB), and `llama-quantize` makes it Q4_K_M (1.8 GiB, 4.99 bits per weight). The chat template travels inside the file. llama.cpp build 13368 (commit 7b923e6).
- **Scoring:** `evaluate.py --server` sends the same messages to `llama-server --jinja` with greedy decoding; parsing and exact-match scoring are the same code as for MLX.
- **Result on all 500 test sentences:** F1 0.725, against 0.729 for the fused and re-quantized MLX model, with valid JSON 97.2% against 96.4%. Per type, PER went from 0.79 to 0.83, ORG from 0.63 to 0.69 and LOC from 0.63 to 0.57. On 500 sentences none of these differences is meaningful.
- **Speed:** on the same first 50 test sentences, run one after the other on the M4's GPU, llama.cpp took 4.2 s per sentence and MLX's 4-bit fused model 3.6 s (100 sentences: 4.3 s against 3.7 s). Both runs were on battery with Low Power Mode on, so they are slower than the table's other rows. On this Mac MLX is about 15–20% faster; what the GGUF adds is portability, since llama.cpp also runs on Linux, Windows and CPUs, where MLX does not.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd scripts && ../.venv/bin/python prepare_data.py && cd ..
./scripts/train.sh
cd scripts
../.venv/bin/python evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-4bit --out results/base_zeroshot.json
../.venv/bin/python evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-4bit --fewshot 5 --out results/base_fewshot5.json
../.venv/bin/python evaluate.py --model mlx-community/Qwen2.5-3B-Instruct-4bit --adapter ../adapters --out results/tuned.json
```

Training uses about 10-15 s per step on an M4 with 16 GB, so the planned 750 steps take roughly 2.5 hours.

The resumed adapter was produced by running the remaining 500 steps from the step-250 checkpoint:

```bash
.venv/bin/python -m mlx_lm lora --config configs/lora_qwen3b.yaml --adapter-path adapters_resume \
  --resume-adapter-file adapters/0000250_adapters.safetensors --iters 500 --seed 14
```

It took about 2 hours 10 minutes. `evaluate.py --out` is relative to the repo root (`--out results/x.json`).

German BERT baseline and the statistics (from the repo root; the BERT script needs both `requirements.txt` and `requirements-dpo.txt`). Add `--predictions results/predictions/<name>.jsonl` to the `evaluate.py` runs above to save the per-sentence results that `stats.py` reads:

```bash
for s in 13 14 15; do
  .venv/bin/python scripts/bert_baseline.py --seed $s --out results/bert_gbert_base_seed$s.json \
    --predictions results/predictions/bert_gbert_base_seed$s.jsonl
done
.venv/bin/python scripts/stats.py
```

The DPO stage (from the repo root; needs about 15 GB of disk for the model copies in `work/`):

```bash
.venv/bin/pip install -r requirements-dpo.txt
.venv/bin/python -m mlx_lm fuse --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --adapter-path adapters_resume --save-path work/sft-fused --dequantize
.venv/bin/python scripts/make_pairs.py --adapter adapters_resume --n 1000
.venv/bin/python scripts/train_dpo.py   # add --report-to wandb to log to W&B (pip install wandb, wandb login)
.venv/bin/python -m mlx_lm convert --hf-path work/sft-fused --mlx-path work/sft-4bit -q
.venv/bin/python -m mlx_lm convert --hf-path work/dpo-merged --mlx-path work/dpo-4bit -q
.venv/bin/python scripts/evaluate.py --model work/sft-4bit --out results/sft_fused_requantized.json
.venv/bin/python scripts/evaluate.py --model work/dpo-4bit --out results/dpo.json
```

llama.cpp (needs `brew install llama.cpp` and, for the converter, the DPO requirements):

```bash
.venv/bin/python -m mlx_lm fuse --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --adapter-path adapters_resume --save-path work/sft-fused --dequantize
git clone https://github.com/ggml-org/llama.cpp work/llama.cpp && git -C work/llama.cpp checkout 7b923e60a
.venv/bin/python work/llama.cpp/convert_hf_to_gguf.py work/sft-fused --outtype f16 --outfile work/legal-ner-f16.gguf
llama-quantize work/legal-ner-f16.gguf work/legal-ner-Q4_K_M.gguf Q4_K_M
llama-server -m work/legal-ner-Q4_K_M.gguf --jinja -c 4096 -np 1 -ngl 99 --host 127.0.0.1 --port 8081 &
.venv/bin/python scripts/evaluate.py --server http://127.0.0.1:8081 --out results/gguf_q4km.json
```

**Tests.** `pip install pytest && python -m pytest tests` runs 19 tests of the scoring code (BIO spans, JSON parsing, F1, the bootstrap helpers) in CI on every push. They also recompute F1, precision and recall from each saved prediction file in `results/predictions/` and check that they match the reported numbers. No model or GPU is needed.

## Limitations

- **Resumed, not continuous, training.** The first run was stopped at step 250 of a planned 750. The remaining 500 steps were run later as a second run that loads the step-250 adapter, with a different data-shuffle seed (14) and a freshly initialised optimizer (Adam state was not saved). So some training sentences were seen twice and some not at all; this is not a clean single epoch. Final validation loss was 0.044, but it was 0.031 at step 375 of the second run, so the last checkpoint is not necessarily the best one. The training logs are not committed.
- **Possible train/test leakage.** The dataset is split by sentence and the Hugging Face version has no document IDs, so sentences from the same court decision may appear on both sides. Scores may be optimistic. Checked: 49 of the 500 test sentences also appear verbatim in the training set; re-scoring on the remaining 451 (`evaluate.py --dedup`, `results/tuned_step250_dedup.json`) gives the same F1 (0.693) for step 250 and 0.711 vs 0.721 for the resumed adapter (`results/tuned_resumed_step750_dedup.json`), so exact duplicates add at most about a point. Near-duplicates from the same decisions are not ruled out.
- **Single run, single seed, 500 test sentences.** The resumed adapter's F1 has a 95% interval of 0.680–0.762. It scores 2.7 points higher than step 250 (0.721 vs 0.694; 0.711 vs 0.693 with duplicates removed), but step 250 has no saved per-sentence predictions, so this was not tested, and BERT shows that seeds alone can move F1 by about 3 points. Valid-JSON rate fell by a point (97.8% to 96.8%).
- **Strict scoring.** Exact text and type match; partially correct spans count as errors.
- **Invalid outputs.** 2.2% of step-250 outputs and 3.2% of resumed-adapter outputs were not valid JSON. For step 250 these were repetition loops that hit the 400-token cap; I did not break down the resumed ones.
- **Weak classes.** REG (F1 0.51), LIT (0.56) and LOC (0.62) score lowest. LOC and LIT are also the rarest types in training (156 and 247 of 3,977 entities); REG is about as common as PER (282 against 283), which scores 0.79, so frequency explains only part of it.
- **Domain.** Court decisions only. Not tested on contracts or other legal text.
- **DPO: one run, one setting.** One epoch over 232 pairs with settings chosen without tuning. More pairs (several sampled answers per sentence), more epochs or a different beta might help; I did not try them. Pair generation used greedy decoding, so each sentence gives at most one rejected answer.
- **Re-quantization.** Fusing and re-quantizing changed the fine-tuned model's F1 from 0.721 to 0.729 on its own, which is about as large as any difference in this table.
- **GGUF tested on one machine.** The GGUF ran only on this Mac's GPU (Metal), and the 500-sentence run's own latency is not used because other jobs ran at the same time. The GGUF file is not published.
- Only one base model and one prompt were tried; no hyperparameter search was run, for the LLM or for BERT.
- **BERT latency is not comparable one-to-one.** BERT tags 32 sentences at once on the GPU; the LLM runs were timed one sentence at a time, and generate JSON token by token.

## Data licence and citation

The LER dataset is licensed CC BY 4.0. If you use it, cite:

Leitner, E., Rehm, G., Moreno-Schneider, J. *A Dataset of German Legal Documents for Named Entity Recognition.* LREC 2020. arXiv:2003.13016.

Code in this repository is MIT licensed (see `LICENSE`). The base model is subject to its own licence.
