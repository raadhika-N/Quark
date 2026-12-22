# Quark

Quark is a from-scratch Small Language Model (SLM) engineering project built in PyTorch. Instead of wrapping high-level model APIs, it implements the full pretraining pipeline—byte-level BPE tokenization, a decoder-only GPT transformer, deterministic data loading, atomic checkpointing with resume, and quantitative evaluation—from first principles.

- **Current Milestone:** `v0.1` (P0 complete) + P1 `T-10`/`T-11` complete (`T-12` error analysis next)
- **v0.1 Pretraining Theme:** Generic English (`TinyStories` subset)
- **P1 Fine-Tuning Task:** English → Hindi translation (`Qwen/Qwen2.5-0.5B` 4-bit QLoRA on `cfilt/iitb-english-hindi`)
- **Target Hardware:** Local CPU for tests/smoke runs; free-tier T4 GPU (Kaggle/Colab) for pretraining and QLoRA fine-tuning

---

## Quick Start

Quark targets **Python 3.12** (matching [CI](.github/workflows/ci.yml)).

### 1. Create a virtual environment and install CPU dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### 2. Run the unit test suite

```bash
pytest -v
```

### 3. Run a CPU smoke test

Prepare the small **TinyShakespeare** dataset with the CPU config (`configs/config_cpu.yaml`) and run the overfit-one-batch sanity gate on CPU. This smoke test verifies that the tokenizer and training loop run end-to-end; it does not reproduce the **TinyStories** pretraining experiment reported in [Results](#results).

```bash
python -m src.tokenizer.prepare --dataset tinyshakespeare --download
python -m src.train.train \
  --config configs/config_cpu.yaml \
  --data-dir data/tinyshakespeare \
  --overfit-one-batch \
  --device cpu
```

---

## Architecture

Quark implements a Pre-LayerNorm decoder-only GPT model (`src/model/gpt.py`) paired with a hand-written byte-level BPE tokenizer (`src/tokenizer/bpe.py`).

```mermaid
flowchart TD
    Text["Raw UTF-8 Text"] --> BPE["Byte-Level BPE Tokenizer (src/tokenizer/bpe.py)"]
    BPE -->|"Token IDs (B, T)"| TokEmb["Token Embedding (vocab_size x d_model)"]
    Pos["Positions 0..T-1"] --> PosEmb["Position Embedding (context_length x d_model)"]
    TokEmb --> AddEmb["Sum + Dropout"]
    PosEmb --> AddEmb
    AddEmb --> BlockSub

    subgraph BlockSub["N x TransformerBlock (src/model/block.py)"]
        direction TB
        LN1["LayerNorm (ln_1)"] --> Attn["CausalSelfAttention (qkv_proj, causal_mask, out_proj)"]
        Attn --> Res1["+ Residual"]
        Res1 --> LN2["LayerNorm (ln_2)"]
        LN2 --> MLP["MLP (d_model -> 4*d_model -> GELU -> d_model)"]
        MLP --> Res2["+ Residual"]
    end

    BlockSub --> LNF["Final LayerNorm (ln_f)"]
    LNF --> Head["Linear LM Head (weight-tied to Token Embedding)"]
    Head -->|"Next-Token Logits (B, T, vocab_size)"| Loss["Cross-Entropy Loss (when targets provided)"]
```

### Component Summary

- **Tokenizer (`src/tokenizer/bpe.py`):** Byte-level BPE starting from a 256-byte UTF-8 base vocabulary plus learned merges (`2,048` vocab size for CPU smoke tests; `8,192` for TinyStories).
- **Embeddings (`src/model/gpt.py`):** Learned token embeddings summed with learned absolute positional embeddings and passed through dropout.
- **Transformer Blocks (`src/model/block.py`):** Pre-LayerNorm (`ln_1`, `ln_2`) residual blocks.
- **Causal Self-Attention (`src/model/attention.py`):** Fused `qkv_proj` linear layer split into `n_heads` heads, scaled dot-product attention masked with a lower-triangular boolean `causal_mask`, attention dropout, `out_proj`, and residual dropout.
- **Feed-Forward Network (`src/model/block.py`):** Two-layer `MLP` with `4 * d_model` hidden expansion, `GELU` activation, and dropout.
- **Output Head (`src/model/gpt.py`):** Final `LayerNorm` (`ln_f`) followed by a bias-free linear `lm_head` weight-tied (`tie_weights: true`) to `token_embedding.weight`.

### Model Configurations

| Config | `vocab_size` | `n_layers` | `n_heads` | `d_model` | `context_length` | Parameters | Purpose |
|---|---:|---:|---:|---:|---:|---:|---|
| [`configs/config_cpu.yaml`](configs/config_cpu.yaml) | 2,048 | 4 | 4 | 128 | 128 | 1,071,872 (~1.07M) | Local CPU smoke tests & CI |
| [`configs/gpt_small.yaml`](configs/gpt_small.yaml) | 8,192 | 6 | 6 | 384 | 256 | 13,891,584 (~13.89M) | T4 GPU pretraining on TinyStories |

---

## Results

Evaluation on the held-out TinyStories validation split (`148,529` tokens, `vocab_size=8,192`, `loss_unit=nats`):

| Model | Details | Validation Loss (nats) | Perplexity | Source Report |
|---|---|---:|---:|---|
| Bigram Baseline | Laplace smoothing (`alpha=1.0`) | 7.30 | 1483.51 | [`reports/bigram_baseline_tinystories.json`](reports/bigram_baseline_tinystories.json) |
| GPT (`gpt_small`) | Step 4,999 (~13.89M params, `context_length=256`) | 7.00 | 1100.65 | [`reports/gpt_perplexity_tinystories.json`](reports/gpt_perplexity_tinystories.json) |

### P1 QLoRA Fine-Tuning (T-11: English → Hindi)

Fine-tuned [`Qwen/Qwen2.5-0.5B`](configs/lora.yaml) with 4-bit NF4 QLoRA (`float16` compute dtype, double quantization) on a Kaggle Tesla T4 GPU using a deterministic `5,000` train / `500` validation / `500` test split (`seed=42`, `max_seq_length=256`) from `cfilt/iitb-english-hindi` (`CC BY-NC 4.0`, non-commercial only):

- **LoRA & Training Config ([`configs/lora.yaml`](configs/lora.yaml)):** `r=16`, `alpha=32`, `dropout=0.05` across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; `batch_size=4`, `gradient_accumulation_steps=4` (effective batch 16), `num_epochs=1`, `lr=2e-4`, `paged_adamw_8bit`.
- **Training Summary ([`reports/lora_train_summary.json`](reports/lora_train_summary.json)):** `8,798,208` / `323,917,696` trainable parameters (`2.7162%`), duration `639.725s`, peak VRAM `4,799.86 MB`, run-wide mean training loss (`final_train_loss`) `3.1013`, validation loss `2.9443`.
- **Fixed 500-Example Test Evaluation ([`reports/task_eval_summary.json`](reports/task_eval_summary.json), [`reports/task_eval_predictions.jsonl`](reports/task_eval_predictions.jsonl)):** Greedy decoding (`do_sample=False`, `max_new_tokens=128`, `sacrebleu==2.6.0`):

| Model | BLEU (0–100) | chrF (0–100) | Source Report |
|---|---:|---:|---|
| Base (`Qwen/Qwen2.5-0.5B`, 4-bit) | 0.1194 | 6.3877 | [`reports/task_eval_summary.json`](reports/task_eval_summary.json) |
| Fine-Tuned QLoRA Adapter | 0.9103 (`+0.7909`) | 12.1254 (`+5.7377`) | [`reports/task_eval_summary.json`](reports/task_eval_summary.json) |

> **Honest Quality Note:** BLEU (`0.9103`) and chrF (`12.1254`) are corpus-level n-gram/character F-scores on a 0–100 scale, not accuracy percentages. While QLoRA fine-tuning measurably improved both metrics over the un-tuned base model, **absolute translation quality remains poor**: outputs frequently exhibit repetitive phrasing, semantic translation errors, and trailing `U+FFFD` (`\ufffd`) replacement characters when greedy generation hits `max_new_tokens=128` mid-UTF-8 Devanagari sequence (`65/500` fine-tuned predictions end with `\ufffd`). Categorized failure analysis is tracked separately in **T-12**.

Committed artifacts live in [`reports/lora_train_summary.json`](reports/lora_train_summary.json), [`reports/task_eval_summary.json`](reports/task_eval_summary.json), and [`reports/task_eval_predictions.jsonl`](reports/task_eval_predictions.jsonl); the local LoRA adapter weights under `ckpt/lora_qwen25_05b/` remain git-ignored.

---

## Visualizations & Sample Outputs

### Training and Validation Loss Curve

![TinyStories Training and Validation Loss Curve](reports/loss_curve_tinystories.png)

### Sample Generations (Model Outputs)

The blockquotes below are **unedited excerpts from 120-token generations** produced by the 13.89M-parameter GPT checkpoint at step 4,999 (`max_new_tokens=120`, `temperature=0.8`, `top_k=40`, `seed=42`; full outputs in [`reports/samples_tinystories.json`](reports/samples_tinystories.json)). At this scale and training budget, the model captures TinyStories vocabulary and dialogue patterns but still exhibits grammatical and coherence errors.

**Prompt:** `Once upon a time`

> Once upon a timeon your friendss and to not for my room song him, "What do you youran he had to play with it!"
>
> Mom. They can cars. They play. They wanted to see them.
> Once upon a time there was a her doll were all hopped in the same in the first. They learned that they decided to make Lily who loved to very not started to bath. [...]

**Prompt:** `Lily found a little`

> Lily found a littletter in to make a cars. Can I limuted the you get birds were car. She is sad. They want. They make them them and said, "Don't worry, Lily."
>
> Tim and Sue tried to felt bad. He wished play in the t. She gave them. [...]

---

## Reproducing Results

Run the commands below in order from a fresh clone—each step generates the dataset, log, or checkpoint inputs required by downstream steps (`data/` is Git-ignored, so `data/tinystories/` is created in Step 1).

### 1. Prepare data and train the BPE tokenizer

Downloads the TinyStories subset (`10,000` stories by default), trains the `8,192`-token BPE tokenizer using `configs/gpt_small.yaml`, and writes `train.bin`, `val.bin`, `tokenizer.json`, and `stats.json` to `data/tinystories/`:

```bash
python -m src.tokenizer.prepare --dataset tinystories --download
```

### 2. Run the Bigram baseline

```bash
python -m src.eval.bigram \
  --data-dir data/tinystories \
  --output reports/bigram_baseline_tinystories.json
```

### 3. Pretrain GPT

On a CUDA GPU (see [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) for the Kaggle T4 workflow):

```bash
python -m src.train.train \
  --config configs/gpt_small.yaml \
  --data-dir data/tinystories \
  --log-path reports/train_log.csv \
  --checkpoint-dir ckpt \
  --device cuda
```

For a shorter CPU-only smoke training run (not equivalent to the TinyStories results), substitute `--config configs/config_cpu.yaml --data-dir data/tinyshakespeare --device cpu` after preparing `data/tinyshakespeare`.

### 4. Plot the loss curve

Uses `reports/train_log.csv` (generated in Step 3) and `reports/bigram_baseline_tinystories.json` (from Step 2):

```bash
python -m src.eval.plot_loss \
  --log-path reports/train_log.csv \
  --bigram-json reports/bigram_baseline_tinystories.json \
  --output reports/loss_curve_tinystories.png
```

> **Checkpoint availability:** `ckpt/latest.pt` is **not included in a fresh clone** because model checkpoints are Git-ignored (`ckpt/` and `*.pt` in `.gitignore`). Before running Step 5 or Step 6, you must complete Step 3 to produce `ckpt/latest.pt` or pass `--checkpoint` pointing to a compatible checkpoint.

### 5. Evaluate held-out perplexity

```bash
python -m src.eval.perplexity \
  --checkpoint ckpt/latest.pt \
  --data-dir data/tinystories \
  --output reports/gpt_perplexity_tinystories.json \
  --device cpu
```

### 6. Generate text samples

```bash
python -m src.eval.sample \
  --checkpoint ckpt/latest.pt \
  --tokenizer data/tinystories/tokenizer.json \
  --prompt "Once upon a time" \
  --prompt "Lily found a little" \
  --max-new-tokens 120 \
  --temperature 0.8 \
  --top-k 40 \
  --seed 42 \
  --device cpu \
  --output reports/samples_tinystories.json
```

### 7. Reproduce P1 QLoRA Fine-Tuning & Evaluation (T-11, GPU Required)

On a CUDA GPU (see [`notebooks/kaggle_t11_lora_finetune.ipynb`](notebooks/kaggle_t11_lora_finetune.ipynb) for the Kaggle T4 workflow):

```bash
python -m src.finetune.lora_train --config configs/lora.yaml
python -m src.eval.task_eval --config configs/lora.yaml --adapter-dir ckpt/lora_qwen25_05b
```

---

## Project Structure

```text
quark/
├── .github/workflows/ci.yml              # Automated CPU pytest workflow (Python 3.12)
├── configs/
│   ├── config_cpu.yaml                   # ~1.07M-param CPU smoke/CI configuration
│   ├── gpt_small.yaml                    # ~13.89M-param T4 GPU pretraining configuration
│   └── lora.yaml                         # Qwen2.5-0.5B 4-bit QLoRA fine-tuning config
├── notebooks/
│   ├── kaggle_train.ipynb                # Kaggle T4 pretraining & kill-and-resume notebook
│   ├── kaggle_lora_smoke.ipynb           # Kaggle T4 4-bit base-model smoke test
│   └── kaggle_t11_lora_finetune.ipynb    # Kaggle T4 QLoRA fine-tuning & evaluation notebook
├── reports/                              # Committed P0/P1 JSON/JSONL reports, loss curve, samples
├── src/
│   ├── eval/                             # Bigram, perplexity, sampling, loss plot, task_eval
│   ├── finetune/                         # LoRA config, data splits, smoke test, QLoRA training
│   ├── model/                            # CausalSelfAttention, TransformerBlock/MLP, GPT
│   ├── tokenizer/                        # Hand-written byte-level BPE tokenizer & data prep
│   └── train/                            # Seeded data loader, atomic checkpointing, training loop
├── tests/                                # Unit and integration tests (CPU)
├── PRD.md                                # Product Requirements Document & decision log
├── requirements.txt                      # Pinned P0 + P1 dependencies
└── tickets.md                            # Project roadmap and ticket tracker
```

---

## Roadmap

- **P0 — From-Scratch Pretraining (`v0.1`, Completed):** Byte-level BPE tokenizer, deterministic data loader, bigram baseline, from-scratch GPT, overfit-one-batch sanity gate, atomic checkpointing & resume, perplexity/sampling evaluation, and Kaggle T4 TinyStories pretraining run.
- **P1 — Fine-Tuning & Error Analysis (In Progress):** `T-10` (decision gates, config, T4 smoke test) and `T-11` (English → Hindi QLoRA fine-tuning & 500-example evaluation) complete; `T-12` (categorized error analysis of `>= 20` failure cases) next.
- **P2 — Depth & Wrap-Up (Planned):** Controlled pretraining ablation, hand-written KV-cache decoding benchmark, final report, and Hugging Face model cards.
- **P3 — Stretch (Not Attempted):** Quantization benchmark (accuracy vs. speed vs. memory) and minimal streaming endpoint (no UI).

---

## Technical Documentation

- [Product Requirements Document (`PRD.md`)](PRD.md)
- [Ticket Tracker & Milestones (`tickets.md`)](tickets.md)
- [CPU CI Workflow (`.github/workflows/ci.yml`)](.github/workflows/ci.yml)
- [CPU Configuration (`configs/config_cpu.yaml`)](configs/config_cpu.yaml)
- [GPT Small Configuration (`configs/gpt_small.yaml`)](configs/gpt_small.yaml)
