# Quark— Product Requirements Document v1.0

**Status:** Final v1.0 (synthesized from `notes.md`)<br>
**Date:** 5 December 2026<br>
**Owner:** radhika<br>
**Project:** Quark<br>
**Product:** End-to-end small language model engineering, pretraining, LoRA fine-tuning, and evaluation suite<br>
**Audience:** Project owner (primary), recruiters, technical interviewers, and open-source maintainers (secondary)<br>
**Target completion:** 28 December 2026<br>
**Supersedes:** Draft v1 (`notes.md`, 5 December 2026)

> This PRD is a detailed planning and implementation contract. It records the
> current decisions, open decision gates, typed interfaces, configuration and
> checkpoint schemas, acceptance criteria, and delivery boundaries. Items marked
> **Open decision** or **TBD** are explicit scheduled gates or post-baseline
> targets; they are not assumptions or permission to invent parallel
> conventions.

## Contents

1. [Document status and project facts](#1-document-status-and-project-facts)
2. [Product overview](#2-product-overview)
3. [User stories](#3-user-stories)
4. [Scope and priorities](#4-scope-and-priorities)
5. [Open decisions and decision gates](#5-open-decisions-and-decision-gates)
6. [Architecture and lifecycle](#6-architecture-and-lifecycle)
7. [Functional requirements](#7-functional-requirements)
8. [Data, tokenization, and baselines](#8-data-tokenization-and-baselines)
9. [Compute plan, quotas, and fallbacks](#9-compute-plan-quotas-and-fallbacks)
10. [Configuration, checkpointing, and logging schemas](#10-configuration-checkpointing-and-logging-schemas)
11. [Typed interfaces and testing seams](#11-typed-interfaces-and-testing-seams)
12. [Evaluation and acceptance metrics](#12-evaluation-and-acceptance-metrics)
13. [Non-functional requirements](#13-non-functional-requirements)
14. [Acceptance tests](#14-acceptance-tests)
15. [Milestones and timeline](#15-milestones-and-timeline)
16. [Repository layout](#16-repository-layout)
17. [Risks and mitigations](#17-risks-and-mitigations)
18. [Deliverables and definition of done](#18-deliverables-and-definition-of-done)
19. [Change log](#19-change-log)

## 1. Document status and project facts

| Item | Value | Status / owner |
|---|---|---|
| Project | Quark — solo, learning-first SLM engineering project | Confirmed |
| Owner | Pally (engineering student / early-career developer) | Confirmed |
| Start date | 5 December 2026 | Confirmed |
| Away period | 15–19 December 2026 (no project work planned) | Confirmed |
| Target completion | 28 December 2026 (~19 working days, 3–4 hours/day) | Working target |
| Parallel commitments | LeetCode (5/day target), reading, open-source contributions | Active constraint |
| Hardware (local) | Laptop with Intel UHD graphics only (no local NVIDIA GPU) | Confirmed |
| Compute (cloud) | Kaggle free tier primary (~30 GPU hrs/week, 12-hour sessions); Colab free tier backup | Budgeted at ~15 GPU hrs/week |
| Budget | Strictly free (paid GPU rental is a last-resort fallback only) | Confirmed |
| Planning status | Final v1.0 | Defining implementation contract |

### Project in one paragraph

Quark is a solo, learning-first engineering project in which the owner
builds the full lifecycle of a small language model: BPE tokenizer, GPT-style
decoder-only transformer written from scratch (10–30M parameters), fp16
mixed-precision pretraining loop with deterministic data loading and atomic
checkpoint/resume, bigram baseline, parameter-efficient LoRA/QLoRA fine-tuning
of a 0.5B-class open model, and rigorous evaluation. Everything runs on free
cloud GPUs (Kaggle primary, Colab backup) with a CPU-only fallback config. The
deliverable is a public GitHub repository with reproducible code, experiment
logs, a results report, model cards, a short blog post, and at least one
upstream open-source PR.

## 2. Product overview

### 2.1 Problem and motivation

Most beginner ML portfolios consist of API wrappers or "chat with PDF"
applications that demonstrate little understanding of how language models
actually work. The owner wants deep, first-principles mastery: why attention
works, why training diverges, how fine-tuning differs from pretraining, and how
to tell whether a model actually improved.

At the same time, the owner has roughly 19 working days, no local GPU, and
parallel commitments (LeetCode, reading, open source). The project must be
strictly scoped to survive free-tier compute limits, mid-session disconnects,
and a 5-day away window without losing momentum or rigor.

### 2.2 Goals

| ID | Goal | Success criterion |
|---|---|---|
| **G-1** | Understand internals | Implement tokenizer, causal self-attention, transformer blocks, training loop, and sampling from scratch without relying on high-level model classes. |
| **G-2** | Run real experiments | Train at least one from-scratch model to a measurable result, log metrics, and compare against a bigram baseline. |
| **G-3** | Learn the practical workflow | Implement atomic checkpointing, mid-run auto-resume, experiment tracking, fp16 mixed precision, and LoRA/QLoRA fine-tuning. |
| **G-4** | Evaluate honestly | Back every claim in the final report with a number from a reproducible run, including >= 20 categorized failure cases for fine-tuning. |
| **G-5** | Produce portfolio-grade output | Ship a clean public repo with architecture diagram, reproducible README, results report, Hugging Face model cards, short blog post, and >= 1 upstream OSS PR. |

### 2.3 Users and audience

- **Primary user (Project owner):** An engineering student or early-career
  developer comfortable with Python, learning PyTorch and transformer internals
  through hands-on implementation and controlled experiments.
- **Secondary audience (Recruiters & interviewers):** Technical reviewers
  inspecting code quality, experimental rigor, and reproducibility from a
  fresh clone.
- **Secondary audience (Open-source maintainers):** Maintainers reviewing
  upstream documentation, test, or bug-fix PRs originating from this work.

## 3. User stories

1. As the project owner, I want to train a byte-pair-encoding (BPE) tokenizer on my chosen corpus (hand-written, via the Hugging Face `tokenizers` library, or both compared), so that I understand subword tokenization and its impact on sequence length.
2. As the project owner, I want the tokenizer to pass encode, decode, and round-trip tests (`decode(encode(x)) == x`), so that text preprocessing is lossless and reliable.
3. As the project owner, I want to report my vocabulary size choice and its effect on sequence length, so that I can justify the tokenizer configuration in my write-up.
4. As the project owner, I want a GPT-style decoder-only transformer implemented from scratch with token and positional embeddings, causal multi-head self-attention, MLP, residual connections, LayerNorm, and optional weight tying, so that I understand every component without high-level model classes.
5. As the project owner, I want to configure the transformer architecture (layers, heads, embedding size, context length, dropout) via a single config file, so that I can run controlled experiments cleanly.
6. As the project owner, I want the from-scratch model to target roughly 10–30M parameters and print its exact parameter count at startup, so that I can verify scale fits free-tier GPU memory.
7. As the project owner, I want to run an overfit-one-batch sanity test driving loss near zero before any long run, so that I catch architecture or gradient bugs early.
8. As the project owner, I want a training loop with AdamW, warmup plus cosine learning-rate schedule, and gradient clipping, so that pretraining converges stably.
9. As the project owner, I want fp16 mixed-precision training with gradient scaling, so that training fits and runs efficiently on Kaggle/Colab T4 GPUs (which lack bf16).
10. As the project owner, I want a step-based, seeded data loader, so that resuming a run never repeats or skips training data.
11. As the project owner, I want periodic evaluation on a held-out split logging train loss, val loss, learning rate, tokens per second, and gradient norm (to Weights & Biases or CSV), so that I can regenerate loss curves from logs.
12. As the project owner, I want a sampling script supporting temperature and top-k decoding, so that I can inspect generated text at fixed checkpoints.
13. As the project owner, I want checkpoints saving model weights, optimizer state, scaler state, step counter, config, and RNG states every 10–15 minutes via atomic writes (temp file then rename), so that a disconnect cannot corrupt the latest checkpoint.
14. As the project owner, I want Kaggle checkpoints pushed to a private Hugging Face Hub repo and Colab checkpoints saved to Google Drive, so that progress survives ephemeral session resets.
15. As the project owner, I want the training script to auto-resume from the latest checkpoint on startup if one exists, so that recovery requires zero manual state reconstruction.
16. As the project owner, I want to kill a run mid-training and restart it to confirm the loss curve continues smoothly, so that I trust resumability before multi-hour runs.
17. As the project owner, I want a bigram baseline loss recorded before training the transformer, so that I have an honest floor to prove the transformer learned structure.
18. As the project owner, I want held-out validation loss, perplexity, and saved qualitative samples at fixed checkpoints, so that every claim is backed by reproducible artifacts.
19. As the project owner, I want to fine-tune a 0.5B-class open model using LoRA or QLoRA (with 4-bit loading if needed) on a 16 GB T4 with pinned dependencies, so that I learn practical parameter-efficient fine-tuning.
20. As the project owner, I want to evaluate the fine-tuned model on a fixed test set against the base model (and optionally a prompt-only baseline) while reporting trainable parameter count, training time, and peak memory, so that I can quantify fine-tuning impact.
21. As the project owner, I want a categorized error analysis of at least 20 failure cases from the fine-tuned model, so that I understand where and why the model fails.
22. As the project owner, I want at least one controlled ablation (varying context length, LR, width, or depth with all else fixed), so that my report includes empirical insights.
23. As the project owner, I want to implement KV-cache generation by hand and benchmark tokens per second with and without the cache, so that I understand inference optimization.
24. As the project owner, I want (if P0–P2 finish early) to quantize the fine-tuned model and compare accuracy, speed, and memory against full precision, and optionally build a minimal streaming endpoint without UI work.
25. As the project owner, I want a CPU-only fallback configuration (1–3M parameter model on a small corpus such as TinyShakespeare), so that I can test locally or when GPU quota is exhausted.
26. As the project owner, I want a CPU test suite (tokenizer round-trip, attention mask correctness, checkpoint save/load) running in GitHub Actions CI, so that changes do not break core invariants.
27. As a recruiter or interviewer, I want a clean README with an architecture diagram, results tables, loss curves, and exact reproduction commands, so that I can verify the work from a fresh clone.
28. As an open-source maintainer, I want at least one upstream PR (docs, test, or bug fix) in a library used during the project, so that the project contributes back to the ecosystem.

## 4. Scope and priorities

### 4.1 Priority tiers and cut rule

| Priority | Component | Rule |
|---|---|---|
| **P0 (Must ship)** | BPE tokenizer, GPT from scratch, training loop with logging, atomic checkpoint/resume, text sampling, validation loss and perplexity, loss curve, bigram baseline | Project is a failure without these. P0 alone is a complete, credible project. |
| **P1 (Should ship)** | LoRA/QLoRA fine-tune of a 0.5B-class pretrained open model on one chosen task, with before/after evaluation and >= 20 categorized error cases | Core of the second half of the project. |
| **P2 (Nice to have)** | 1–2 controlled ablations (context length, LR, width, or depth), hand-written KV-cache implementation and speed comparison | Adds depth to the write-up. |
| **P3 (Stretch)** | Quantization benchmark (accuracy vs. speed vs. memory), minimal streaming endpoint (no UI) | Only if P0–P2 are done early. |

**Cut rule:** If time runs short, cut strictly from the bottom up (`P3 -> P2 -> P1`). Never compromise P0 invariants or reproducibility.

### 4.2 Explicitly out of scope

- **No RAG application or chat UI:** Explicitly excluded in favor of ML and training internals depth.
- **No billion-parameter pretraining:** No attempt to pretrain at large scale or compete with existing frontier/open models.
- **No production serving, authentication, or multi-user features:** Beyond an optional P3 minimal streaming endpoint, no serving infrastructure is in scope.
- **No buying hardware:** Paid GPU rental is a last-resort fallback only if free tiers and CPU fallbacks cannot unblock a critical run.

## 5. Open decisions and decision gates

Items below are **Open decisions** with scheduled decide-by dates. Once resolved, decisions should be recorded in the repository configs and README.

| # | Decision | Options | Decide by | Status |
|---:|---|---|---|---|
| 1 | Pretraining corpus | TinyStories subset, small Wikipedia subset, or small Hindi corpus | 6 Dec 2026 | **Decided:** TinyStories subset |
| 2 | Tokenizer approach | Hand-written BPE, Hugging Face `tokenizers` library, or both compared | 6 Dec 2026 | **Decided:** Hand-written BPE |
| 3 | Logging tool | Weights & Biases vs. CSV + plotting script | 6 Dec 2026 | **Decided:** CSV + Matplotlib |
| 4 | Theme | Generic English vs. Indian-language focus | 12 Dec 2026 | **Decided:** Generic English for `v0.1` pretraining (TinyStories); explore Indian-language adaptation in P1 fine-tuning |
| 5 | Fine-tuning base model | A 0.5B-class open model (verify licenses and current availability) | 19 Dec 2026 (before returning) | **Decided:** `Qwen/Qwen2.5-0.5B` base model (Apache 2.0); 4-bit QLoRA default with FP16 LoRA fallback |
| 6 | Fine-tuning task | Instruction following, Hindi-English translation, code explanation, or domain Q&A (must have a measurable test set) | 20 Dec 2026 | **Decided:** Hindi–English translation on `cfilt/iitb-english-hindi` (`CC BY-NC 4.0`, non-commercial only); fixed deterministic subset (5,000 train / 500 val / 500 test); evaluated with BLEU and chrF |

## 6. Architecture and lifecycle

### 6.1 End-to-end pipeline overview

1. **Tokenization & Baseline (P0):** Train BPE tokenizer on chosen corpus, verify round-trip fidelity, tokenize train/val splits, and compute the bigram baseline validation loss.
2. **Sanity Verification (P0):** Instantiate the from-scratch GPT model from YAML config, print exact parameter count (target 10–30M), and run the overfit-one-batch sanity test until loss approaches zero.
3. **Pretraining & Checkpointing (P0):** Execute the seeded, step-based fp16 training loop with AdamW, warmup + cosine LR decay, and gradient clipping. Evaluate periodically on the held-out split, log metrics, save qualitative samples at fixed checkpoints, and write atomic checkpoints every 10–15 minutes (with Hub/Drive sync). On restart, auto-resume from the latest checkpoint.
4. **Fine-Tuning & Error Analysis (P1):** Load a 0.5B-class open model (using 4-bit QLoRA if needed to fit 16 GB T4 VRAM), fine-tune on the chosen task with pinned `transformers`/`peft` versions, evaluate base vs. fine-tuned (and optional prompt-only baseline) on a fixed test set, and categorize >= 20 failure cases.
5. **Depth & Stretch (P2/P3):** Run controlled ablations (one variable changed, rest fixed), implement manual KV-cache decoding and benchmark tokens/sec, and (if time permits) benchmark quantization and a minimal streaming endpoint.

### 6.2 Lifecycle invariants

- **No long run without sanity pass:** No multi-hour pretraining run may launch until the overfit-one-batch test drives loss near zero.
- **No unresumable run:** No training run may exceed the cloud session limit without a verified atomic checkpoint/resume path; preferred single-run duration is under 2 hours, and any run projected over 6–8 hours must be scoped down.
- **Deterministic data order:** Resuming from checkpoint `step = S` must consume the exact same batch sequence from `S + 1` onward—never repeating or skipping data.
- **Atomic checkpointing:** Checkpoints are always written to a temporary file and atomically renamed so a mid-write disconnect cannot corrupt the last known-good state.
- **Honest baselines:** Transformer validation loss is always compared against the bigram baseline; fine-tuned task metrics are always compared against the un-tuned base model on the identical fixed test set.

## 7. Functional requirements

| ID | Requirement | Priority | Acceptance criteria |
|---|---|---|---|
| **FR-1** | BPE tokenizer | P0 | Train BPE on chosen corpus (hand-written, `tokenizers` library, or both); pass `decode(encode(x)) == x` round-trip tests; report vocab size choice and sequence-length effect. |
| **FR-2** | GPT from scratch | P0 | Decoder-only transformer with token + positional embeddings, causal multi-head self-attention, MLP, residual connections, LayerNorm, optional weight tying; ~10–30M params; prints parameter count at startup; configured via single YAML file. |
| **FR-3** | Overfit-one-batch sanity test | P0 | Model drives loss near zero on a single small batch before any long run is launched. |
| **FR-4** | Pretraining loop | P0 | AdamW, warmup + cosine LR schedule, gradient clipping, fp16 mixed precision with `GradScaler`, step-based seeded data loader. |
| **FR-5** | Metrics & sampling | P0 | Periodic held-out eval logging train loss, val loss, LR, tokens/sec, and grad norm to W&B or CSV; sampling script with temperature and top-k. |
| **FR-6** | Atomic checkpoint & auto-resume | P0 | Save model weights, optimizer state, scaler state, step counter, config, and RNG states every 10–15 min via temp-file + rename; sync to private HF Hub (Kaggle) or Google Drive (Colab); auto-resume on startup; kill-and-restart produces smooth loss curve. |
| **FR-7** | Baselines & pretraining eval | P0 | Record bigram baseline loss before transformer training; report held-out val loss and perplexity; save qualitative samples at fixed checkpoints. |
| **FR-8** | LoRA / QLoRA fine-tuning | P1 | Fine-tune a 0.5B-class open model on one chosen task with `transformers` + `peft` (4-bit loading if needed for 16 GB T4); pinned dependencies; report trainable param count, training time, peak memory, and task metric change. |
| **FR-9** | Task eval & error analysis | P1 | Fixed test set comparison across base model, fine-tuned model, and optional prompt-only baseline; categorized error analysis of >= 20 failure cases. |
| **FR-10** | Ablations & KV cache | P2 | At least one controlled ablation (single variable changed, rest fixed) with val loss comparison; hand-written KV-cache generation with tokens/sec benchmark (with vs. without cache). |
| **FR-11** | Quantization & serving | P3 | Quantize fine-tuned model and compare accuracy, speed, and memory vs. full precision; optional minimal streaming endpoint (no UI). |

## 8. Data, tokenization, and baselines

- **Corpus selection:** Chosen by **6 Dec 2026** from TinyStories subset, small Wikipedia subset, or small Hindi corpus. Must be small enough to tokenize and iterate within ~15 GPU hrs/week and < 2-hour preferred run windows.
- **CPU fallback corpus:** A small corpus (e.g., TinyShakespeare) paired with `config_cpu.yaml` (1–3M parameter model) for local verification and GPU-outage continuity.
- **Splits:** Deterministic train/validation split using fixed random seeds so the bigram baseline, from-scratch GPT, and any P2 ablations evaluate on the identical held-out validation split.
- **Bigram baseline:** Computed directly on the tokenized train/val splits before transformer training, establishing the minimum bar for validation loss and perplexity.

## 9. Compute plan, quotas, and fallbacks

- **Primary compute:** Kaggle free tier (~30 GPU hrs/week at last check, 12-hour session limit; confirm current quota on the Settings page before each week). Use **"Save & Run All"** batch sessions for long runs, because interactive sessions consume quota even when idle.
- **Backup compute:** Google Colab free tier (unpublished, fluctuating limits; treat as opportunistic). Save checkpoints to Google Drive.
- **Weekly budget:** Plan to use **<= 15 GPU hours/week**, leaving margin for failed runs and quota variation.
- **Fallback ladder (if no free GPU is available):**
  1. Run `config_cpu.yaml` (1–3M parameter model on a small corpus such as TinyShakespeare) locally on CPU.
  2. Switch between Kaggle and Colab, or evaluate other free tiers (e.g., SageMaker Studio Lab, Lightning AI credits—verify current terms first).
  3. Reduce model size, context length, or dataset size before waiting on a long run.
  4. Rent an hourly GPU only as a last resort for a specific blocked run.

## 10. Configuration, checkpointing, and logging schemas

### 10.1 Configuration files

Three declarative YAML presets live under `configs/`:
- `configs/gpt_small.yaml` — primary 10–30M parameter pretraining config.
- `configs/config_cpu.yaml` — 1–3M parameter CPU-only fallback config.
- `configs/lora.yaml` — 0.5B-class LoRA/QLoRA fine-tuning config.

```yaml
# Conceptual schema for pretraining configs (gpt_small.yaml / config_cpu.yaml)
seed: int
model:
  vocab_size: int
  n_layers: int
  n_heads: int
  d_model: int
  context_length: int
  dropout: float
  tie_weights: bool
training:
  batch_size: int
  max_steps: int
  learning_rate: float
  warmup_steps: int
  weight_decay: float
  grad_clip: float
  fp16: bool            # false on CPU, true on T4
  eval_interval: int
  checkpoint_interval_minutes: int  # 10-15 min
```

### 10.2 Checkpoint payload schema

Every checkpoint saved by `checkpoint.py` must be written atomically (`<path>.tmp` -> `os.replace`) and contain:

```text
Checkpoint {
  step: int
  config: dict
  model_state_dict: TensorDict
  optimizer_state_dict: dict
  scaler_state_dict: dict | null
  rng_state: {
    python: object,
    numpy: object,
    torch_cpu: Tensor,
    torch_cuda: list[Tensor] | null
  }
}
```

### 10.3 Training log schema

Every run emits structured metrics (to W&B or CSV) sufficient to regenerate loss curves offline:

```text
step, split, train_loss, val_loss, learning_rate, tokens_per_sec, grad_norm, elapsed_sec
```

## 11. Typed interfaces and testing seams

Public functions must carry Python type hints. Testing targets external behavior at the module seams below (all runnable on CPU in CI):

1. **Tokenizer seam (`src/tokenizer/bpe.py`):**
   - `train(corpus_iter, vocab_size: int) -> Tokenizer`
   - `encode(text: str) -> list[int]`
   - `decode(ids: list[int]) -> str`
   - *Test invariant:* `decode(encode(x)) == x` across ASCII, Unicode/whitespace, and edge-case strings.
2. **Model / Attention seam (`src/model/attention.py`, `src/model/gpt.py`):**
   - `CausalSelfAttention.forward(x: Tensor) -> Tensor`
   - `GPT.forward(idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]`
   - *Test invariants:* Causal mask prevents future-token leakage (modifying token `t+k` does not alter logits at position `<= t`), output shapes match `(B, T, vocab_size)`, and `overfit_one_batch` drives loss near zero.
3. **Checkpoint / Data seam (`src/train/checkpoint.py`, `src/train/data.py`):**
   - `save_checkpoint(path: Path, state: dict) -> None` (atomic temp-file + rename)
   - `load_checkpoint(path: Path) -> dict`
   - *Test invariants:* Save/load round-trip restores weights, optimizer, scaler, step, and RNG states identically; interrupted/partial temp files never corrupt the existing checkpoint; step-based seeded data loader yields identical batches before and after resume.

## 12. Evaluation and acceptance metrics

Targets marked **TBD** are calibrated after the bigram / base-model baselines exist so they are not guessed in advance.

| # | Criterion | Target | Priority |
|---:|---|---|---|
| 1 | From-scratch GPT overfits one tiny batch | Loss near zero | P0 |
| 2 | Transformer validation loss vs. bigram baseline | Clearly lower (margin TBD after baseline) | P0 |
| 3 | Resume test | Killed and restarted run continues with no visible loss spike | P0 |
| 4 | Generated text from pretrained model | Locally coherent samples saved in repo | P0 |
| 5 | LoRA fine-tune effect | Measurable improvement on held-out task set over base model (size TBD) | P1 |
| 6 | Error analysis | At least 20 categorized failure cases | P1 |
| 7 | Reproducibility | Fresh clone + README commands reproduces reported tables | P0 |
| 8 | Portfolio readiness | README with architecture diagram, results table, loss curves, and short blog post | P0 |

## 13. Non-functional requirements

| ID | Requirement | Acceptance criteria |
|---|---|---|
| **NFR-1** | Reproducibility | Fixed seeds, pinned dependencies in `requirements.txt`, committed YAML configs, and a README section listing exact commands to reproduce every reported number. |
| **NFR-2** | Resumability | No run longer than the cloud session limit without a working auto-resume path; preferred single-run length < 2 hours; runs > 6–8 hours must be scoped down. |
| **NFR-3** | Compute budget | Stay within ~15 GPU hours/week on average, preserving margin for failed runs and quota variation. |
| **NFR-4** | Code quality & CI | Type hints on public functions; CPU unit test suite (tokenizer round-trip, attention mask correctness, checkpoint save/load) running via GitHub Actions CI. |
| **NFR-5** | Observability | Every training run produces a log file and a loss curve that can be regenerated directly from logs. |

## 14. Acceptance tests

- **Tokenizer round-trip:** `decode(encode(x)) == x` passes on CPU for representative and edge-case inputs.
- **Causal mask invariance:** Changing any token at index `j > i` produces zero difference in attention/logits at index `<= i`.
- **Overfit-one-batch sanity:** Training on a single small batch drives loss near zero.
- **Atomic checkpoint & resume:** Killing a training run mid-way and restarting auto-resumes from the latest checkpoint, continues the step-based data loader without repeating/skipping batches, and shows no visible loss spike on the curve.
- **Baseline superiority:** Pretrained GPT achieves clearly lower held-out validation loss and perplexity than the bigram baseline.
- **LoRA comparison & error analysis (P1):** Fixed test-set evaluation compares base vs. fine-tuned (and optional prompt-only baseline) with trainable params, training time, peak memory, and >= 20 categorized failure cases.
- **Clean-clone reproducibility:** Following the README commands on a fresh clone reproduces the reported metrics/tables.

## 15. Milestones and timeline

### 15.1 Project milestones (5–28 December 2026)

| Dates | Milestone | Exit criteria |
|---|---|---|
| 5–11 Dec | Foundations and first GPU run | Environment verified, tokenizer, GPT, training loop, checkpoint/resume proven, one 1–2 hour Kaggle run |
| 12–14 Dec | Milestone 1 (`v0.1`) | Loss curve, samples, one ablation, README, public repo tagged `v0.1` |
| 15–19 Dec | Away | No project work planned |
| 20–23 Dec | Fine-tuning | Task and dataset fixed, LoRA run complete, first before/after numbers |
| 24–26 Dec | Evaluation and depth | Error analysis, ablations, KV cache |
| 27–28 Dec | Wrap-up | Final README, results report, blog post draft, buffer for slippage |

### 15.2 Week 1 daily schedule

| Day | Planned tasks |
|---|---|
| 5 Dec | Check for NVIDIA GPU, verify Kaggle account for GPU use, create GitHub repo and Hugging Face token, run GPU smoke test |
| 6 Dec | Data pipeline, tokenizer, bigram baseline (resolve corpus, tokenizer, and logging open decisions) |
| 7 Dec | Single-head causal self-attention |
| 8 Dec | Full GPT, parameter count, overfit-one-batch test |
| 9 Dec | Training loop: AdamW, schedule, clipping, eval, logging, fp16 |
| 10 Dec | Checkpoint and resume, short GPU run, kill-and-resume test |
| 11 Dec | Real 1–2 hour run, loss curve and samples |

## 16. Repository layout

The layout below defines the target project structure:

```text
quark/
├── README.md                  # results, architecture diagram, reproduce steps
├── requirements.txt           # pinned versions
├── configs/
│   ├── gpt_small.yaml
│   ├── config_cpu.yaml
│   └── lora.yaml
├── src/
│   ├── tokenizer/
│   │   └── bpe.py
│   ├── model/
│   │   ├── attention.py
│   │   └── gpt.py
│   ├── train/
│   │   ├── train.py
│   │   ├── checkpoint.py
│   │   └── data.py
│   ├── eval/
│   │   ├── perplexity.py
│   │   ├── task_eval.py
│   │   └── error_analysis.py
│   └── finetune/
│       └── lora_train.py
├── tests/                     # tokenizer, mask, checkpoint tests (CPU)
├── notebooks/
│   └── kaggle_train.ipynb
├── reports/                   # loss curves, results tables, blog draft
└── .github/workflows/         # CI running CPU tests
```

## 17. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Free GPU quota exhausted or unavailable | Medium | High | Budget ~15 GPU hrs/week, maintain `config_cpu.yaml` fallback, switch platforms (Kaggle/Colab/others) |
| Session disconnect loses progress | High | Medium | Atomic checkpoints every 10–15 min, private HF Hub / Google Drive backup, auto-resume |
| Model does not converge | Medium | High | Overfit-one-batch test first, small LR sweeps, compare against bigram baseline |
| Library version conflicts (`transformers`, `peft`, `bitsandbytes`) | Medium | Medium | Pin versions in `requirements.txt`, keep a known-good notebook, test setup early |
| Time lost to LeetCode and other commitments | Medium | Medium | Fixed 3–4 hr daily project block, cut scope from P3 upward |
| Away period (15–19 Dec) causes lost momentum | Medium | Low | Finish Milestone 1 (`v0.1`) before leaving, write a "next steps" note in the repo |
| Scope creep (adding RAG, UI, bigger models) | Medium | High | Out-of-scope rules in Section 4.2 are binding |

## 18. Deliverables and definition of done

### 18.1 Deliverables

1. Public GitHub repository matching the structure in Section 16.
2. Trained from-scratch checkpoint and (if P1 is reached) a LoRA adapter, each with a Hugging Face model card.
3. Results report: loss curves, bigram baseline comparison, fine-tune before/after table, and >= 20 categorized error cases.
4. Short blog post covering what was built, what failed, and what was learned.
5. At least one upstream open-source PR (docs, test, or bug fix) in a library used during the project.

### 18.2 Definition of done

The project is done when all **P0** criteria in Section 12 are met and the README allows a stranger to reproduce the main results from a fresh clone. **P1–P3** items are scored as bonus depth and must be listed in the README either as completed or explicitly marked as not attempted.

## 19. Change log

| Date | Version | Change |
|---|---|---|
| 5 Dec 2026 | Draft v1 | Initial project draft in `notes.md` |
| 5 Dec 2026 | Final v1.0 | Expanded into full PRD in `PRD.md` matching `example-prd.md` depth and `to-spec` synthesis (user stories, schemas, typed seams, acceptance tests, decision gates, milestones, and DoD) |
| 20 Dec 2026 | v0.1 | Locked Open Decision #4 (Theme): Generic English for `v0.1` pretraining using TinyStories; Indian-language adaptation deferred to P1 |
| 20 Dec 2026 | T-10 | Locked Open Decisions #5 (`Qwen/Qwen2.5-0.5B` base model, Apache 2.0, 4-bit QLoRA default / FP16 fallback) and #6 (Hindi–English translation on `cfilt/iitb-english-hindi`, `CC BY-NC 4.0` non-commercial restriction documented, fixed 5,000/500/500 deterministic splits, BLEU & chrF) |
