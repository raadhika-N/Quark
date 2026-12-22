# Quark — Development Tickets

**Source of Truth:** `PRD.md` (v1.0)  
**Target Completion:** 28 December 2026  
**Capacity:** Solo developer, ~3–4 hours/working day (~19 working days, excluding 15–19 Dec away window)  
**Methodology:** Vertical slices (`AFK` = autonomous/CPU-testable, `HITL` = human-in-the-loop decisions, GPU runs, or writing)

---

## Schedule & Capacity Overview

- **P0 (T-01 to T-09):** 5–14 Dec 2026 (10 working days → Milestone `v0.1` before away period)
- **Away Window:** 15–19 Dec 2026 (no project work planned)
- **P1 (T-10 to T-12):** 20–23 Dec 2026 (4 working days)
- **P2 & Wrap-Up (T-13 to T-15):** 24–28 Dec 2026 (5 working days, including buffer)
- **Cut Rule:** If time runs short, cut strictly from bottom up (`P2 → P1`). P0 alone is a complete, credible project.

---

## Dependency Graph (Implementation Order)

```text
T-01 ─┬─► T-02 ──► T-03 ─┐
      │                  ├─► T-05 ──► T-06 ──► T-07 ──► T-08 ─┬─► T-09 ──► T-10 ──► T-11 ──► T-12 ─┐
      └─► T-04 ──────────┘                      │             └─► T-13                             ├─► T-15
                                                └───────────────► T-14 ────────────────────────────┘
```

---

## P0 — Must Ship (Target: 5–14 Dec 2026)

### T-01 `[HITL]` Project Bootstrap, Cloud GPU Check & Decision Gate 1
- **Target:** 5–6 Dec (~3 hrs)
- **Blocked by:** None
- **Blocks:** T-02, T-04
- **Status:** DONE
- **Description:** Resolve Open Decisions #1–#3 (pretraining corpus, tokenizer approach, logging tool). Scaffold the repository layout (`src/`, `configs/`, `tests/`, `notebooks/`, `reports/`, `.github/workflows/`), pin base dependencies in `requirements.txt`, add YAML config stubs (`configs/config_cpu.yaml`, `configs/gpt_small.yaml`), verify Kaggle T4 GPU + Hugging Face token, and set up GitHub Actions CI running `pytest` on CPU.
- **Acceptance Criteria:**
  - [x] Open Decisions #1–#3 recorded in repo config/notes (`PRD.md` Section 5).
  - [x] Kaggle GPU smoke test passes (`2 × Tesla T4`); HF token verified (`HF_TOKEN` via Kaggle Secrets).
  - [x] GitHub Actions CI runs and passes a smoke CPU test (run `47821733087` on `cd49710`, `success`).
- **Expected Outcome:** Working dev/CI/cloud environment ready for vertical-slice implementation.

---

### T-02 `[AFK]` BPE Tokenizer & Round-Trip Verification
- **Target:** 6 Dec (~3–4 hrs)
- **Blocked by:** T-01
- **Blocks:** T-03
- **Description:** Implement `src/tokenizer/bpe.py` with typed interfaces `train(corpus_iter, vocab_size: int) -> Tokenizer`, `encode(text: str) -> list[int]`, and `decode(ids: list[int]) -> str` (using the approach chosen in T-01). Add deterministic train/val tokenization script and report vocab size + sequence-length impact.
- **Acceptance Criteria:**
  - `tests/test_tokenizer.py` passes on CPU (`decode(encode(x)) == x` across ASCII, Unicode, whitespace, and edge cases).
  - Deterministic train/val token splits generated for both the chosen corpus and CPU fallback corpus.
- **Expected Outcome:** Lossless, tested BPE tokenizer and tokenized splits ready for data loading.

---

### T-03 `[AFK]` Deterministic Data Loader & Bigram Baseline
- **Target:** 6–7 Dec (~3 hrs)
- **Blocked by:** T-02
- **Blocks:** T-05
- **Description:** Implement `src/train/data.py` with a step-based, seeded data loader that consumes tokenized train/val splits deterministically. Implement and run the bigram baseline on the identical train/val split to record baseline validation loss and perplexity.
- **Acceptance Criteria:**
  - CPU tests verify identical batch sequences across seed resets and step offsets.
  - Bigram baseline validation loss and perplexity recorded in `reports/`.
- **Expected Outcome:** Deterministic data pipeline and an honest baseline floor before training the transformer.

---

### T-04 `[AFK]` From-Scratch GPT Model & Causal Mask Verification
- **Target:** 7–8 Dec (~4 hrs)
- **Blocked by:** T-01
- **Blocks:** T-05, T-14
- **Description:** Implement `src/model/attention.py` (`CausalSelfAttention.forward`) and `src/model/gpt.py` (`GPT.forward` with token + positional embeddings, causal multi-head self-attention, MLP, residual connections, LayerNorm, optional weight tying, and startup parameter-count printout) driven by YAML config.
- **Acceptance Criteria:**
  - `tests/test_model.py` passes on CPU: output shape `(B, T, vocab_size)`, causal mask invariance (modifying token `t+k` causes zero logit diff at `<= t`), and parameter count matches 10–30M (`gpt_small.yaml`) / 1–3M (`config_cpu.yaml`).
- **Expected Outcome:** Verified, config-driven decoder-only transformer from scratch.

---

### T-05 `[AFK]` Overfit-One-Batch Sanity Gate & Core Training Loop
- **Target:** 8–9 Dec (~4 hrs)
- **Blocked by:** T-03, T-04
- **Blocks:** T-06
- **Description:** Implement `src/train/train.py` with AdamW, warmup + cosine LR schedule, gradient clipping, fp16 mixed precision with `GradScaler` (disabled on CPU), periodic held-out evaluation, structured metric logging (`step, split, train_loss, val_loss, learning_rate, tokens_per_sec, grad_norm, elapsed_sec`), and `--overfit-one-batch` sanity mode.
- **Acceptance Criteria:**
  - Overfit-one-batch test on `config_cpu.yaml` drives loss near zero.
  - Structured metrics logged cleanly to W&B or CSV.
- **Expected Outcome:** Verified training loop passing the mandatory pre-run sanity gate.

---

### T-06 `[AFK]` Atomic Checkpointing, Auto-Resume & Hub/Drive Sync
- **Target:** 9–10 Dec (~3–4 hrs)
- **Blocked by:** T-05
- **Blocks:** T-07
- **Description:** Implement `src/train/checkpoint.py` (`save_checkpoint`, `load_checkpoint` using `<path>.tmp` → `os.replace`) storing `step`, `config`, `model_state_dict`, `optimizer_state_dict`, `scaler_state_dict`, and `rng_state` (python, numpy, torch_cpu, torch_cuda). Wire 10–15 min periodic saves, startup auto-resume, and private HF Hub / Google Drive sync into `train.py`.
- **Acceptance Criteria:**
  - `tests/test_checkpoint.py` passes on CPU: exact state round-trip, partial `.tmp` file never corrupts existing checkpoint, and resumed data loader yields identical batches from `step = S + 1`.
- **Expected Outcome:** Crash-safe, auto-resuming training loop.

---

### T-07 `[AFK]` Perplexity Evaluation & Temperature/Top-k Sampling
- **Target:** 10 Dec (~3 hrs)
- **Blocked by:** T-06
- **Blocks:** T-08, T-14
- **Description:** Implement `src/eval/perplexity.py` for held-out validation loss and perplexity, plus a text sampling script supporting temperature and top-k decoding from checkpoints and saving qualitative samples to `reports/`.
- **Acceptance Criteria:**
  - CPU smoke test on a `config_cpu.yaml` checkpoint computes finite val loss/perplexity and generates non-empty text samples.
- **Expected Outcome:** End-to-end evaluation and text generation tooling for checkpoints.

---

### T-08 `[HITL]` Kaggle GPU Pretraining Run & Kill-and-Resume Verification
- **Target:** 10–11 Dec (~4 hrs + 1–2 hr batch run)
- **Blocked by:** T-07
- **Blocks:** T-09, T-13
- **Description:** Wire `notebooks/kaggle_train.ipynb` with `configs/gpt_small.yaml`. Run a short kill-and-restart test on Kaggle T4 to verify smooth loss continuation, then execute a 1–2 hour pretraining run (`<= 15 GPU hrs/week` budget). Generate loss curve, qualitative checkpoint samples, and bigram vs. GPT comparison.
- **Acceptance Criteria:**
  - Kill-and-resume test shows no visible loss spike.
  - Pretrained GPT achieves clearly lower held-out val loss and perplexity than the bigram baseline.
  - Loss curve and checkpoint samples saved in `reports/`.
- **Expected Outcome:** First real pretrained 10–30M GPT model with reproducible artifacts.

---

### T-09 `[HITL]` Milestone 1 (`v0.1`) Portfolio Packaging & Clean-Clone Check
- **Target:** 12–14 Dec (~3–4 hrs)
- **Blocked by:** T-08
- **Blocks:** T-10, T-15
- **Description:** Resolve Open Decision #4 (Theme, by 12 Dec). Author `README.md` with architecture diagram, bigram vs. GPT results table, loss curves, and exact reproduction commands. Verify fresh-clone CPU/eval reproducibility and green CI; tag `v0.1` and add a "next steps" note before the 15–19 Dec away window.
- **Acceptance Criteria:**
  - Fresh clone + README commands reproduce reported CPU/eval steps.
  - Repo tagged `v0.1` with CI passing.
- **Expected Outcome:** Complete, shippable P0 milestone prior to the away period.

---

## P1 — Should Ship (Target: 20–23 Dec 2026)

### T-10 `[HITL]` Fine-Tuning Decision Gates & Dataset/Config Setup
- **Target:** 19–20 Dec (~3 hrs)
- **Blocked by:** T-09
- **Blocks:** T-11
- **Description:** Resolve Open Decisions #5 (0.5B-class open base model + license check) and #6 (fine-tuning task with fixed measurable test set). Add `configs/lora.yaml`, pin `transformers`/`peft`/`bitsandbytes` in `requirements.txt`, prepare deterministic train/test splits, and run a base-model load smoke test on T4.
- **Acceptance Criteria:**
  - Decisions #5–#6 documented; dependencies pinned; base model loads on 16 GB T4 without OOM.
- **Expected Outcome:** Locked fine-tuning task, test set, and verified T4 environment.

---

### T-11 `[AFK/HITL]` LoRA/QLoRA Fine-Tuning & Task Evaluation
- **Target:** 21–22 Dec (~4 hrs + GPU run)
- **Blocked by:** T-10
- **Blocks:** T-12
- **Status:** DONE
- **Description:** Implement `src/finetune/lora_train.py` (LoRA or 4-bit QLoRA on 16 GB T4, logging trainable params, training time, peak memory) and `src/eval/task_eval.py` (fixed test-set comparison across un-tuned base model, fine-tuned adapter, and optional prompt-only baseline). Run fine-tuning and evaluation on Kaggle/Colab T4.
- **Acceptance Criteria:**
  - [x] Base vs. fine-tuned metrics, trainable parameter count, training time, and peak VRAM recorded in `reports/` (`reports/lora_train_summary.json`, `reports/task_eval_summary.json`, `reports/task_eval_predictions.jsonl`).
  - [x] Measurable improvement over base model on the fixed 500-example test set (`BLEU: 0.1194 -> 0.9103`, `chrF: 6.3877 -> 12.1254`; absolute translation quality remains poor and is analyzed in T-12).
- **Expected Outcome:** Fine-tuned 0.5B LoRA adapter and quantitative before/after comparison.

---

### T-12 `[HITL]` Categorized Error Analysis (>= 20 Failure Cases)
- **Target:** 23 Dec (~3–4 hrs)
- **Blocked by:** T-11
- **Blocks:** T-15
- **Status:** DONE
- **Description:** Implement `src/eval/error_analysis.py` to export failure predictions from `task_eval.py`, then inspect and categorize at least 20 failure cases from the fine-tuned model in `reports/`.
- **Acceptance Criteria:**
  - [x] Report contains >= 20 concrete failure cases grouped by failure category with explanations (`reports/error_analysis.md` with 28 categorized cases across 6 categories; candidates exported to `reports/error_analysis_candidates.json`).
- **Expected Outcome:** Honest qualitative and error-taxonomy analysis of fine-tuning limitations.

---

## P2 — Nice to Have & Final Wrap-Up (Target: 24–28 Dec 2026)

### T-13 `[HITL]` Controlled Pretraining Ablation
- **Target:** 24 Dec (~3–4 hrs)
- **Blocked by:** T-08
- **Blocks:** T-15 (if completed)
- **Description:** Run at least 1 controlled ablation on `gpt_small.yaml` (varying one variable—context length, LR, width, or depth—with all else fixed on the identical validation split) and record comparative validation loss in `reports/`.
- **Acceptance Criteria:**
  - Single-variable ablation run completed within GPU budget with comparative table/plot saved.
- **Expected Outcome:** Empirical insight into how one hyperparameter affects pretraining.

---

### T-14 `[AFK]` Hand-Written KV-Cache Decoding & Speed Benchmark
- **Target:** 25–26 Dec (~4 hrs)
- **Blocked by:** T-04, T-07
- **Blocks:** T-15 (if completed)
- **Description:** Implement hand-written KV-cache generation in `src/model/attention.py` / `src/model/gpt.py` and add a benchmark comparing tokens/sec with vs. without KV cache.
- **Acceptance Criteria:**
  - CPU unit tests verify cached generation logits/tokens match uncached generation.
  - Tokens/sec comparison recorded in `reports/`.
- **Expected Outcome:** Working KV-cache inference optimization with measured speedup.

---

### T-15 `[HITL]` Final Report, HF Model Cards, Blog Post & Upstream OSS PR
- **Target:** 26–28 Dec (~4–6 hrs across 2 sessions)
- **Blocked by:** T-09, T-12 (and T-13, T-14 if completed)
- **Blocks:** None
- **Description:** Finalize `README.md` and `reports/` (loss curves, bigram comparison, LoRA before/after table, >= 20 error cases, P2 results or explicit "not attempted" status per DoD). Publish Hugging Face model cards for the pretrained checkpoint and LoRA adapter, write the short blog post, and submit >= 1 upstream OSS PR (docs, test, or bug fix) in a library used in Quark.
- **Acceptance Criteria:**
  - All P0 DoD items verified; P1/P2 status accurately reflected in `README.md`.
  - HF model cards live, blog post drafted/published, and >= 1 upstream PR opened.
- **Expected Outcome:** Portfolio-complete Quark release by 28 Dec 2026.
