"""Fixed test-set translation evaluation for Quark (T-11 Slice 4)."""

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import sacrebleu
import torch
from tqdm import tqdm

from src.finetune.config import LoraFineTuneConfig, load_lora_config
from src.finetune.data import TranslationExample, prepare_translation_splits
from src.finetune.lora_train import _load_base_model_and_tokenizer
from src.finetune.smoke_test import is_bitsandbytes_available, resolve_precision_mode


@dataclass(frozen=True)
class TranslationMetrics:
    """Corpus-level sacrebleu BLEU and chrF evaluation metrics."""

    bleu: float
    chrf: float
    bleu_signature: str
    chrf_signature: str
    sacrebleu_version: str
    num_examples: int


def load_base_model_and_tokenizer(
    config: LoraFineTuneConfig,
    *,
    allow_fp16_fallback: bool = False,
) -> tuple[Any, Any]:
    """Load base model and tokenizer in eval mode using T-10 precision resolution."""
    precision_mode = resolve_precision_mode(
        configured_mode=config.model.quantization_mode,
        bnb_available=is_bitsandbytes_available(),
        allow_fp16_fallback=allow_fp16_fallback,
    )
    model, tokenizer = _load_base_model_and_tokenizer(config, precision_mode)
    model.eval()
    return model, tokenizer


def load_lora_adapter_model(base_model: Any, adapter_dir: str | Path) -> Any:
    """Attach a saved LoRA adapter to a base model and switch to eval mode."""
    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in adapter directory: {adapter_path}")

    from peft import PeftModel

    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()
    return model


def _build_generation_kwargs(
    *,
    max_new_tokens: int,
    pad_token_id: int | None,
    eos_token_id: int | None,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
) -> dict[str, Any]:
    """Validate and build deterministic greedy generation kwargs."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an int >= 1, got {max_new_tokens!r}")
    if repetition_penalty is not None:
        if (
            isinstance(repetition_penalty, bool)
            or not isinstance(repetition_penalty, (int, float))
            or not math.isfinite(repetition_penalty)
            or repetition_penalty < 1.0
        ):
            raise ValueError(
                f"repetition_penalty must be a finite float >= 1.0, got {repetition_penalty!r}"
            )
    if no_repeat_ngram_size is not None:
        if (
            isinstance(no_repeat_ngram_size, bool)
            or not isinstance(no_repeat_ngram_size, int)
            or no_repeat_ngram_size < 1
        ):
            raise ValueError(
                f"no_repeat_ngram_size must be an int >= 1, got {no_repeat_ngram_size!r}"
            )

    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
    }
    if repetition_penalty is not None:
        kwargs["repetition_penalty"] = float(repetition_penalty)
    if no_repeat_ngram_size is not None:
        kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
    return kwargs


def generate_translation(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
) -> str:
    """Generate a deterministic greedy translation with prompt tokens excluded."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = eos_token_id

    gen_kwargs = _build_generation_kwargs(
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )

    inputs = tokenizer(prompt, return_tensors="pt")
    model_device = getattr(model, "device", None)
    if model_device is not None:
        inputs = {
            k: v.to(model_device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    input_ids = inputs["input_ids"]
    prompt_len = int(input_ids.shape[1])

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    # Slice off prompt tokens so the English prompt is never included in the decoded output.
    generated_ids = output_ids[0][prompt_len:]
    if len(generated_ids) == 0:
        return ""
    return str(tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()


def _load_prediction_checkpoint(
    checkpoint_path: Path,
    num_examples: int,
) -> dict[str, dict[int, str]]:
    """Load valid per-stage predictions from a JSONL checkpoint, ignoring corrupt lines."""
    stages: dict[str, dict[int, str]] = {}
    if not checkpoint_path.is_file():
        return stages

    with checkpoint_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue

            stage = record.get("stage")
            example_id = record.get("example_id")
            prediction = record.get("prediction")

            if not isinstance(stage, str) or not stage.strip():
                continue
            if isinstance(example_id, bool) or not isinstance(example_id, int):
                continue
            if example_id < 0 or example_id >= num_examples:
                continue
            if not isinstance(prediction, str):
                continue

            stages.setdefault(stage, {})[example_id] = prediction

    return stages


def _save_prediction_checkpoint(
    checkpoint_path: Path,
    stage_predictions: Mapping[str, Mapping[int, str]],
) -> None:
    """Atomically persist all stage predictions to a JSONL checkpoint file."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=checkpoint_path.parent,
            prefix=f".{checkpoint_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            for stage in sorted(stage_predictions):
                preds_by_id = stage_predictions[stage]
                for example_id in sorted(preds_by_id):
                    record = {
                        "stage": stage,
                        "example_id": example_id,
                        "prediction": preds_by_id[example_id],
                    }
                    tmp_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, checkpoint_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _generate_batch_translations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
) -> list[str]:
    """Tokenize a batch with left-padding and decode only newly generated tokens."""
    for prompt in prompts:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Each prompt must be a non-empty string")

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = eos_token_id

    gen_kwargs = _build_generation_kwargs(
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )

    has_padding_side = hasattr(tokenizer, "padding_side")
    orig_padding_side = getattr(tokenizer, "padding_side", None)
    has_pad_token_id = hasattr(tokenizer, "pad_token_id")
    orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)

    try:
        if has_padding_side:
            tokenizer.padding_side = "left"
        if has_pad_token_id and orig_pad_token_id is None and pad_token_id is not None:
            tokenizer.pad_token_id = pad_token_id
        inputs = tokenizer(list(prompts), return_tensors="pt", padding=True)
    finally:
        if has_padding_side:
            tokenizer.padding_side = orig_padding_side
        if has_pad_token_id and orig_pad_token_id is None:
            tokenizer.pad_token_id = orig_pad_token_id

    model_device = getattr(model, "device", None)
    if model_device is not None:
        inputs = {
            k: v.to(model_device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    padded_prompt_len = int(inputs["input_ids"].shape[1])

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    predictions: list[str] = []
    for row_idx in range(len(prompts)):
        generated_ids = output_ids[row_idx][padded_prompt_len:]
        if len(generated_ids) == 0:
            predictions.append("")
        else:
            predictions.append(str(tokenizer.decode(generated_ids, skip_special_tokens=True)).strip())
    return predictions


def generate_translations(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TranslationExample],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 128,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
    desc: str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_stage: str = "default",
) -> list[str]:
    """Generate deterministic greedy translations in batches with optional resumable checkpointing."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
    _build_generation_kwargs(
        max_new_tokens=max_new_tokens,
        pad_token_id=None,
        eos_token_id=None,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )

    if not examples:
        return []

    model.eval()
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    all_checkpoints = (
        _load_prediction_checkpoint(ckpt_file, len(examples))
        if ckpt_file is not None
        else {}
    )
    completed: dict[int, str] = dict(all_checkpoints.get(checkpoint_stage, {}))
    pending_indices = [idx for idx in range(len(examples)) if idx not in completed]

    with tqdm(
        total=len(examples),
        initial=len(completed),
        desc=desc or f"Evaluating ({checkpoint_stage})",
        unit="ex",
    ) as pbar:
        for start in range(0, len(pending_indices), batch_size):
            batch_indices = pending_indices[start : start + batch_size]
            batch_prompts = [examples[idx].prompt for idx in batch_indices]
            batch_preds = _generate_batch_translations(
                model,
                tokenizer,
                batch_prompts,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            for idx, pred in zip(batch_indices, batch_preds):
                completed[idx] = pred
            if ckpt_file is not None:
                all_checkpoints[checkpoint_stage] = completed
                _save_prediction_checkpoint(ckpt_file, all_checkpoints)
            pbar.update(len(batch_indices))

    return [completed[idx] for idx in range(len(examples))]


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        return str(value).strip()
    return value.strip()


def compute_translation_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
) -> TranslationMetrics:
    """Compute corpus-level BLEU and chrF using sacrebleu."""
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions and references must have the same length, "
            f"got {len(predictions)} and {len(references)}"
        )
    if len(predictions) == 0:
        raise ValueError("predictions and references must contain at least one example")

    norm_preds = [_normalize_text(p) for p in predictions]
    norm_refs = [_normalize_text(r) for r in references]

    bleu_metric = sacrebleu.metrics.BLEU()
    chrf_metric = sacrebleu.metrics.CHRF()

    bleu_score = float(bleu_metric.corpus_score(norm_preds, [norm_refs]).score)
    chrf_score = float(chrf_metric.corpus_score(norm_preds, [norm_refs]).score)

    return TranslationMetrics(
        bleu=round(bleu_score, 4),
        chrf=round(chrf_score, 4),
        bleu_signature=str(bleu_metric.get_signature()),
        chrf_signature=str(chrf_metric.get_signature()),
        sacrebleu_version=str(sacrebleu.__version__),
        num_examples=len(norm_preds),
    )


def compare_translation_models(
    examples: Sequence[TranslationExample],
    base_predictions: Sequence[str],
    finetuned_predictions: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare base vs. fine-tuned predictions on identical examples and align records."""
    n = len(examples)
    if n == 0:
        raise ValueError("examples must contain at least one TranslationExample")
    if len(base_predictions) != n or len(finetuned_predictions) != n:
        raise ValueError(
            f"Length mismatch: examples={n}, base_predictions={len(base_predictions)}, "
            f"finetuned_predictions={len(finetuned_predictions)}"
        )

    references = [ex.target for ex in examples]
    base_metrics = compute_translation_metrics(base_predictions, references)
    ft_metrics = compute_translation_metrics(finetuned_predictions, references)

    summary: dict[str, Any] = {
        "num_examples": n,
        "base_bleu": base_metrics.bleu,
        "finetuned_bleu": ft_metrics.bleu,
        "bleu_improvement": round(ft_metrics.bleu - base_metrics.bleu, 4),
        "base_chrf": base_metrics.chrf,
        "finetuned_chrf": ft_metrics.chrf,
        "chrf_improvement": round(ft_metrics.chrf - base_metrics.chrf, 4),
        "sacrebleu_version": ft_metrics.sacrebleu_version,
        "bleu_signature": ft_metrics.bleu_signature,
        "chrf_signature": ft_metrics.chrf_signature,
    }

    records: list[dict[str, Any]] = [
        {
            "example_id": idx,
            "source": ex.source,
            "reference": ex.target,
            "base_prediction": _normalize_text(base_pred),
            "finetuned_prediction": _normalize_text(ft_pred),
        }
        for idx, (ex, base_pred, ft_pred) in enumerate(
            zip(examples, base_predictions, finetuned_predictions)
        )
    ]
    return summary, records


def save_eval_outputs(
    summary: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    summary_path: str | Path,
    predictions_path: str | Path,
) -> tuple[Path, Path]:
    """Write evaluation summary JSON and per-example predictions JSON/JSONL."""
    out_summary = Path(summary_path)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w", encoding="utf-8") as f:
        json.dump(dict(summary), f, indent=2, ensure_ascii=False)

    out_preds = Path(predictions_path)
    out_preds.parent.mkdir(parents=True, exist_ok=True)
    if out_preds.suffix == ".jsonl":
        with out_preds.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(dict(rec), ensure_ascii=False) + "\n")
    else:
        with out_preds.open("w", encoding="utf-8") as f:
            json.dump([dict(rec) for rec in records], f, indent=2, ensure_ascii=False)

    return out_summary, out_preds


def run_task_eval(
    config_path: str | Path = "configs/lora.yaml",
    adapter_dir: str | Path = "ckpt/lora_qwen25_05b",
    summary_path: str | Path = "reports/task_eval_summary.json",
    predictions_path: str | Path = "reports/task_eval_predictions.jsonl",
    *,
    batch_size: int = 8,
    max_new_tokens: int = 128,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
    checkpoint_path: str | Path | None = None,
    allow_fp16_fallback: bool = False,
    raw_examples: Iterable[Mapping[str, Any]] | None = None,
    tokenizer: Any = None,
    base_model: Any = None,
    finetuned_model: Any = None,
) -> dict[str, Any]:
    """Evaluate base vs. fine-tuned LoRA adapter on the fixed deterministic test split."""
    _build_generation_kwargs(
        max_new_tokens=max_new_tokens,
        pad_token_id=None,
        eos_token_id=None,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
    cfg = load_lora_config(config_path)
    precision_mode = resolve_precision_mode(
        configured_mode=cfg.model.quantization_mode,
        bnb_available=is_bitsandbytes_available(),
        allow_fp16_fallback=allow_fp16_fallback,
    )

    if raw_examples is None:
        from datasets import load_dataset

        dataset = load_dataset(cfg.data.dataset_id, revision=cfg.data.dataset_revision)
        raw_examples = dataset["train"]

    splits = prepare_translation_splits(raw_examples, cfg, seed=cfg.seed)
    test_examples = splits.test

    if base_model is None or tokenizer is None:
        loaded_model, loaded_tokenizer = load_base_model_and_tokenizer(
            cfg,
            allow_fp16_fallback=allow_fp16_fallback,
        )
        if base_model is None:
            base_model = loaded_model
        if tokenizer is None:
            tokenizer = loaded_tokenizer

    internal_checkpoint = checkpoint_path is None
    active_checkpoint = (
        Path(predictions_path).with_suffix(".checkpoint.jsonl")
        if checkpoint_path is None
        else Path(checkpoint_path)
    )

    # Evaluate base model BEFORE attaching LoRA adapter (PeftModel wraps base_model in-place).
    base_predictions = generate_translations(
        base_model,
        tokenizer,
        test_examples,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        desc="Evaluating base model",
        checkpoint_path=active_checkpoint,
        checkpoint_stage="base",
    )

    if finetuned_model is None:
        finetuned_model = load_lora_adapter_model(base_model, adapter_dir)

    finetuned_predictions = generate_translations(
        finetuned_model,
        tokenizer,
        test_examples,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        desc="Evaluating fine-tuned model",
        checkpoint_path=active_checkpoint,
        checkpoint_stage="finetuned",
    )

    comparison, records = compare_translation_models(
        test_examples,
        base_predictions,
        finetuned_predictions,
    )

    summary: dict[str, Any] = {
        **comparison,
        "base_model_id": cfg.model.base_model_id,
        "adapter_dir": str(adapter_dir),
        "dataset_id": cfg.data.dataset_id,
        "dataset_revision": cfg.data.dataset_revision,
        "seed": cfg.seed,
        "precision_mode": precision_mode,
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_eval_outputs(summary, records, summary_path, predictions_path)
    if internal_checkpoint and active_checkpoint.is_file():
        active_checkpoint.unlink()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Quark T-11 fixed test-set translation evaluation")
    parser.add_argument("--config", type=str, default="configs/lora.yaml", help="Path to LoRA YAML config")
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="ckpt/lora_qwen25_05b",
        help="Path to saved LoRA adapter directory",
    )
    parser.add_argument(
        "--summary-path",
        type=str,
        default="reports/task_eval_summary.json",
        help="Path to write aggregate evaluation summary JSON",
    )
    parser.add_argument(
        "--predictions-path",
        type=str,
        default="reports/task_eval_predictions.jsonl",
        help="Path to write per-example predictions JSONL/JSON",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for greedy generation")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max tokens to generate per example")
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Optional repetition penalty (>= 1.0) for greedy generation",
    )
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=None,
        help="Optional n-gram size (>= 1) to block exact repeats during generation",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Optional resumable JSONL checkpoint path (preserved on completion when specified)",
    )
    parser.add_argument(
        "--allow-fp16-fallback",
        action="store_true",
        help="Explicitly allow FP16 fallback if 4-bit bitsandbytes is unavailable",
    )
    args = parser.parse_args()
    summary = run_task_eval(
        config_path=args.config,
        adapter_dir=args.adapter_dir,
        summary_path=args.summary_path,
        predictions_path=args.predictions_path,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        checkpoint_path=args.checkpoint_path,
        allow_fp16_fallback=args.allow_fp16_fallback,
    )
    print(
        f"Eval complete ({summary['num_examples']} examples) | "
        f"BLEU: {summary['base_bleu']:.2f} -> {summary['finetuned_bleu']:.2f} ({summary['bleu_improvement']:+.2f}) | "
        f"chrF: {summary['base_chrf']:.2f} -> {summary['finetuned_chrf']:.2f} ({summary['chrf_improvement']:+.2f})"
    )


if __name__ == "__main__":
    main()
