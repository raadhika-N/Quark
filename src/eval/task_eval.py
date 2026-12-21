"""Fixed test-set translation evaluation for Quark (T-11 Slice 4)."""

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import sacrebleu
import torch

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


def generate_translation(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 128,
) -> str:
    """Generate a deterministic greedy translation with prompt tokens excluded."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an int >= 1, got {max_new_tokens!r}")

    inputs = tokenizer(prompt, return_tensors="pt")
    model_device = getattr(model, "device", None)
    if model_device is not None:
        inputs = {
            k: v.to(model_device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    input_ids = inputs["input_ids"]
    prompt_len = int(input_ids.shape[1])

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = eos_token_id

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
        )

    # Slice off prompt tokens so the English prompt is never included in the decoded output.
    generated_ids = output_ids[0][prompt_len:]
    if len(generated_ids) == 0:
        return ""
    return str(tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()


def generate_translations(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TranslationExample],
    *,
    max_new_tokens: int = 128,
) -> list[str]:
    """Generate deterministic greedy translations for a sequence of examples."""
    model.eval()
    return [
        generate_translation(model, tokenizer, ex.prompt, max_new_tokens=max_new_tokens)
        for ex in examples
    ]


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
    max_new_tokens: int = 128,
    allow_fp16_fallback: bool = False,
    raw_examples: Iterable[Mapping[str, Any]] | None = None,
    tokenizer: Any = None,
    base_model: Any = None,
    finetuned_model: Any = None,
) -> dict[str, Any]:
    """Evaluate base vs. fine-tuned LoRA adapter on the fixed deterministic test split."""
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

    # Evaluate base model BEFORE attaching LoRA adapter (PeftModel wraps base_model in-place).
    base_predictions = generate_translations(
        base_model,
        tokenizer,
        test_examples,
        max_new_tokens=max_new_tokens,
    )

    if finetuned_model is None:
        finetuned_model = load_lora_adapter_model(base_model, adapter_dir)

    finetuned_predictions = generate_translations(
        finetuned_model,
        tokenizer,
        test_examples,
        max_new_tokens=max_new_tokens,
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
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_eval_outputs(summary, records, summary_path, predictions_path)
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
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max tokens to generate per example")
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
        max_new_tokens=args.max_new_tokens,
        allow_fp16_fallback=args.allow_fp16_fallback,
    )
    print(
        f"Eval complete ({summary['num_examples']} examples) | "
        f"BLEU: {summary['base_bleu']:.2f} -> {summary['finetuned_bleu']:.2f} ({summary['bleu_improvement']:+.2f}) | "
        f"chrF: {summary['base_chrf']:.2f} -> {summary['finetuned_chrf']:.2f} ({summary['chrf_improvement']:+.2f})"
    )


if __name__ == "__main__":
    main()
