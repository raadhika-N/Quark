"""LoRA / QLoRA fine-tuning utilities and training orchestration for Quark (T-11)."""

import argparse
import gc
import inspect
import json
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.finetune.config import LoraConfig, LoraFineTuneConfig, load_lora_config
from src.finetune.data import TranslationExample, _format_example, prepare_translation_splits
from src.finetune.smoke_test import (
    is_bitsandbytes_available,
    resolve_precision_mode,
    validate_gpu_environment,
)

IGNORE_INDEX = -100


@dataclass(frozen=True)
class ParameterCounts:
    """Summary of trainable vs. total model parameters."""

    trainable_params: int
    total_params: int
    trainable_percent: float


def tokenize_translation_example(
    source: str,
    target: str,
    tokenizer: Any,
    max_seq_length: int,
    *,
    padding: bool = True,
) -> dict[str, list[int]]:
    """Tokenize an English-Hindi pair with prompt and padding masked to -100 in labels."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a non-empty string")
    if isinstance(max_seq_length, bool) or not isinstance(max_seq_length, int) or max_seq_length < 2:
        raise ValueError(f"max_seq_length must be an int >= 2, got {max_seq_length!r}")

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None or isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int):
        raise ValueError("tokenizer must define an integer eos_token_id")

    example = _format_example(source.strip(), target.strip())

    # Tokenize prompt and leading-space target separately so BPE merges across ":"
    # cannot shift the prompt/target boundary where -100 masking ends.
    prompt_ids = list(tokenizer(example.prompt, add_special_tokens=False)["input_ids"])
    target_ids = list(tokenizer(f" {example.target}", add_special_tokens=False)["input_ids"])
    if not target_ids:
        raise ValueError("tokenizer produced empty target_ids for non-empty target")

    # Reserve 1 token for EOS so truncation never drops the stopping signal or
    # leaves labels as all -100 (which produces NaN in CrossEntropyLoss).
    max_target_len = max_seq_length - len(prompt_ids) - 1
    if max_target_len < 1:
        raise ValueError(
            f"Prompt length ({len(prompt_ids)}) leaves no room for target and EOS "
            f"within max_seq_length={max_seq_length}"
        )

    truncated_target_ids = target_ids[:max_target_len]
    target_with_eos = truncated_target_ids + [eos_token_id]

    input_ids = prompt_ids + target_with_eos
    labels = ([IGNORE_INDEX] * len(prompt_ids)) + target_with_eos
    attention_mask = [1] * len(input_ids)

    if padding and len(input_ids) < max_seq_length:
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = eos_token_id
        pad_len = max_seq_length - len(input_ids)
        input_ids.extend([pad_token_id] * pad_len)
        attention_mask.extend([0] * pad_len)
        labels.extend([IGNORE_INDEX] * pad_len)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def build_lora_config(config: LoraConfig | LoraFineTuneConfig) -> Any:
    """Build a PEFT LoraConfig from Quark's validated LoRA configuration."""
    if isinstance(config, LoraFineTuneConfig):
        lora_cfg = config.lora
    elif isinstance(config, LoraConfig):
        lora_cfg = config
    else:
        raise TypeError(
            f"config must be LoraFineTuneConfig or LoraConfig, got {type(config).__name__}"
        )

    from peft import LoraConfig as PeftLoraConfig

    return PeftLoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        target_modules=list(lora_cfg.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )


def count_trainable_parameters(model: Any) -> ParameterCounts:
    """Count trainable and total parameters on a PyTorch/PEFT model."""
    params_fn = getattr(model, "parameters", None)
    if model is None or not callable(params_fn):
        raise ValueError("model must expose a callable parameters() method")

    total_params = 0
    trainable_params = 0
    for param in params_fn():
        numel = int(param.numel())
        total_params += numel
        if param.requires_grad:
            trainable_params += numel

    if total_params == 0:
        raise ValueError("Model has 0 parameters")

    trainable_percent = round((trainable_params / total_params) * 100.0, 4)
    return ParameterCounts(
        trainable_params=trainable_params,
        total_params=total_params,
        trainable_percent=trainable_percent,
    )


def prepare_model_for_lora(
    model: Any,
    config: LoraConfig | LoraFineTuneConfig,
    *,
    is_quantized: bool = False,
) -> Any:
    """Wrap a base model with LoRA adapters (and k-bit prep when quantized)."""
    params_fn = getattr(model, "parameters", None)
    if model is None or not callable(params_fn):
        raise ValueError("model must expose a callable parameters() method")

    peft_config = build_lora_config(config)

    from peft import get_peft_model, prepare_model_for_kbit_training

    if is_quantized:
        model = prepare_model_for_kbit_training(model)

    peft_model = get_peft_model(model, peft_config)
    counts = count_trainable_parameters(peft_model)
    if counts.trainable_params == 0:
        raise RuntimeError(
            "PEFT wrapping produced 0 trainable parameters; verify lora.target_modules "
            "against the base model architecture."
        )
    return peft_model


def tokenize_translation_split(
    examples: Sequence[TranslationExample],
    tokenizer: Any,
    max_seq_length: int,
) -> list[dict[str, list[int]]]:
    """Tokenize a split of TranslationExample items for causal LM fine-tuning."""
    return [
        tokenize_translation_example(
            source=ex.source,
            target=ex.target,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            padding=True,
        )
        for ex in examples
    ]


def compute_warmup_steps(config: LoraFineTuneConfig, train_dataset_size: int) -> int:
    """Compute optimizer warmup steps from warmup_ratio and effective training steps."""
    if (
        isinstance(train_dataset_size, bool)
        or not isinstance(train_dataset_size, int)
        or train_dataset_size < 1
    ):
        raise ValueError(f"train_dataset_size must be a positive int, got {train_dataset_size!r}")

    train_cfg = config.training
    if train_cfg.max_steps > 0:
        total_steps = train_cfg.max_steps
    else:
        effective_batch_size = train_cfg.batch_size * train_cfg.gradient_accumulation_steps
        steps_per_epoch = math.ceil(train_dataset_size / effective_batch_size)
        total_steps = steps_per_epoch * train_cfg.num_epochs

    return math.ceil(total_steps * train_cfg.warmup_ratio)


def build_training_arguments(
    config: LoraFineTuneConfig,
    output_dir: str | Path,
    precision_mode: str,
    *,
    train_dataset_size: int | None = None,
) -> Any:
    """Build Hugging Face TrainingArguments from Quark's validated config."""
    from transformers import TrainingArguments

    dataset_size = config.data.train_size if train_dataset_size is None else train_dataset_size
    warmup_steps = compute_warmup_steps(config, dataset_size)

    train_cfg = config.training
    use_fp16 = precision_mode == "fp16" or config.model.bnb_4bit_compute_dtype == "float16"
    use_bf16 = not use_fp16 and config.model.bnb_4bit_compute_dtype == "bfloat16"

    return TrainingArguments(
        output_dir=str(output_dir),
        seed=config.seed,
        data_seed=config.seed,
        learning_rate=train_cfg.learning_rate,
        per_device_train_batch_size=train_cfg.batch_size,
        per_device_eval_batch_size=train_cfg.batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        num_train_epochs=train_cfg.num_epochs,
        max_steps=train_cfg.max_steps,
        warmup_steps=warmup_steps,
        weight_decay=train_cfg.weight_decay,
        optim=train_cfg.optimizer,
        eval_strategy="steps",
        eval_steps=train_cfg.eval_steps,
        save_strategy="steps",
        save_steps=train_cfg.save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        logging_steps=min(10, train_cfg.eval_steps),
        report_to="none",
        remove_unused_columns=False,
    )


def save_training_summary(summary: Mapping[str, Any], report_path: str | Path) -> Path:
    """Write machine-readable LoRA training statistics JSON to disk."""
    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(dict(summary), f, indent=2)
    return out_path


def extract_last_logged_train_loss(trainer: Any) -> float | None:
    """Return the latest finite step 'loss' from trainer.state.log_history, if present."""
    state = getattr(trainer, "state", None)
    log_history = getattr(state, "log_history", None)
    if not isinstance(log_history, Sequence) or isinstance(log_history, (str, bytes)):
        return None

    for entry in reversed(log_history):
        if not isinstance(entry, Mapping):
            continue
        loss_val = entry.get("loss")
        if isinstance(loss_val, bool) or not isinstance(loss_val, (int, float)):
            continue
        fval = float(loss_val)
        if math.isfinite(fval):
            return fval
    return None


def _load_base_model_and_tokenizer(
    config: LoraFineTuneConfig,
    precision_mode: str,
) -> tuple[Any, Any]:
    """Load base model and tokenizer from Hugging Face using resolved precision mode."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(config.model.base_model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"device_map": "auto"}
    if precision_mode == "4bit":
        compute_dtype = getattr(torch, config.model.bnb_4bit_compute_dtype)
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.model.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=config.model.bnb_4bit_use_double_quant,
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16

    base_model = AutoModelForCausalLM.from_pretrained(config.model.base_model_id, **model_kwargs)
    return base_model, tokenizer


def run_lora_training(
    config_path: str | Path = "configs/lora.yaml",
    output_dir: str | Path = "ckpt/lora_qwen25_05b",
    report_path: str | Path = "reports/lora_train_summary.json",
    *,
    allow_fp16_fallback: bool = False,
    raw_examples: Iterable[Mapping[str, Any]] | None = None,
    tokenizer: Any = None,
    base_model: Any = None,
    trainer_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run LoRA/QLoRA fine-tuning, save the adapter, and export training statistics."""
    validate_gpu_environment()
    cfg = load_lora_config(config_path)
    precision_mode = resolve_precision_mode(
        configured_mode=cfg.model.quantization_mode,
        bnb_available=is_bitsandbytes_available(),
        allow_fp16_fallback=allow_fp16_fallback,
    )

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if raw_examples is None:
        from datasets import load_dataset

        dataset = load_dataset(cfg.data.dataset_id, revision=cfg.data.dataset_revision)
        raw_examples = dataset["train"]

    splits = prepare_translation_splits(raw_examples, cfg, seed=cfg.seed)

    if base_model is None or tokenizer is None:
        loaded_model, loaded_tokenizer = _load_base_model_and_tokenizer(cfg, precision_mode)
        if base_model is None:
            base_model = loaded_model
        if tokenizer is None:
            tokenizer = loaded_tokenizer

    train_dataset = tokenize_translation_split(splits.train, tokenizer, cfg.data.max_seq_length)
    val_dataset = tokenize_translation_split(splits.val, tokenizer, cfg.data.max_seq_length)

    peft_model = prepare_model_for_lora(
        base_model,
        cfg,
        is_quantized=(precision_mode == "4bit"),
    )
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()

    param_counts = count_trainable_parameters(peft_model)

    adapter_dir = Path(output_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    training_args = build_training_arguments(
        cfg,
        output_dir=adapter_dir,
        precision_mode=precision_mode,
        train_dataset_size=len(train_dataset),
    )

    if trainer_factory is None:
        from transformers import Trainer, default_data_collator

        trainer = Trainer(
            model=peft_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=tokenizer,
            data_collator=default_data_collator,
        )
    else:
        trainer = trainer_factory(
            model=peft_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=tokenizer,
        )

    start_time = time.perf_counter()
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    duration_sec = round(time.perf_counter() - start_time, 3)

    trainer.save_model(str(adapter_dir))
    if hasattr(peft_model, "save_pretrained"):
        if "safe_serialization" in inspect.signature(peft_model.save_pretrained).parameters:
            peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)
        else:
            peft_model.save_pretrained(str(adapter_dir))
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(adapter_dir))

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    quant_info: dict[str, Any] | None = None
    if precision_mode == "4bit":
        quant_info = {
            "quant_type": cfg.model.bnb_4bit_quant_type,
            "compute_dtype": cfg.model.bnb_4bit_compute_dtype,
            "use_double_quant": cfg.model.bnb_4bit_use_double_quant,
        }

    mean_train_loss = float(train_result.training_loss)
    last_logged_train_loss = extract_last_logged_train_loss(trainer)

    summary: dict[str, Any] = {
        "base_model_id": cfg.model.base_model_id,
        "total_parameters": param_counts.total_params,
        "trainable_parameters": param_counts.trainable_params,
        "trainable_percent": param_counts.trainable_percent,
        "train_examples": len(train_dataset),
        "val_examples": len(val_dataset),
        "training_duration_sec": duration_sec,
        "peak_vram_mb": peak_vram_mb,
        # Trainer.train().training_loss is the run-wide mean; final_train_loss is kept for compatibility.
        "final_train_loss": mean_train_loss,
        "mean_train_loss": mean_train_loss,
        "last_logged_train_loss": last_logged_train_loss,
        "final_val_loss": float(eval_metrics["eval_loss"]),
        "precision_mode": precision_mode,
        "quantization": quant_info,
        "lora_config": asdict(cfg.lora),
        "training_config": asdict(cfg.training),
        "seed": cfg.seed,
        "dataset_id": cfg.data.dataset_id,
        "dataset_revision": cfg.data.dataset_revision,
        "adapter_dir": str(adapter_dir),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_training_summary(summary, report_path)

    del trainer
    del peft_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Quark T-11 LoRA/QLoRA fine-tuning")
    parser.add_argument("--config", type=str, default="configs/lora.yaml", help="Path to LoRA YAML config")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="ckpt/lora_qwen25_05b",
        help="Directory to save the trained LoRA adapter",
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default="reports/lora_train_summary.json",
        help="Path to write JSON training summary",
    )
    parser.add_argument(
        "--allow-fp16-fallback",
        action="store_true",
        help="Explicitly allow FP16 LoRA fallback if 4-bit bitsandbytes is unavailable",
    )
    args = parser.parse_args()
    summary = run_lora_training(
        config_path=args.config,
        output_dir=args.output_dir,
        report_path=args.report_path,
        allow_fp16_fallback=args.allow_fp16_fallback,
    )
    print(
        f"Training complete | trainable: {summary['trainable_parameters']}/{summary['total_parameters']} "
        f"({summary['trainable_percent']}%) | val_loss: {summary['final_val_loss']:.4f} | "
        f"peak_vram_mb: {summary['peak_vram_mb']}"
    )


if __name__ == "__main__":
    main()
