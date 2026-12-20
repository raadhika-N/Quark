"""Kaggle T4 GPU base-model load and forward-pass smoke test (T-10)."""

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import torch

from src.finetune.config import LoraFineTuneConfig, load_lora_config

DEFAULT_SMOKE_PROMPT = "Translate English to Hindi:\nEnglish: Good morning\nHindi:"


def is_bitsandbytes_available() -> bool:
    """Check whether bitsandbytes is importable in the current environment."""
    return importlib.util.find_spec("bitsandbytes") is not None


def validate_gpu_environment() -> dict[str, Any]:
    """Verify CUDA GPU availability and return hardware/software summary."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected! Enable GPU T4 in Kaggle Notebook Settings "
            "(Settings -> Accelerator -> GPU T4)."
        )

    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024**3)
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "total_vram_gb": round(total_vram_gb, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "bitsandbytes_available": is_bitsandbytes_available(),
    }


def resolve_precision_mode(
    configured_mode: str,
    bnb_available: bool,
    allow_fp16_fallback: bool = False,
) -> str:
    """Resolve precision mode without ever silently switching away from 4-bit."""
    if configured_mode == "fp16":
        return "fp16"

    if configured_mode == "4bit":
        if bnb_available:
            return "4bit"
        if allow_fp16_fallback:
            print(
                "[WARN] bitsandbytes is unavailable; using explicit FP16 LoRA fallback "
                "(--allow-fp16-fallback)."
            )
            return "fp16"
        raise RuntimeError(
            "4-bit QLoRA is configured, but bitsandbytes is not available/supported in this "
            "environment. Install bitsandbytes with CUDA support, set "
            "model.quantization_mode: 'fp16' in configs/lora.yaml, or pass --allow-fp16-fallback."
        )

    raise ValueError(f"Unsupported quantization_mode: '{configured_mode}'")


def verify_logits(logits: torch.Tensor, expected_batch: int = 1) -> None:
    """Verify forward-pass logits have valid 3D shape and no NaN/Inf values."""
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (batch, seq_len, vocab_size), got shape {tuple(logits.shape)}")
    if logits.shape[0] != expected_batch:
        raise ValueError(f"Expected batch size {expected_batch}, got {logits.shape[0]}")
    if logits.shape[1] < 1 or logits.shape[2] < 1:
        raise ValueError(f"Invalid logits dimensions: {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise ValueError("Forward pass produced NaN or Inf values in output logits")


def run_smoke_test(
    config_path: str | Path,
    allow_fp16_fallback: bool = False,
    prompt: str = DEFAULT_SMOKE_PROMPT,
) -> dict[str, Any]:
    """Load tokenizer + base model on CUDA, run one forward pass, and report peak VRAM."""
    env = validate_gpu_environment()
    print(
        f"GPU: {env['gpu_name']} ({env['total_vram_gb']} GB VRAM) | "
        f"PyTorch: {env['torch_version']} | CUDA: {env['cuda_version']} | "
        f"bitsandbytes: {env['bitsandbytes_available']}"
    )

    cfg: LoraFineTuneConfig = load_lora_config(config_path)
    effective_mode = resolve_precision_mode(
        configured_mode=cfg.model.quantization_mode,
        bnb_available=env["bitsandbytes_available"],
        allow_fp16_fallback=allow_fp16_fallback,
    )
    print(f"Loading '{cfg.model.base_model_id}' in '{effective_mode}' mode...")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.base_model_id)

    model_kwargs: dict[str, Any] = {"device_map": "auto"}
    if effective_mode == "4bit":
        compute_dtype = getattr(torch, cfg.model.bnb_4bit_compute_dtype)
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.model.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=cfg.model.bnb_4bit_use_double_quant,
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model_id, **model_kwargs)
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model(**inputs)

    verify_logits(outputs.logits, expected_batch=1)
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    summary = {
        **env,
        "base_model_id": cfg.model.base_model_id,
        "precision_mode": effective_mode,
        "logits_shape": tuple(outputs.logits.shape),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
    print(
        f"Smoke test PASSED | logits shape: {summary['logits_shape']} | "
        f"Peak VRAM: {summary['peak_vram_mb']:.2f} MB ({summary['peak_vram_mb'] / 1024:.2f} GB)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Quark T-10 Kaggle T4 base-model smoke test")
    parser.add_argument("--config", type=str, default="configs/lora.yaml", help="Path to LoRA YAML config")
    parser.add_argument(
        "--allow-fp16-fallback",
        action="store_true",
        help="Explicitly allow FP16 fallback if 4-bit bitsandbytes is unavailable",
    )
    args = parser.parse_args()
    run_smoke_test(config_path=args.config, allow_fp16_fallback=args.allow_fp16_fallback)


if __name__ == "__main__":
    main()
