"""Autoregressive text sampling with temperature and top-k decoding (T-07)."""

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.eval._common import REPO_ROOT
from src.eval.perplexity import load_model_from_checkpoint
from src.model.gpt import GPT
from src.tokenizer.bpe import Tokenizer


def _validate_sampling_params(
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> None:
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1 when set, got {top_k}")


def sample_tokens(
    model: GPT,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Generate token IDs starting from ``prompt_ids`` using temperature and top-k decoding."""
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    _validate_sampling_params(max_new_tokens, temperature, top_k)

    vocab_size = model.vocab_size
    if any(token_id < 0 or token_id >= vocab_size for token_id in prompt_ids):
        raise ValueError(
            f"prompt_ids contains token IDs outside [0, {vocab_size}) (model vocab_size={vocab_size})"
        )

    device = next(model.parameters()).device
    idx = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -model.context_length :]
                logits, _ = model(idx_cond)
                next_logits = logits[:, -1, :]

                if temperature == 0.0 or top_k == 1:
                    next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / temperature
                    if top_k is not None:
                        k = min(top_k, scaled.size(-1))
                        top_vals, top_idx = torch.topk(scaled, k=k, dim=-1)
                        scaled = torch.full_like(scaled, float("-inf")).scatter(
                            dim=-1, index=top_idx, src=top_vals
                        )
                    probs = F.softmax(scaled, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1, generator=generator)

                idx = torch.cat([idx, next_id], dim=1)
    finally:
        model.train(was_training)

    return [int(t) for t in idx[0].tolist()]


def run_sampling(
    checkpoint_path: Path | str,
    tokenizer_path: Path | str,
    prompts: Sequence[str],
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int = 42,
    device: str | torch.device = "cpu",
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Generate text samples from a checkpoint and optionally save them as JSON."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    _validate_sampling_params(max_new_tokens, temperature, top_k)

    ckpt_path = Path(checkpoint_path)
    tok_path = Path(tokenizer_path)
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

    model, ckpt = load_model_from_checkpoint(ckpt_path, device=device)
    tokenizer = Tokenizer.load(tok_path)

    if tokenizer.vocab_size != model.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"checkpoint model vocab_size ({model.vocab_size})"
        )

    torch_device = torch.device(device)
    generator = torch.Generator(device=torch_device)
    generator.manual_seed(int(seed))

    samples: list[dict[str, Any]] = []
    for prompt in prompts:
        prompt_ids = tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError(f"Prompt encoded to zero tokens: {prompt!r}")
        full_ids = sample_tokens(
            model=model,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            generator=generator,
        )
        new_ids = full_ids[len(prompt_ids) :]
        samples.append(
            {
                "prompt": prompt,
                "text": tokenizer.decode(full_ids, errors="replace"),
                "generated_text": tokenizer.decode(new_ids, errors="replace"),
                "num_prompt_tokens": len(prompt_ids),
                "num_generated_tokens": len(new_ids),
            }
        )

    result: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_step": int(ckpt["step"]),
        "tokenizer": str(tok_path),
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_k": top_k,
        "seed": int(seed),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "samples": samples,
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for sampling text from a trained GPT checkpoint."""
    parser = argparse.ArgumentParser(
        description="Generate text samples from a GPT checkpoint with temperature and top-k."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a saved checkpoint file (e.g., ckpt/latest.pt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=REPO_ROOT / "data" / "tinyshakespeare" / "tokenizer.json",
        help="Path to tokenizer.json matching the checkpoint vocabulary.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        action="append",
        dest="prompts",
        help="Prompt string (repeat flag for multiple prompts). Defaults to 'ROMEO:'.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
        help="Number of new tokens to generate per prompt.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (0.0 for greedy argmax).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k cutoff (>= 1). Use --no-top-k to disable.",
    )
    parser.add_argument(
        "--no-top-k",
        action="store_true",
        help="Disable top-k filtering and sample from the full vocabulary.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run generation on (e.g., cpu, cuda).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "samples.json",
        help="Output JSON file path for generated samples.",
    )
    args = parser.parse_args(argv)

    prompts = args.prompts if args.prompts else ["ROMEO:"]
    top_k = None if args.no_top_k else args.top_k

    result = run_sampling(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        seed=args.seed,
        device=args.device,
        output_path=args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
