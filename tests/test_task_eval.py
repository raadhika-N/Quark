"""CPU unit tests for T-11 Slice 4: translation evaluation pipeline."""

from collections.abc import Callable, Sequence
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import sacrebleu
import torch
import yaml

from src.eval.task_eval import (
    TranslationMetrics,
    compare_translation_models,
    compute_translation_metrics,
    generate_translation,
    generate_translations,
    load_base_model_and_tokenizer,
    load_lora_adapter_model,
    run_task_eval,
    save_eval_outputs,
)
from src.finetune.data import TranslationExample


class _FakeGenTokenizer:
    """Minimal CPU tokenizer supporting single/batched return_tensors='pt', padding, and decode()."""

    def __init__(self, eos_token_id: int = 2, pad_token_id: int = 0, padding_side: str = "right") -> None:
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side
        self.padding_sides_seen: list[str] = []
        self._str_to_id: dict[str, int] = {}
        self._id_to_str: dict[int, str] = {}
        self._next_id = 10

    def encode_word(self, word: str) -> int:
        if word not in self._str_to_id:
            idx = self._next_id
            self._next_id += 1
            self._str_to_id[word] = idx
            self._id_to_str[idx] = word
        return self._str_to_id[word]

    def __call__(
        self,
        text: str | Sequence[str],
        return_tensors: str | None = None,
        padding: bool = False,
    ) -> dict[str, object]:
        self.padding_sides_seen.append(self.padding_side)
        if isinstance(text, str):
            ids = [self.encode_word(w) for w in text.split()]
            mask = [1] * len(ids)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.tensor([mask], dtype=torch.long),
                }
            return {"input_ids": ids, "attention_mask": mask}

        batch_ids = [[self.encode_word(w) for w in item.split()] for item in text]
        batch_masks = [[1] * len(ids) for ids in batch_ids]
        if padding and batch_ids:
            max_len = max(len(ids) for ids in batch_ids)
            padded_ids: list[list[int]] = []
            padded_masks: list[list[int]] = []
            for ids, mask in zip(batch_ids, batch_masks):
                pad_len = max_len - len(ids)
                if self.padding_side == "left":
                    padded_ids.append(([self.pad_token_id] * pad_len) + ids)
                    padded_masks.append(([0] * pad_len) + mask)
                else:
                    padded_ids.append(ids + ([self.pad_token_id] * pad_len))
                    padded_masks.append(mask + ([0] * pad_len))
            batch_ids = padded_ids
            batch_masks = padded_masks

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(batch_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_masks, dtype=torch.long),
            }
        return {"input_ids": batch_ids, "attention_mask": batch_masks}

    def decode(self, token_ids: object, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            raw_ids = token_ids.tolist()
        else:
            raw_ids = list(token_ids)  # type: ignore[arg-type]
        words = []
        for tid in raw_ids:
            if skip_special_tokens and tid in (self.eos_token_id, self.pad_token_id):
                continue
            words.append(self._id_to_str.get(int(tid), ""))
        return " ".join(w for w in words if w)


class _FakeCausalLM:
    """Minimal CPU model that echoes prompt_ids + response_ids on generate()."""

    def __init__(
        self,
        tokenizer: _FakeGenTokenizer,
        response_text: str = "",
        *,
        response_fn: Callable[[list[int]], str] | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.eval_called = False
        self.grad_enabled_during_generate: list[bool] = []
        self.generate_calls: list[dict[str, object]] = []
        self._tokenizer = tokenizer
        self._response_ids = [tokenizer.encode_word(w) for w in response_text.split()]
        self._response_fn = response_fn
        self._eos_id = tokenizer.eos_token_id

    def eval(self) -> "_FakeCausalLM":
        self.eval_called = True
        return self

    def generate(self, **kwargs: object) -> torch.Tensor:
        self.generate_calls.append(kwargs)
        self.grad_enabled_during_generate.append(torch.is_grad_enabled())
        input_ids = kwargs["input_ids"]
        assert isinstance(input_ids, torch.Tensor)
        batch_size = input_ids.shape[0]
        if self._response_fn is None:
            extra = self._response_ids + ([self._eos_id] if self._response_ids else [])
            extra_tensor = torch.tensor([extra] * batch_size, dtype=torch.long)
        else:
            rows = []
            for row_idx in range(batch_size):
                resp = self._response_fn(input_ids[row_idx].tolist())
                r_ids = [self._tokenizer.encode_word(w) for w in resp.split()]
                rows.append(r_ids + ([self._eos_id] if r_ids else []))
            max_r = max((len(r) for r in rows), default=0)
            padded_rows = [
                r + ([self._tokenizer.pad_token_id] * (max_r - len(r)))
                for r in rows
            ]
            extra_tensor = torch.tensor(padded_rows, dtype=torch.long)
        return torch.cat([input_ids, extra_tensor], dim=1)


def test_compute_translation_metrics_exact_match_and_metadata() -> None:
    """Exact matches yield 100.0 BLEU and 100.0 chrF with sacrebleu version and signatures."""
    refs = [
        "सुप्रभात मेरे प्यारे दोस्त",
        "आपका बहुत बहुत धन्यवाद",
        "हम जल्द ही मिलते हैं",
        "आज आप कैसे हैं मित्र",
    ]
    preds = list(refs)

    metrics = compute_translation_metrics(preds, refs)

    assert isinstance(metrics, TranslationMetrics)
    assert metrics.bleu == pytest.approx(100.0)
    assert metrics.chrf == pytest.approx(100.0)
    assert metrics.num_examples == 4
    assert metrics.sacrebleu_version == sacrebleu.__version__
    assert "version:" in metrics.bleu_signature
    assert "version:" in metrics.chrf_signature


def test_compute_translation_metrics_handles_empty_and_none_predictions() -> None:
    """Empty or None predictions are normalized safely without crashing."""
    refs = ["सुप्रभात दोस्त", "बहुत धन्यवाद"]
    preds = ["", None]

    metrics = compute_translation_metrics(preds, refs)  # type: ignore[arg-type]

    assert metrics.bleu == pytest.approx(0.0)
    assert metrics.chrf == pytest.approx(0.0)
    assert metrics.num_examples == 2


def test_compute_translation_metrics_rejects_mismatched_or_empty_inputs() -> None:
    """Mismatched lengths or empty lists raise ValueError."""
    with pytest.raises(ValueError, match="same length"):
        compute_translation_metrics(["अ"], ["अ", "ब"])

    with pytest.raises(ValueError, match="at least one"):
        compute_translation_metrics([], [])


def test_generate_translation_excludes_prompt_tokens_and_uses_greedy_decoding() -> None:
    """Prompt tokens are sliced off before decoding and do_sample=False is enforced."""
    tok = _FakeGenTokenizer()
    model = _FakeCausalLM(tok, response_text="नमस्ते दुनिया")
    prompt = "Translate English to Hindi:\nEnglish: Hello world\nHindi:"

    output = generate_translation(model, tok, prompt, max_new_tokens=64)

    assert output == "नमस्ते दुनिया"
    assert "Translate" not in output
    assert "English:" not in output
    assert len(model.generate_calls) == 1
    assert model.generate_calls[0]["do_sample"] is False
    assert model.generate_calls[0]["max_new_tokens"] == 64


def test_generate_translation_handles_empty_generation() -> None:
    """When model generates zero new tokens, returns empty string."""
    tok = _FakeGenTokenizer()
    model = _FakeCausalLM(tok, response_text="")

    output = generate_translation(model, tok, "Translate English to Hindi:\nEnglish: Hi\nHindi:")
    assert output == ""


def test_compare_translation_models_computes_deltas_and_aligned_records() -> None:
    """Computes base vs fine-tuned BLEU/chrF deltas and aligned per-example records."""
    examples = (
        TranslationExample("Hello", "नमस्ते मेरी प्यारी दुनिया", "p1", "p1 नमस्ते मेरी प्यारी दुनिया"),
        TranslationExample("Thanks", "आपका बहुत बहुत धन्यवाद", "p2", "p2 आपका बहुत बहुत धन्यवाद"),
    )
    base_preds = ["गलत अनुवाद", "गलत"]
    ft_preds = ["नमस्ते मेरी प्यारी दुनिया", "आपका बहुत बहुत धन्यवाद"]

    summary, records = compare_translation_models(examples, base_preds, ft_preds)

    assert summary["num_examples"] == 2
    assert summary["base_bleu"] == pytest.approx(0.0)
    assert summary["finetuned_bleu"] == pytest.approx(100.0)
    assert summary["bleu_improvement"] == pytest.approx(100.0)
    assert summary["finetuned_chrf"] > summary["base_chrf"]
    assert summary["chrf_improvement"] == pytest.approx(
        round(summary["finetuned_chrf"] - summary["base_chrf"], 4)
    )

    assert len(records) == 2
    assert records[0] == {
        "example_id": 0,
        "source": "Hello",
        "reference": "नमस्ते मेरी प्यारी दुनिया",
        "base_prediction": "गलत अनुवाद",
        "finetuned_prediction": "नमस्ते मेरी प्यारी दुनिया",
    }
    assert records[1]["example_id"] == 1


def test_save_eval_outputs_writes_json_summary_and_jsonl_predictions(tmp_path: Path) -> None:
    """Exports aggregate JSON summary and per-example JSONL predictions."""
    summary = {"base_bleu": 1.0, "finetuned_bleu": 10.0}
    records = [
        {
            "example_id": 0,
            "source": "Hi",
            "reference": "नमस्ते",
            "base_prediction": "हाय",
            "finetuned_prediction": "नमस्ते",
        }
    ]
    summary_path = tmp_path / "reports" / "task_eval_summary.json"
    preds_path = tmp_path / "reports" / "task_eval_predictions.jsonl"

    out_summary, out_preds = save_eval_outputs(summary, records, summary_path, preds_path)

    assert out_summary.is_file()
    assert out_preds.is_file()
    assert json.loads(out_summary.read_text(encoding="utf-8")) == summary
    lines = out_preds.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == records[0]


def test_load_lora_adapter_model_raises_for_missing_adapter_dir(tmp_path: Path) -> None:
    """Missing adapter directory or missing adapter_config.json raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Adapter directory not found"):
        load_lora_adapter_model(object(), tmp_path / "missing_adapter")

    empty_dir = tmp_path / "empty_adapter"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        load_lora_adapter_model(object(), empty_dir)


def test_load_base_model_and_tokenizer_rejects_missing_bnb_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Refuses silent 4-bit -> fp16 fallback when bitsandbytes is unavailable."""
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "configs" / "lora.yaml").read_text(encoding="utf-8"))
    raw["model"]["quantization_mode"] = "4bit"
    cfg_path = tmp_path / "lora.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    monkeypatch.setattr("src.eval.task_eval.is_bitsandbytes_available", lambda: False)
    from src.finetune.config import load_lora_config

    cfg = load_lora_config(cfg_path)
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        load_base_model_and_tokenizer(cfg, allow_fp16_fallback=False)


def test_run_task_eval_uses_identical_test_split_and_decoding_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Evaluates base and fine-tuned models on identical test split with identical greedy params."""
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "configs" / "lora.yaml").read_text(encoding="utf-8"))
    raw["model"]["quantization_mode"] = "fp16"
    raw["data"]["train_size"] = 2
    raw["data"]["val_size"] = 2
    raw["data"]["test_size"] = 3
    cfg_path = tmp_path / "lora_eval.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    raw_examples = [
        {"translation": {"en": f"Sentence {i}", "hi": f"वाक्य {i} अनुवाद"}}
        for i in range(10)
    ]

    tok = _FakeGenTokenizer()
    base_model = _FakeCausalLM(tok, response_text="गलत")
    ft_model = _FakeCausalLM(tok, response_text="वाक्य 0 अनुवाद")

    summary_path = tmp_path / "reports" / "summary.json"
    preds_path = tmp_path / "reports" / "preds.jsonl"

    summary = run_task_eval(
        config_path=cfg_path,
        adapter_dir=tmp_path / "unused_when_injected",
        summary_path=summary_path,
        predictions_path=preds_path,
        max_new_tokens=48,
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        finetuned_model=ft_model,
    )

    assert base_model.eval_called is True
    assert ft_model.eval_called is True
    assert len(base_model.generate_calls) == 1
    assert len(ft_model.generate_calls) == 1

    # Identical batched input prompts and decoding params for both models
    base_call = base_model.generate_calls[0]
    ft_call = ft_model.generate_calls[0]
    assert torch.equal(base_call["input_ids"], ft_call["input_ids"])  # type: ignore[arg-type]
    assert base_call["do_sample"] is False and ft_call["do_sample"] is False
    assert base_call["max_new_tokens"] == 48 and ft_call["max_new_tokens"] == 48

    assert summary["num_examples"] == 3
    assert summary["do_sample"] is False
    assert summary["max_new_tokens"] == 48
    assert summary["precision_mode"] == "fp16"
    assert summary["seed"] == 42
    assert summary_path.is_file()
    assert preds_path.is_file()


def test_generate_translations_batches_variable_length_prompts_with_left_padding() -> None:
    """Batches variable-length prompts with left-padding, preserves order, and strips prompts."""
    tok = _FakeGenTokenizer(padding_side="right")
    examples = [
        TranslationExample("a", "r0", "Translate: short a\nHindi:", "p0"),
        TranslationExample("b", "r1", "Translate: much longer prompt words here b\nHindi:", "p1"),
        TranslationExample("c", "r2", "Translate: tiny\nHindi:", "p2"),
        TranslationExample("d", "r3", "Translate: medium length prompt d\nHindi:", "p3"),
        TranslationExample("e", "r4", "Translate: last incomplete batch item\nHindi:", "p4"),
    ]
    # Pre-register unique responses keyed by the penultimate token (unique per prompt).
    key_token_to_resp: dict[int, str] = {}
    for idx, ex in enumerate(examples):
        ids = tok(ex.prompt)["input_ids"]
        assert isinstance(ids, list)
        key_token_to_resp[ids[-2]] = f"उत्तर_{idx}"

    model = _FakeCausalLM(
        tok,
        response_fn=lambda row_ids: key_token_to_resp[row_ids[-2]],
    )

    preds = generate_translations(model, tok, examples, batch_size=2, max_new_tokens=32)

    assert preds == ["उत्तर_0", "उत्तर_1", "उत्तर_2", "उत्तर_3", "उत्तर_4"]
    assert len(model.generate_calls) == 3  # 2 + 2 + 1 (incomplete final batch)
    assert model.generate_calls[0]["input_ids"].shape[0] == 2  # type: ignore[union-attr]
    assert model.generate_calls[1]["input_ids"].shape[0] == 2  # type: ignore[union-attr]
    assert model.generate_calls[2]["input_ids"].shape[0] == 1  # type: ignore[union-attr]
    assert all(not g for g in model.grad_enabled_during_generate)
    assert tok.padding_side == "right"  # Restored after batching
    assert "left" in tok.padding_sides_seen

    # Verify left-padding attention mask on batch 0 (row 0 is shorter than row 1)
    batch0_mask = model.generate_calls[0]["attention_mask"]
    assert isinstance(batch0_mask, torch.Tensor)
    assert batch0_mask[0, 0].item() == 0
    assert batch0_mask[0, -1].item() == 1
    assert all("Translate:" not in p and "Hindi:" not in p for p in preds)


def test_generate_translations_validates_batch_size() -> None:
    """Rejects non-positive or boolean batch_size values."""
    tok = _FakeGenTokenizer()
    model = _FakeCausalLM(tok, response_text="नमस्ते")
    examples = [TranslationExample("Hi", "नमस्ते", "Translate: Hi\nHindi:", "t")]

    for bad_bs in (0, -2, True):
        with pytest.raises(ValueError, match="batch_size"):
            generate_translations(model, tok, examples, batch_size=bad_bs)


def test_generate_translations_resumes_from_checkpoint_ignoring_corrupt_and_invalid_lines(
    tmp_path: Path,
) -> None:
    """Resumes from valid checkpoint entries while ignoring malformed, duplicate, or invalid IDs."""
    tok = _FakeGenTokenizer()
    examples = [
        TranslationExample(f"s{i}", f"r{i}", f"Translate: word_{i}\nHindi:", f"t{i}")
        for i in range(4)
    ]
    ckpt_path = tmp_path / "eval.checkpoint.jsonl"
    ckpt_path.write_text(
        "\n".join(
            [
                json.dumps({"stage": "base", "example_id": 0, "prediction": "stale_0"}),
                json.dumps({"stage": "base", "example_id": 0, "prediction": "cached_0"}),
                "{malformed json line",
                json.dumps({"stage": "base", "example_id": True, "prediction": "bad_bool"}),
                json.dumps({"stage": "base", "example_id": -1, "prediction": "bad_neg"}),
                json.dumps({"stage": "base", "example_id": 99, "prediction": "bad_oob"}),
                json.dumps({"stage": "base", "prediction": "missing_id"}),
                json.dumps({"stage": "finetuned", "example_id": 1, "prediction": "ft_cached_1"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    key_token_to_resp: dict[int, str] = {}
    for idx, ex in enumerate(examples):
        ids = tok(ex.prompt)["input_ids"]
        assert isinstance(ids, list)
        key_token_to_resp[ids[-2]] = f"gen_{idx}"

    model = _FakeCausalLM(tok, response_fn=lambda row_ids: key_token_to_resp[row_ids[-2]])
    preds = generate_translations(
        model,
        tok,
        examples,
        batch_size=2,
        checkpoint_path=ckpt_path,
        checkpoint_stage="base",
    )

    assert preds == ["cached_0", "gen_1", "gen_2", "gen_3"]
    # Only remaining 3 examples [1, 2, 3] were generated in batches of 2 and 1.
    assert [c["input_ids"].shape[0] for c in model.generate_calls] == [2, 1]  # type: ignore[union-attr]

    # Verify checkpoint preserved finetuned entry and updated base entries atomically.
    saved_lines = [json.loads(line) for line in ckpt_path.read_text(encoding="utf-8").splitlines()]
    assert {"stage": "finetuned", "example_id": 1, "prediction": "ft_cached_1"} in saved_lines
    for idx, expected in enumerate(preds):
        assert {"stage": "base", "example_id": idx, "prediction": expected} in saved_lines


def test_generate_translations_does_not_mark_incomplete_batch_on_interruption(
    tmp_path: Path,
) -> None:
    """Completed batches survive interruption while an incomplete failing batch is not saved."""
    tok = _FakeGenTokenizer()
    examples = [
        TranslationExample(f"s{i}", f"r{i}", f"Translate: item_{i}\nHindi:", f"t{i}")
        for i in range(4)
    ]
    ckpt_path = tmp_path / "interrupt.checkpoint.jsonl"

    key_token_to_resp: dict[int, str] = {}
    for idx, ex in enumerate(examples):
        ids = tok(ex.prompt)["input_ids"]
        assert isinstance(ids, list)
        key_token_to_resp[ids[-2]] = f"ok_{idx}"

    class _InterruptingCausalLM(_FakeCausalLM):
        def generate(self, **kwargs: object) -> torch.Tensor:
            if len(self.generate_calls) == 1:
                raise RuntimeError("simulated GPU interruption on batch 2")
            return super().generate(**kwargs)

    failing_model = _InterruptingCausalLM(
        tok,
        response_fn=lambda row_ids: key_token_to_resp[row_ids[-2]],
    )

    with pytest.raises(RuntimeError, match="simulated GPU interruption"):
        generate_translations(
            failing_model,
            tok,
            examples,
            batch_size=2,
            checkpoint_path=ckpt_path,
            checkpoint_stage="base",
        )

    # Only batch 0 (indices 0, 1) was saved; batch 1 (2, 3) must NOT be marked complete.
    saved_records = [json.loads(line) for line in ckpt_path.read_text(encoding="utf-8").splitlines()]
    assert saved_records == [
        {"stage": "base", "example_id": 0, "prediction": "ok_0"},
        {"stage": "base", "example_id": 1, "prediction": "ok_1"},
    ]

    # Resume with healthy model: only indices 2, 3 run.
    healthy_model = _FakeCausalLM(
        tok,
        response_fn=lambda row_ids: key_token_to_resp[row_ids[-2]],
    )
    resumed_preds = generate_translations(
        healthy_model,
        tok,
        examples,
        batch_size=2,
        checkpoint_path=ckpt_path,
        checkpoint_stage="base",
    )
    assert resumed_preds == ["ok_0", "ok_1", "ok_2", "ok_3"]
    assert [c["input_ids"].shape[0] for c in healthy_model.generate_calls] == [2]  # type: ignore[union-attr]


def test_run_task_eval_checkpoint_cleanup_and_tqdm_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Deletes internal checkpoint on success, preserves user checkpoint, and uses tqdm bars."""
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "configs" / "lora.yaml").read_text(encoding="utf-8"))
    raw["model"]["quantization_mode"] = "fp16"
    raw["data"]["train_size"] = 2
    raw["data"]["val_size"] = 2
    raw["data"]["test_size"] = 3
    cfg_path = tmp_path / "lora_eval.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    raw_examples = [
        {"translation": {"en": f"Sentence {i}", "hi": f"वाक्य {i} अनुवाद"}}
        for i in range(10)
    ]

    tqdm_descs: list[str] = []

    class _FakeTqdm:
        def __init__(self, *args: object, **kwargs: object) -> None:
            tqdm_descs.append(str(kwargs.get("desc", "")))

        def __enter__(self) -> "_FakeTqdm":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def update(self, n: int = 1) -> None:
            return None

    monkeypatch.setattr("src.eval.task_eval.tqdm", _FakeTqdm)

    tok = _FakeGenTokenizer()
    base_model = _FakeCausalLM(tok, response_text="गलत")
    ft_model = _FakeCausalLM(tok, response_text="वाक्य 0 अनुवाद")

    # 1) Internal checkpoint: deleted after successful completion
    preds_path_1 = tmp_path / "reports1" / "preds.jsonl"
    run_task_eval(
        config_path=cfg_path,
        adapter_dir=tmp_path / "unused",
        summary_path=tmp_path / "reports1" / "summary.json",
        predictions_path=preds_path_1,
        batch_size=2,
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        finetuned_model=ft_model,
    )
    assert not preds_path_1.with_suffix(".checkpoint.jsonl").exists()
    assert len(tqdm_descs) == 2

    # 2) User-provided checkpoint: preserved after successful completion
    user_ckpt = tmp_path / "user_eval_ckpt.jsonl"
    run_task_eval(
        config_path=cfg_path,
        adapter_dir=tmp_path / "unused",
        summary_path=tmp_path / "reports2" / "summary.json",
        predictions_path=tmp_path / "reports2" / "preds.jsonl",
        checkpoint_path=user_ckpt,
        batch_size=2,
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        finetuned_model=ft_model,
    )
    assert user_ckpt.is_file()


def test_generate_translation_defaults_omit_optional_repetition_controls() -> None:
    """Default generation omits repetition_penalty and no_repeat_ngram_size to preserve behavior."""
    tok = _FakeGenTokenizer()
    model = _FakeCausalLM(tok, response_text="नमस्ते")
    examples = [TranslationExample("Hi", "नमस्ते", "Translate: Hi\nHindi:", "t")]

    generate_translation(model, tok, examples[0].prompt, max_new_tokens=32)
    generate_translations(model, tok, examples, batch_size=1, max_new_tokens=32)

    assert len(model.generate_calls) == 2
    for call in model.generate_calls:
        assert "repetition_penalty" not in call
        assert "no_repeat_ngram_size" not in call


def test_generate_translation_and_batch_pass_custom_repetition_controls() -> None:
    """Single and batched generation forward identical repetition_penalty and no_repeat_ngram_size."""
    tok = _FakeGenTokenizer()
    model = _FakeCausalLM(tok, response_text="नमस्ते")
    examples = [TranslationExample("Hi", "नमस्ते", "Translate: Hi\nHindi:", "t")]

    generate_translation(
        model,
        tok,
        examples[0].prompt,
        max_new_tokens=32,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    generate_translations(
        model,
        tok,
        examples,
        batch_size=1,
        max_new_tokens=32,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )

    assert len(model.generate_calls) == 2
    for call in model.generate_calls:
        assert call["repetition_penalty"] == pytest.approx(1.2)
        assert call["no_repeat_ngram_size"] == 3


@pytest.mark.parametrize("bad_penalty", [0.9, 0.0, -1.0, float("nan"), float("inf"), True, "1.2"])
def test_generation_rejects_invalid_repetition_penalty(bad_penalty: object) -> None:
    """Invalid repetition_penalty values raise ValueError in single and batched generation."""
    tok = _FakeGenTokenizer()
    model = _FakeCausalLM(tok, response_text="नमस्ते")
    prompt = "Translate: Hi\nHindi:"

    with pytest.raises(ValueError, match="repetition_penalty"):
        generate_translation(model, tok, prompt, repetition_penalty=bad_penalty)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="repetition_penalty"):
        generate_translations(model, tok, [], repetition_penalty=bad_penalty)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_ngram", [0, -1, 1.5, True, "3"])
def test_generation_rejects_invalid_no_repeat_ngram_size(bad_ngram: object) -> None:
    """Invalid no_repeat_ngram_size values raise ValueError in single and batched generation."""
    tok = _FakeGenTokenizer()
    model = _FakeCausalLM(tok, response_text="नमस्ते")
    prompt = "Translate: Hi\nHindi:"

    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        generate_translation(model, tok, prompt, no_repeat_ngram_size=bad_ngram)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        generate_translations(model, tok, [], no_repeat_ngram_size=bad_ngram)  # type: ignore[arg-type]


def test_run_task_eval_forwards_and_records_repetition_controls(tmp_path: Path) -> None:
    """run_task_eval forwards repetition controls to both models and records them in summary."""
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "configs" / "lora.yaml").read_text(encoding="utf-8"))
    raw["model"]["quantization_mode"] = "fp16"
    raw["data"]["train_size"] = 2
    raw["data"]["val_size"] = 2
    raw["data"]["test_size"] = 2
    cfg_path = tmp_path / "lora_eval.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    raw_examples = [
        {"translation": {"en": f"Sentence {i}", "hi": f"वाक्य {i} अनुवाद"}}
        for i in range(8)
    ]

    tok = _FakeGenTokenizer()
    base_model = _FakeCausalLM(tok, response_text="गलत")
    ft_model = _FakeCausalLM(tok, response_text="वाक्य 0 अनुवाद")

    summary = run_task_eval(
        config_path=cfg_path,
        adapter_dir=tmp_path / "unused",
        summary_path=tmp_path / "reports" / "summary.json",
        predictions_path=tmp_path / "reports" / "preds.jsonl",
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        finetuned_model=ft_model,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
    )

    assert base_model.generate_calls[0]["repetition_penalty"] == pytest.approx(1.15)
    assert base_model.generate_calls[0]["no_repeat_ngram_size"] == 3
    assert ft_model.generate_calls[0]["repetition_penalty"] == pytest.approx(1.15)
    assert ft_model.generate_calls[0]["no_repeat_ngram_size"] == 3
    assert summary["repetition_penalty"] == pytest.approx(1.15)
    assert summary["no_repeat_ngram_size"] == 3
