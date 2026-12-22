"""CPU unit tests for T-11: tokenization (Slice 1) and LoRA config/param counting (Slice 2)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml

from src.finetune.config import LoraConfig, load_lora_config
from src.finetune.data import TranslationExample
from src.finetune.lora_train import (
    ParameterCounts,
    build_lora_config,
    build_training_arguments,
    count_trainable_parameters,
    extract_last_logged_train_loss,
    prepare_model_for_lora,
    run_lora_training,
    save_training_summary,
    tokenize_translation_example,
    tokenize_translation_split,
)


class FakeTokenizer:
    """Lightweight deterministic whitespace/character tokenizer for CPU tests."""

    def __init__(
        self,
        eos_token_id: int | None = 2,
        pad_token_id: int | None = 0,
    ) -> None:
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self._vocab: dict[str, int] = {}
        self._next_id = 10

    def _encode_piece(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = self._next_id
            self._next_id += 1
        return self._vocab[piece]

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        # Split on whitespace while keeping non-empty pieces deterministic.
        # Note: leading space in f" {target}" is preserved as a distinct marker
        # if needed, or we simply tokenize each whitespace-delimited word.
        pieces = text.split()
        ids = [self._encode_piece(p) for p in pieces]
        if add_special_tokens and self.eos_token_id is not None:
            ids = ids + [self.eos_token_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_tokenize_translation_example_aligns_prompt_target_and_eos() -> None:
    """Tokenizes prompt + target + EOS with prompt masked as -100 and target retained."""
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    source = "Good morning"
    target = "सुप्रभात"

    prompt_text = f"Translate English to Hindi:\nEnglish: {source}\nHindi:"
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tok(f" {target}", add_special_tokens=False)["input_ids"]

    result = tokenize_translation_example(
        source=source,
        target=target,
        tokenizer=tok,
        max_seq_length=32,
        padding=False,
    )

    expected_input_ids = prompt_ids + target_ids + [2]
    expected_labels = ([-100] * len(prompt_ids)) + target_ids + [2]

    assert result["input_ids"] == expected_input_ids
    assert result["labels"] == expected_labels
    assert result["attention_mask"] == [1] * len(expected_input_ids)


def test_tokenize_translation_example_masks_prompt_and_retains_target() -> None:
    """Prompt positions are all -100 while Hindi target and EOS positions match input_ids."""
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    source = "Thank you very much"
    target = "बहुत धन्यवाद"

    prompt_len = len(tok(f"Translate English to Hindi:\nEnglish: {source}\nHindi:", add_special_tokens=False)["input_ids"])
    result = tokenize_translation_example(source, target, tok, max_seq_length=32, padding=False)

    assert all(label == -100 for label in result["labels"][:prompt_len])
    assert result["labels"][prompt_len:] == result["input_ids"][prompt_len:]
    assert result["labels"][-1] == 2


def test_tokenize_translation_example_pads_to_max_seq_length_and_masks_pad_labels() -> None:
    """Padding uses pad_token_id, attention_mask=0, and labels=-100 on pad positions."""
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    result = tokenize_translation_example(
        source="Hello",
        target="नमस्ते",
        tokenizer=tok,
        max_seq_length=24,
        padding=True,
    )

    assert len(result["input_ids"]) == 24
    assert len(result["attention_mask"]) == 24
    assert len(result["labels"]) == 24

    real_len = sum(result["attention_mask"])
    assert 0 < real_len < 24
    assert result["attention_mask"][:real_len] == [1] * real_len
    assert result["attention_mask"][real_len:] == [0] * (24 - real_len)
    assert result["input_ids"][real_len:] == [0] * (24 - real_len)
    assert result["labels"][real_len:] == [-100] * (24 - real_len)
    assert result["labels"][real_len - 1] == 2


def test_tokenize_translation_example_falls_back_to_eos_when_pad_token_missing() -> None:
    """When tokenizer.pad_token_id is None, padding uses eos_token_id with mask=0 and label=-100."""
    tok = FakeTokenizer(eos_token_id=99, pad_token_id=None)
    result = tokenize_translation_example(
        source="Hi",
        target="नमस्ते",
        tokenizer=tok,
        max_seq_length=20,
        padding=True,
    )

    real_len = sum(result["attention_mask"])
    assert result["input_ids"][real_len:] == [99] * (20 - real_len)
    assert result["labels"][real_len:] == [-100] * (20 - real_len)
    assert result["attention_mask"][real_len:] == [0] * (20 - real_len)


def test_tokenize_translation_example_truncates_long_target_but_preserves_eos() -> None:
    """When sequence exceeds max_seq_length, target is truncated and EOS is preserved at the end."""
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    source = "Short"
    target = "शब्द1 शब्द2 शब्द3 शब्द4 शब्द5 शब्द6 शब्द7 शब्द8"

    prompt_len = len(
        tok(f"Translate English to Hindi:\nEnglish: {source}\nHindi:", add_special_tokens=False)["input_ids"]
    )
    max_len = prompt_len + 4  # room for prompt + 3 target tokens + 1 EOS

    result = tokenize_translation_example(source, target, tok, max_seq_length=max_len, padding=True)

    assert len(result["input_ids"]) == max_len
    assert len(result["attention_mask"]) == max_len
    assert len(result["labels"]) == max_len
    assert result["attention_mask"] == [1] * max_len
    assert result["input_ids"][-1] == 2
    assert result["labels"][-1] == 2
    assert all(x == -100 for x in result["labels"][:prompt_len])
    assert all(x != -100 for x in result["labels"][prompt_len:])


def test_tokenize_translation_example_raises_when_prompt_leaves_no_room_for_target_and_eos() -> None:
    """If prompt alone leaves no space for at least 1 target token + EOS, raise ValueError."""
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    source = "This English sentence has many words in the prompt"
    target = "नमस्ते"

    prompt_len = len(
        tok(f"Translate English to Hindi:\nEnglish: {source}\nHindi:", add_special_tokens=False)["input_ids"]
    )

    with pytest.raises(ValueError, match="no room for target"):
        tokenize_translation_example(source, target, tok, max_seq_length=prompt_len + 1)


@pytest.mark.parametrize(
    ("source", "target", "max_seq_length"),
    [
        ("", "नमस्ते", 32),
        ("   ", "नमस्ते", 32),
        ("Hello", "", 32),
        ("Hello", "   ", 32),
        (None, "नमस्ते", 32),
        ("Hello", None, 32),
        ("Hello", "नमस्ते", 1),
        ("Hello", "नमस्ते", True),
    ],
)
def test_tokenize_translation_example_rejects_invalid_inputs(
    source: object,
    target: object,
    max_seq_length: object,
) -> None:
    """Empty/non-string source or target and invalid max_seq_length raise ValueError."""
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)

    with pytest.raises(ValueError):
        tokenize_translation_example(
            source=source,  # type: ignore[arg-type]
            target=target,  # type: ignore[arg-type]
            tokenizer=tok,
            max_seq_length=max_seq_length,  # type: ignore[arg-type]
        )


def test_tokenize_translation_example_requires_eos_token_id() -> None:
    """Tokenizer without eos_token_id raises ValueError."""
    tok = FakeTokenizer(eos_token_id=None, pad_token_id=0)

    with pytest.raises(ValueError, match="eos_token_id"):
        tokenize_translation_example("Hello", "नमस्ते", tok, max_seq_length=32)


# ---------------------------------------------------------------------------
# Slice 2: LoRA Configuration & Trainable Parameter Counting
# ---------------------------------------------------------------------------


class _FakePeftLoraConfig:
    """Minimal stand-in for peft.LoraConfig for CPU tests without peft installed."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        for k, v in kwargs.items():
            setattr(self, k, v)


def _install_fake_peft(
    monkeypatch: pytest.MonkeyPatch,
    *,
    freeze_base: bool = True,
    add_adapter_params: bool = True,
) -> dict[str, object]:
    """Register a lightweight fake `peft` module in sys.modules and record calls."""
    calls: dict[str, object] = {"kbit_called": False, "get_peft_called": False}

    def fake_prepare_kbit(model: nn.Module) -> nn.Module:
        calls["kbit_called"] = True
        for p in model.parameters():
            p.requires_grad = False
        return model

    def fake_get_peft_model(model: nn.Module, peft_config: object) -> nn.Module:
        calls["get_peft_called"] = True
        calls["peft_config"] = peft_config
        if freeze_base:
            for p in model.parameters():
                p.requires_grad = False
        if add_adapter_params:
            model.lora_A = nn.Parameter(torch.ones(2, 4), requires_grad=True)  # type: ignore[attr-defined]
        return model

    fake_peft = SimpleNamespace(
        LoraConfig=_FakePeftLoraConfig,
        prepare_model_for_kbit_training=fake_prepare_kbit,
        get_peft_model=fake_get_peft_model,
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    return calls


class _TinyBaseModel(nn.Module):
    """Tiny CPU model with Qwen2-like projection names for unit tests."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.v_proj = nn.Linear(4, 4, bias=False)


def test_build_lora_config_from_repo_yaml_matches_t10_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Builds PEFT LoraConfig from configs/lora.yaml with expected r, alpha, dropout, and target_modules."""
    _install_fake_peft(monkeypatch)
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_lora_config(repo_root / "configs" / "lora.yaml")

    peft_cfg = build_lora_config(cfg)

    assert peft_cfg.r == 16
    assert peft_cfg.lora_alpha == 32
    assert peft_cfg.lora_dropout == 0.05
    assert peft_cfg.bias == "none"
    assert peft_cfg.task_type == "CAUSAL_LM"
    assert peft_cfg.target_modules == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def test_build_lora_config_accepts_direct_lora_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accepts a LoraConfig dataclass directly without requiring full LoraFineTuneConfig."""
    _install_fake_peft(monkeypatch)
    lora_cfg = LoraConfig(r=8, alpha=16, dropout=0.1, target_modules=("q_proj", "v_proj"))

    peft_cfg = build_lora_config(lora_cfg)

    assert peft_cfg.r == 8
    assert peft_cfg.lora_alpha == 16
    assert peft_cfg.lora_dropout == 0.1
    assert peft_cfg.target_modules == ["q_proj", "v_proj"]


def test_build_lora_config_rejects_invalid_config_type() -> None:
    """Passing a non-config object raises TypeError."""
    with pytest.raises(TypeError, match="LoraFineTuneConfig or LoraConfig"):
        build_lora_config({"r": 16})  # type: ignore[arg-type]


def test_count_trainable_parameters_counts_frozen_and_trainable_correctly() -> None:
    """Counts trainable vs total parameters and computes percentage accurately."""
    model = _TinyBaseModel()  # 16 + 16 = 32 params
    for p in model.parameters():
        p.requires_grad = False
    model.lora_adapter = nn.Parameter(torch.zeros(2, 4), requires_grad=True)  # +8 trainable params

    counts = count_trainable_parameters(model)

    assert isinstance(counts, ParameterCounts)
    assert counts.trainable_params == 8
    assert counts.total_params == 40
    assert counts.trainable_percent == pytest.approx(20.0)


def test_count_trainable_parameters_rejects_zero_param_and_invalid_models() -> None:
    """Empty nn.Module (0 params) and invalid objects raise ValueError."""
    empty_model = nn.Module()
    with pytest.raises(ValueError, match="0 parameters"):
        count_trainable_parameters(empty_model)

    with pytest.raises(ValueError, match="parameters"):
        count_trainable_parameters(None)

    with pytest.raises(ValueError, match="parameters"):
        count_trainable_parameters("not-a-model")


def test_prepare_model_for_lora_freezes_base_and_attaches_trainable_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepares model with LoRA, keeps base params frozen, and leaves adapter trainable."""
    calls = _install_fake_peft(monkeypatch, freeze_base=True, add_adapter_params=True)
    model = _TinyBaseModel()
    lora_cfg = LoraConfig(r=16, alpha=32, dropout=0.05, target_modules=("q_proj", "v_proj"))

    peft_model = prepare_model_for_lora(model, lora_cfg, is_quantized=False)
    counts = count_trainable_parameters(peft_model)

    assert calls["kbit_called"] is False
    assert calls["get_peft_called"] is True
    assert peft_model.q_proj.weight.requires_grad is False
    assert peft_model.v_proj.weight.requires_grad is False
    assert counts.trainable_params == 8
    assert counts.total_params == 40


def test_prepare_model_for_lora_runs_kbit_prep_when_quantized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls prepare_model_for_kbit_training before get_peft_model when is_quantized=True."""
    calls = _install_fake_peft(monkeypatch, freeze_base=True, add_adapter_params=True)
    model = _TinyBaseModel()
    lora_cfg = LoraConfig(r=16, alpha=32, dropout=0.05, target_modules=("q_proj", "v_proj"))

    prepare_model_for_lora(model, lora_cfg, is_quantized=True)

    assert calls["kbit_called"] is True
    assert calls["get_peft_called"] is True


def test_prepare_model_for_lora_raises_if_zero_trainable_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raises RuntimeError if PEFT wrapping leaves 0 trainable parameters."""
    _install_fake_peft(monkeypatch, freeze_base=True, add_adapter_params=False)
    model = _TinyBaseModel()
    lora_cfg = LoraConfig(r=16, alpha=32, dropout=0.05, target_modules=("nonexistent_proj",))

    with pytest.raises(RuntimeError, match="0 trainable parameters"):
        prepare_model_for_lora(model, lora_cfg, is_quantized=False)


# ---------------------------------------------------------------------------
# Slice 3: LoRA Training Orchestration
# ---------------------------------------------------------------------------


class _FakeTrainingArguments:
    """Minimal stand-in for transformers.TrainingArguments (5.27.1)."""

    def __init__(self, **kwargs: object) -> None:
        for unsupported in ("warmup_ratio", "save_safetensors"):
            if unsupported in kwargs:
                raise TypeError(
                    f"TrainingArguments.__init__() got an unexpected keyword argument '{unsupported}'"
                )
        self.kwargs = kwargs
        for k, v in kwargs.items():
            setattr(self, k, v)


def _install_fake_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_transformers = SimpleNamespace(
        TrainingArguments=_FakeTrainingArguments,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


def test_tokenize_translation_split_tokenizes_all_examples() -> None:
    """Tokenizes a split of TranslationExample objects into Trainer-compatible dicts."""
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    examples = (
        TranslationExample(
            source="Hello",
            target="नमस्ते",
            prompt="Translate English to Hindi:\nEnglish: Hello\nHindi:",
            text="Translate English to Hindi:\nEnglish: Hello\nHindi: नमस्ते",
        ),
        TranslationExample(
            source="Thank you",
            target="धन्यवाद",
            prompt="Translate English to Hindi:\nEnglish: Thank you\nHindi:",
            text="Translate English to Hindi:\nEnglish: Thank you\nHindi: धन्यवाद",
        ),
    )

    rows = tokenize_translation_split(examples, tok, max_seq_length=24)

    assert len(rows) == 2
    for row in rows:
        assert set(row.keys()) == {"input_ids", "attention_mask", "labels"}
        assert len(row["input_ids"]) == 24
        assert len(row["attention_mask"]) == 24
        assert len(row["labels"]) == 24


def test_build_training_arguments_maps_config_and_precision_accurately(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Maps LoraFineTuneConfig and precision mode to TrainingArguments without silent changes."""
    _install_fake_transformers(monkeypatch)
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_lora_config(repo_root / "configs" / "lora.yaml")

    args = build_training_arguments(cfg, output_dir=tmp_path / "ckpt", precision_mode="4bit")

    assert args.output_dir == str(tmp_path / "ckpt")
    assert args.seed == 42
    assert args.data_seed == 42
    assert args.learning_rate == pytest.approx(0.0002)
    assert args.per_device_train_batch_size == 4
    assert args.per_device_eval_batch_size == 4
    assert args.gradient_accumulation_steps == 4
    assert args.num_train_epochs == 1
    assert args.max_steps == -1
    assert "warmup_ratio" not in args.kwargs
    assert args.warmup_steps == 16
    assert args.weight_decay == pytest.approx(0.01)
    assert args.optim == "paged_adamw_8bit"
    assert args.eval_strategy == "steps"
    assert args.eval_steps == 50
    assert args.save_strategy == "steps"
    assert args.save_steps == 100
    assert args.load_best_model_at_end is True
    assert args.metric_for_best_model == "eval_loss"
    assert args.greater_is_better is False
    assert args.fp16 is True
    assert args.bf16 is False
    assert args.gradient_checkpointing is True
    assert args.remove_unused_columns is False
    assert args.report_to == "none"
    assert "save_safetensors" not in args.kwargs


@pytest.mark.parametrize(
    ("train_dataset_size", "batch_size", "grad_accum", "num_epochs", "max_steps", "warmup_ratio", "expected_warmup_steps"),
    [
        (5000, 4, 4, 1, -1, 0.05, 16),
        (100, 4, 4, 2, -1, 0.05, 1),
        (4, 4, 4, 1, -1, 0.05, 1),
        (5000, 4, 4, 3, 100, 0.05, 5),
        (5000, 4, 4, 1, -1, 0.0, 0),
    ],
)
def test_build_training_arguments_computes_warmup_steps_without_warmup_ratio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    train_dataset_size: int,
    batch_size: int,
    grad_accum: int,
    num_epochs: int,
    max_steps: int,
    warmup_ratio: float,
    expected_warmup_steps: int,
) -> None:
    """Computes warmup_steps from dataset size, batch size, grad accum, and epochs without warmup_ratio."""
    from dataclasses import replace

    _install_fake_transformers(monkeypatch)
    repo_root = Path(__file__).resolve().parent.parent
    base_cfg = load_lora_config(repo_root / "configs" / "lora.yaml")
    cfg = replace(
        base_cfg,
        training=replace(
            base_cfg.training,
            batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            num_epochs=num_epochs,
            max_steps=max_steps,
            warmup_ratio=warmup_ratio,
        ),
    )

    args = build_training_arguments(
        cfg,
        output_dir=tmp_path / "ckpt",
        precision_mode="4bit",
        train_dataset_size=train_dataset_size,
    )

    assert "warmup_ratio" not in args.kwargs
    assert args.warmup_steps == expected_warmup_steps
    assert args.learning_rate == pytest.approx(base_cfg.training.learning_rate)
    assert args.per_device_train_batch_size == batch_size
    assert args.gradient_accumulation_steps == grad_accum
    assert args.num_train_epochs == num_epochs
    assert args.max_steps == max_steps


def test_build_training_arguments_rejects_non_positive_train_dataset_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rejects zero, negative, or boolean train_dataset_size values."""
    _install_fake_transformers(monkeypatch)
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_lora_config(repo_root / "configs" / "lora.yaml")

    for bad_size in (0, -5, True):
        with pytest.raises(ValueError, match="train_dataset_size"):
            build_training_arguments(
                cfg,
                output_dir=tmp_path / "ckpt",
                precision_mode="4bit",
                train_dataset_size=bad_size,
            )


def test_save_training_summary_writes_valid_json(tmp_path: Path) -> None:
    """Creates parent directories and writes machine-readable JSON summary."""
    report_path = tmp_path / "nested" / "reports" / "lora_train_summary.json"
    summary = {"base_model_id": "Qwen/Qwen2.5-0.5B", "trainable_parameters": 1234}

    written = save_training_summary(summary, report_path)

    assert written == report_path
    assert report_path.is_file()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded == summary


def _write_small_lora_yaml(tmp_path: Path, *, quantization_mode: str = "4bit") -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    raw = yaml.safe_load((repo_root / "configs" / "lora.yaml").read_text(encoding="utf-8"))
    raw["model"]["quantization_mode"] = quantization_mode
    raw["data"]["train_size"] = 4
    raw["data"]["val_size"] = 2
    raw["data"]["test_size"] = 2
    raw["data"]["max_seq_length"] = 32
    cfg_path = tmp_path / "lora_small.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return cfg_path


def _mock_cuda_env(monkeypatch: pytest.MonkeyPatch, *, peak_bytes: int = 512 * 1024 * 1024) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "Tesla T4")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(total_memory=16 * (1024**3)),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peak_bytes)


def test_run_lora_training_orchestrates_end_to_end_and_saves_adapter_and_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Runs full orchestration on CPU with fake CUDA/PEFT/Trainer and writes adapter + report."""
    _mock_cuda_env(monkeypatch, peak_bytes=640 * 1024 * 1024)
    _install_fake_peft(monkeypatch, freeze_base=True, add_adapter_params=True)
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr("src.finetune.lora_train.is_bitsandbytes_available", lambda: True)

    cfg_path = _write_small_lora_yaml(tmp_path, quantization_mode="4bit")
    adapter_dir = tmp_path / "adapter"
    report_path = tmp_path / "reports" / "lora_train_summary.json"

    raw_examples = [
        {"translation": {"en": f"Hello sentence {i}", "hi": f"नमस्ते वाक्य {i}"}}
        for i in range(10)
    ]

    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    tok_saved: list[str] = []
    tok.save_pretrained = lambda path: tok_saved.append(str(path))  # type: ignore[attr-defined]

    base_model = _TinyBaseModel()
    trainer_calls: dict[str, object] = {}

    class _FakeTrainer:
        def __init__(self, **kwargs: object) -> None:
            trainer_calls["init_kwargs"] = kwargs
            self.model = kwargs["model"]

        def train(self) -> SimpleNamespace:
            trainer_calls["trained"] = True
            return SimpleNamespace(training_loss=1.2345)

        def evaluate(self) -> dict[str, float]:
            trainer_calls["evaluated"] = True
            return {"eval_loss": 0.9876}

        def save_model(self, output_dir: str) -> None:
            trainer_calls["saved_adapter_dir"] = output_dir
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")

    summary = run_lora_training(
        config_path=cfg_path,
        output_dir=adapter_dir,
        report_path=report_path,
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        trainer_factory=_FakeTrainer,
    )

    assert trainer_calls["trained"] is True
    assert trainer_calls["evaluated"] is True
    assert trainer_calls["saved_adapter_dir"] == str(adapter_dir)
    assert tok_saved == [str(adapter_dir)]
    assert (adapter_dir / "adapter_config.json").is_file()
    assert report_path.is_file()

    assert summary["base_model_id"] == "Qwen/Qwen2.5-0.5B"
    assert summary["total_parameters"] == 40
    assert summary["trainable_parameters"] == 8
    assert summary["trainable_percent"] == pytest.approx(20.0)
    assert summary["train_examples"] == 4
    assert summary["val_examples"] == 2
    assert summary["final_train_loss"] == pytest.approx(1.2345)
    assert summary["final_val_loss"] == pytest.approx(0.9876)
    assert summary["peak_vram_mb"] == pytest.approx(640.0)
    assert summary["precision_mode"] == "4bit"
    assert summary["seed"] == 42
    assert summary["lora_config"]["r"] == 16
    assert summary["training_config"]["gradient_accumulation_steps"] == 4
    assert summary["training_config"]["warmup_ratio"] == pytest.approx(0.05)
    assert summary["training_duration_sec"] >= 0.0

    trainer_args = trainer_calls["init_kwargs"]["args"]
    assert "warmup_ratio" not in trainer_args.kwargs
    assert "save_safetensors" not in trainer_args.kwargs
    assert trainer_args.warmup_steps == 1


def test_run_lora_training_calls_peft_save_pretrained_with_safe_serialization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Calls peft_model.save_pretrained with safe_serialization=True when supported."""
    _mock_cuda_env(monkeypatch)
    _install_fake_peft(monkeypatch, freeze_base=True, add_adapter_params=True)
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr("src.finetune.lora_train.is_bitsandbytes_available", lambda: True)

    cfg_path = _write_small_lora_yaml(tmp_path, quantization_mode="4bit")
    raw_examples = [
        {"translation": {"en": f"Hello sentence {i}", "hi": f"नमस्ते वाक्य {i}"}}
        for i in range(10)
    ]
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    base_model = _TinyBaseModel()
    save_calls: list[tuple[str, bool]] = []

    def _save_pretrained(save_directory: str, *, safe_serialization: bool = False) -> None:
        save_calls.append((save_directory, safe_serialization))

    base_model.save_pretrained = _save_pretrained  # type: ignore[attr-defined]

    class _FakeTrainer:
        def __init__(self, **kwargs: object) -> None:
            pass

        def train(self) -> SimpleNamespace:
            return SimpleNamespace(training_loss=1.0)

        def evaluate(self) -> dict[str, float]:
            return {"eval_loss": 0.9}

        def save_model(self, output_dir: str) -> None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

    adapter_dir = tmp_path / "adapter"
    run_lora_training(
        config_path=cfg_path,
        output_dir=adapter_dir,
        report_path=tmp_path / "report.json",
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        trainer_factory=_FakeTrainer,
    )

    assert save_calls == [(str(adapter_dir), True)]


def test_run_lora_training_calls_peft_save_pretrained_without_safe_serialization_if_unsupported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Falls back to peft_model.save_pretrained(dir) when safe_serialization is absent."""
    _mock_cuda_env(monkeypatch)
    _install_fake_peft(monkeypatch, freeze_base=True, add_adapter_params=True)
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr("src.finetune.lora_train.is_bitsandbytes_available", lambda: True)

    cfg_path = _write_small_lora_yaml(tmp_path, quantization_mode="4bit")
    raw_examples = [
        {"translation": {"en": f"Hello sentence {i}", "hi": f"नमस्ते वाक्य {i}"}}
        for i in range(10)
    ]
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    base_model = _TinyBaseModel()
    save_calls: list[str] = []

    def _save_pretrained(save_directory: str) -> None:
        save_calls.append(save_directory)

    base_model.save_pretrained = _save_pretrained  # type: ignore[attr-defined]

    class _FakeTrainer:
        def __init__(self, **kwargs: object) -> None:
            pass

        def train(self) -> SimpleNamespace:
            return SimpleNamespace(training_loss=1.0)

        def evaluate(self) -> dict[str, float]:
            return {"eval_loss": 0.9}

        def save_model(self, output_dir: str) -> None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)

    adapter_dir = tmp_path / "adapter"
    run_lora_training(
        config_path=cfg_path,
        output_dir=adapter_dir,
        report_path=tmp_path / "report.json",
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        trainer_factory=_FakeTrainer,
    )

    assert save_calls == [str(adapter_dir)]


def test_run_lora_training_fails_fast_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing CUDA raises RuntimeError before loading datasets or models."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg_path = _write_small_lora_yaml(tmp_path)

    with pytest.raises(RuntimeError, match="CUDA GPU not detected"):
        run_lora_training(
            config_path=cfg_path,
            output_dir=tmp_path / "adapter",
            report_path=tmp_path / "report.json",
        )


def test_run_lora_training_never_silently_falls_back_from_4bit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """4-bit mode without bitsandbytes raises unless allow_fp16_fallback=True."""
    _mock_cuda_env(monkeypatch)
    monkeypatch.setattr("src.finetune.lora_train.is_bitsandbytes_available", lambda: False)
    cfg_path = _write_small_lora_yaml(tmp_path, quantization_mode="4bit")

    with pytest.raises(RuntimeError, match="bitsandbytes"):
        run_lora_training(
            config_path=cfg_path,
            output_dir=tmp_path / "adapter",
            report_path=tmp_path / "report.json",
            allow_fp16_fallback=False,
        )


def test_extract_last_logged_train_loss_reads_latest_finite_step_loss() -> None:
    """Extracts the last logged 'loss' entry, ignoring eval/summary/invalid records."""
    trainer = SimpleNamespace(
        state=SimpleNamespace(
            log_history=[
                {"loss": 3.812, "step": 10},
                {"eval_loss": 3.401, "step": 50},
                {"loss": 2.957822, "step": 310},
                {"eval_loss": 2.9443438, "step": 313},
                {"train_loss": 3.101284, "step": 313},
            ]
        )
    )
    assert extract_last_logged_train_loss(trainer) == pytest.approx(2.957822)

    # Skips non-finite or boolean loss entries and falls back to earlier valid entry
    trainer_with_bad_tail = SimpleNamespace(
        state=SimpleNamespace(
            log_history=[
                {"loss": 3.25, "step": 100},
                {"loss": float("nan"), "step": 110},
                {"loss": True, "step": 120},
            ]
        )
    )
    assert extract_last_logged_train_loss(trainer_with_bad_tail) == pytest.approx(3.25)

    assert extract_last_logged_train_loss(SimpleNamespace()) is None
    assert extract_last_logged_train_loss(SimpleNamespace(state=SimpleNamespace(log_history=[]))) is None


def test_run_lora_training_reports_mean_and_last_logged_train_loss_distinctly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Preserves final_train_loss while distinguishing mean_train_loss and last_logged_train_loss."""
    _mock_cuda_env(monkeypatch, peak_bytes=512 * 1024 * 1024)
    _install_fake_peft(monkeypatch, freeze_base=True, add_adapter_params=True)
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr("src.finetune.lora_train.is_bitsandbytes_available", lambda: True)

    cfg_path = _write_small_lora_yaml(tmp_path, quantization_mode="4bit")
    raw_examples = [
        {"translation": {"en": f"Hello sentence {i}", "hi": f"नमस्ते वाक्य {i}"}}
        for i in range(10)
    ]
    tok = FakeTokenizer(eos_token_id=2, pad_token_id=0)
    base_model = _TinyBaseModel()

    class _FakeTrainerWithHistory:
        def __init__(self, **kwargs: object) -> None:
            self.model = kwargs["model"]
            self.state = SimpleNamespace(
                log_history=[
                    {"loss": 3.9, "step": 1},
                    {"loss": 2.957822, "step": 2},
                    {"train_loss": 3.101284, "step": 2},
                ]
            )

        def train(self) -> SimpleNamespace:
            return SimpleNamespace(training_loss=3.101284)

        def evaluate(self) -> dict[str, float]:
            return {"eval_loss": 2.9443438}

        def save_model(self, output_dir: str) -> None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")

    summary = run_lora_training(
        config_path=cfg_path,
        output_dir=tmp_path / "adapter",
        report_path=tmp_path / "reports" / "lora_train_summary.json",
        raw_examples=raw_examples,
        tokenizer=tok,
        base_model=base_model,
        trainer_factory=_FakeTrainerWithHistory,
    )

    assert summary["final_train_loss"] == pytest.approx(3.101284)
    assert summary["mean_train_loss"] == pytest.approx(3.101284)
    assert summary["last_logged_train_loss"] == pytest.approx(2.957822)
