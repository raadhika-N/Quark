"""CPU unit tests for T-12: categorized error analysis tooling."""

import json
from pathlib import Path
import sys

import pytest

from src.eval.error_analysis import (
    analyze_prediction_record,
    compute_sentence_chrf,
    detect_repetition,
    load_predictions_jsonl,
    main,
    run_error_analysis,
    select_failure_candidates,
)


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def _sample_record(
    example_id: int,
    *,
    source: str = "Hello world",
    reference: str = "नमस्ते दुनिया",
    base_prediction: str = "नमस्ते",
    finetuned_prediction: str = "नमस्ते दुनिया",
) -> dict[str, object]:
    return {
        "example_id": example_id,
        "source": source,
        "reference": reference,
        "base_prediction": base_prediction,
        "finetuned_prediction": finetuned_prediction,
    }


def test_load_predictions_jsonl_reads_valid_records(tmp_path: Path) -> None:
    jsonl_path = _write_jsonl(
        tmp_path / "preds.jsonl",
        [_sample_record(0), _sample_record(1, source="Good morning", reference="सुप्रभात")],
    )

    records = load_predictions_jsonl(jsonl_path)

    assert len(records) == 2
    assert records[0]["example_id"] == 0
    assert records[1]["source"] == "Good morning"


def test_load_predictions_jsonl_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_predictions_jsonl(tmp_path / "missing.jsonl")


def test_load_predictions_jsonl_rejects_empty_file(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("\n   \n", encoding="utf-8")

    with pytest.raises(ValueError, match="no prediction records"):
        load_predictions_jsonl(empty_path)


def test_load_predictions_jsonl_rejects_malformed_json(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text("{not valid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_predictions_jsonl(bad_path)


@pytest.mark.parametrize("missing_key", ["example_id", "source", "reference", "base_prediction", "finetuned_prediction"])
def test_load_predictions_jsonl_rejects_missing_required_keys(
    tmp_path: Path,
    missing_key: str,
) -> None:
    rec = _sample_record(0)
    del rec[missing_key]
    bad_path = _write_jsonl(tmp_path / "missing_key.jsonl", [rec])

    with pytest.raises(ValueError, match=missing_key):
        load_predictions_jsonl(bad_path)


def test_load_predictions_jsonl_rejects_invalid_field_types(tmp_path: Path) -> None:
    bad_id = _sample_record(0)
    bad_id["example_id"] = True  # bool is a subclass of int in Python
    bad_path = _write_jsonl(tmp_path / "bad_id.jsonl", [bad_id])

    with pytest.raises(ValueError, match="example_id"):
        load_predictions_jsonl(bad_path)


def test_load_predictions_jsonl_rejects_non_object_and_duplicate_ids(tmp_path: Path) -> None:
    non_obj_path = tmp_path / "non_obj.jsonl"
    non_obj_path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_predictions_jsonl(non_obj_path)

    dup_path = _write_jsonl(tmp_path / "dup.jsonl", [_sample_record(4), _sample_record(4)])
    with pytest.raises(ValueError, match="duplicate"):
        load_predictions_jsonl(dup_path)


def test_compute_sentence_chrf_orders_exact_match_above_mismatch() -> None:
    exact = compute_sentence_chrf("नमस्ते दुनिया", "नमस्ते दुनिया")
    partial = compute_sentence_chrf("नमस्ते भारत", "नमस्ते दुनिया")
    empty = compute_sentence_chrf("", "नमस्ते दुनिया")

    assert exact == pytest.approx(100.0, abs=1e-4)
    assert 0.0 < partial < exact
    assert empty == 0.0


def test_detect_repetition_flags_loops_and_ignores_normal_text() -> None:
    assert detect_repetition("उनके बाद उनके बाद उनके बाद उनके बाद") is True
    assert detect_repetition("के लिए अपने राज्यों के लिए अपने राज्यों के लिए अपने राज्यों") is True
    assert detect_repetition("foo foo foo foo foo") is True
    assert detect_repetition("foo, foo, foo, foo") is True

    assert detect_repetition("यह एक सामान्य हिंदी वाक्य है।") is False
    assert detect_repetition("धीरे धीरे से चलना चाहिए।") is False
    assert detect_repetition("") is False


def test_analyze_prediction_record_flags_replacement_char_empty_repetition_and_length() -> None:
    rep_and_trunc = analyze_prediction_record(
        _sample_record(
            7,
            reference="यह एक बहुत लंबा संदर्भ वाक्य है जो अनुवाद की तुलना के लिए है।",
            finetuned_prediction="उनके बाद उनके बाद उनके बाद उनके बाद\ufffd",
        )
    )
    assert rep_and_trunc["has_replacement_char"] is True
    assert rep_and_trunc["has_repetition"] is True
    assert rep_and_trunc["is_empty"] is False
    assert "replacement_char" in rep_and_trunc["tags"]
    assert "repetition" in rep_and_trunc["tags"]
    assert rep_and_trunc["length_ratio"] > 0.0

    empty_rec = analyze_prediction_record(
        _sample_record(
            8,
            reference="दो भागों का एक संयुक्त वाद्य यंत्र",
            finetuned_prediction="   ",
        )
    )
    assert empty_rec["is_empty"] is True
    assert empty_rec["chrf_score"] == 0.0
    assert empty_rec["length_ratio"] == 0.0
    assert "empty" in empty_rec["tags"]

    short_rec = analyze_prediction_record(
        _sample_record(
            9,
            reference="यह एक बहुत लंबा संदर्भ वाक्य है जो अनुवाद की तुलना के लिए है।",
            finetuned_prediction="हाँ",
        )
    )
    assert "severe_length_mismatch" in short_rec["tags"]


def test_select_failure_candidates_sorts_worst_first_deterministically() -> None:
    records = [
        _sample_record(10, reference="नमस्ते दुनिया", finetuned_prediction="नमस्ते दुनिया"),  # exact (100)
        _sample_record(5, reference="नमस्ते दुनिया", finetuned_prediction=""),  # empty (0)
        _sample_record(2, reference="नमस्ते दुनिया", finetuned_prediction="   "),  # empty (0), lower id
        _sample_record(8, reference="नमस्ते दुनिया", finetuned_prediction="नमस्ते भारत"),  # partial
    ]

    summary, candidates = select_failure_candidates(records, top_n=3)

    assert [c["example_id"] for c in candidates] == [2, 5, 8]
    assert candidates[0]["chrf_score"] <= candidates[1]["chrf_score"] <= candidates[2]["chrf_score"]
    assert summary["total_examples"] == 4
    assert summary["empty_count"] == 2
    assert summary["exact_match_count"] == 1
    assert summary["selected_count"] == 3


def test_select_failure_candidates_validates_top_n() -> None:
    records = [_sample_record(0)]

    with pytest.raises(ValueError, match="top_n"):
        select_failure_candidates(records, top_n=0)

    with pytest.raises(ValueError, match="top_n"):
        select_failure_candidates(records, top_n=True)


def test_run_error_analysis_and_cli_export_deterministic_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = _write_jsonl(
        tmp_path / "preds.jsonl",
        [
            _sample_record(0, reference="दो भागों का एक संयुक्त वाद्य यंत्र", finetuned_prediction="नमस्ते\ufffd"),
            _sample_record(1, reference="नमस्ते दुनिया", finetuned_prediction="नमस्ते दुनिया"),
            _sample_record(
                2,
                reference="अभयारण्य का क्षेत्रफल 50 वर्ग किलोमीटर है।",
                finetuned_prediction="उनके बाद उनके बाद उनके बाद उनके बाद",
            ),
        ],
    )
    out_a = tmp_path / "out_a.json"
    out_b = tmp_path / "out_b.json"

    result = run_error_analysis(input_path=input_path, output_path=out_a, top_n=2)
    assert out_a.is_file()
    assert result["summary"]["total_examples"] == 3
    assert result["summary"]["replacement_char_count"] == 1
    assert result["summary"]["repetition_count"] == 1
    assert len(result["candidates"]) == 2

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "error_analysis",
            "--input-path",
            str(input_path),
            "--output-path",
            str(out_b),
            "--top-n",
            "2",
        ],
    )
    main()

    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")
