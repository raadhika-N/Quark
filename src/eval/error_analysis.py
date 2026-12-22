"""Offline CPU error analysis for T-12 translation predictions."""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import sacrebleu

_REQUIRED_TEXT_FIELDS = ("source", "reference", "base_prediction", "finetuned_prediction")
_CHRF_METRIC = sacrebleu.metrics.CHRF()


def load_predictions_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate prediction records from a JSONL file."""
    jsonl_path = Path(path)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {jsonl_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {jsonl_path}: {exc}") from exc

            if not isinstance(parsed, dict):
                raise ValueError(f"Line {line_num} of {jsonl_path} must be a JSON object")

            example_id = parsed.get("example_id")
            if isinstance(example_id, bool) or not isinstance(example_id, int):
                raise ValueError(
                    f"Line {line_num} of {jsonl_path} has invalid 'example_id': {example_id!r}"
                )
            if example_id in seen_ids:
                raise ValueError(
                    f"Line {line_num} of {jsonl_path} has duplicate 'example_id': {example_id}"
                )
            seen_ids.add(example_id)

            for field in _REQUIRED_TEXT_FIELDS:
                if field not in parsed or not isinstance(parsed[field], str):
                    raise ValueError(
                        f"Line {line_num} of {jsonl_path} missing or non-string field {field!r}"
                    )

            records.append(parsed)

    if not records:
        raise ValueError(f"File contains no prediction records: {jsonl_path}")
    return records


def compute_sentence_chrf(prediction: str, reference: str) -> float:
    """Compute sentence-level chrF score (0-100) for a single prediction."""
    pred = prediction.strip()
    ref = reference.strip()
    if not pred or not ref:
        return 0.0
    return float(_CHRF_METRIC.sentence_score(pred, [ref]).score)


def detect_repetition(text: str, *, min_ngram: int = 3, min_repeats: int = 3) -> bool:
    """Detect degenerate phrase or token repetition loops in generated text."""
    tokens = [tok.strip(".,;:!?\"'()[]{}।") for tok in text.split()]
    tokens = [tok for tok in tokens if tok]
    if len(tokens) < min_repeats:
        return False

    # Check consecutive repeating n-grams (handles 1-word, 2-word, and longer loops).
    max_n = min(6, len(tokens) // 2)
    for n in range(1, max_n + 1):
        required = 4 if n == 1 else min_repeats
        for start in range(n):
            run_len = 1
            for idx in range(start + n, len(tokens) - n + 1, n):
                if tokens[idx : idx + n] == tokens[idx - n : idx]:
                    run_len += 1
                    if run_len >= required:
                        return True
                else:
                    run_len = 1

    # Check non-consecutive repeated multi-word n-grams.
    if len(tokens) >= min_ngram:
        counts = Counter(
            tuple(tokens[i : i + min_ngram]) for i in range(len(tokens) - min_ngram + 1)
        )
        if any(count >= min_repeats for count in counts.values()):
            return True

    return False


def analyze_prediction_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Compute sentence chrF, length ratio, and heuristic failure tags for one record."""
    ft_pred = record["finetuned_prediction"]
    ref = record["reference"]

    ft_stripped = ft_pred.strip()
    ref_stripped = ref.strip()

    is_empty = len(ft_stripped) == 0
    has_replacement_char = "\ufffd" in ft_pred
    has_repetition = detect_repetition(ft_pred)
    chrf_score = round(compute_sentence_chrf(ft_pred, ref), 4)

    pred_char_len = len(ft_stripped)
    ref_char_len = len(ref_stripped)
    length_ratio = round(pred_char_len / ref_char_len, 4) if ref_char_len > 0 else 0.0

    tags: list[str] = []
    if is_empty:
        tags.append("empty")
    if has_replacement_char:
        tags.append("replacement_char")
    if has_repetition:
        tags.append("repetition")
    if not is_empty and ref_char_len > 0 and (length_ratio < 0.3 or length_ratio > 2.5):
        tags.append("severe_length_mismatch")

    return {
        "example_id": record["example_id"],
        "source": record["source"],
        "reference": ref,
        "base_prediction": record["base_prediction"],
        "finetuned_prediction": ft_pred,
        "chrf_score": chrf_score,
        "is_empty": is_empty,
        "has_replacement_char": has_replacement_char,
        "has_repetition": has_repetition,
        "pred_char_len": pred_char_len,
        "ref_char_len": ref_char_len,
        "length_ratio": length_ratio,
        "tags": tags,
    }


def select_failure_candidates(
    records: Sequence[Mapping[str, Any]],
    *,
    top_n: int = 30,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score all records, compute aggregate stats, and return the worst top_n deterministically."""
    if not records:
        raise ValueError("records must contain at least one prediction")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError(f"top_n must be an int >= 1, got {top_n!r}")

    analyzed = [analyze_prediction_record(rec) for rec in records]
    analyzed.sort(key=lambda item: (item["chrf_score"], item["example_id"]))

    tag_counts: Counter[str] = Counter()
    for item in analyzed:
        tag_counts.update(item["tags"])

    selected = analyzed[: min(top_n, len(analyzed))]
    total = len(analyzed)
    summary = {
        "total_examples": total,
        "selected_count": len(selected),
        "mean_chrf": round(sum(item["chrf_score"] for item in analyzed) / total, 4),
        "empty_count": sum(1 for item in analyzed if item["is_empty"]),
        "replacement_char_count": sum(1 for item in analyzed if item["has_replacement_char"]),
        "repetition_count": sum(1 for item in analyzed if item["has_repetition"]),
        "exact_match_count": sum(
            1
            for item in analyzed
            if item["finetuned_prediction"].strip() == item["reference"].strip()
        ),
        "tag_counts": dict(sorted(tag_counts.items())),
    }
    return summary, selected


def run_error_analysis(
    input_path: str | Path = "reports/task_eval_predictions.jsonl",
    output_path: str | Path = "reports/error_analysis_candidates.json",
    *,
    top_n: int = 30,
) -> dict[str, Any]:
    """Load predictions, run error analysis, and write deterministic JSON output."""
    records = load_predictions_jsonl(input_path)
    summary, candidates = select_failure_candidates(records, top_n=top_n)
    payload = {
        "summary": {
            **summary,
            "input_path": str(input_path),
            "top_n": top_n,
        },
        "candidates": candidates,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return payload


def main() -> None:
    """CLI entrypoint for offline error analysis candidate export."""
    parser = argparse.ArgumentParser(description="Export categorized failure candidates from task_eval JSONL")
    parser.add_argument(
        "--input-path",
        type=str,
        default="reports/task_eval_predictions.jsonl",
        help="Path to task_eval_predictions.jsonl",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="reports/error_analysis_candidates.json",
        help="Path to write ranked failure candidates JSON",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="Number of worst-scoring examples to export",
    )
    args = parser.parse_args()
    payload = run_error_analysis(
        input_path=args.input_path,
        output_path=args.output_path,
        top_n=args.top_n,
    )
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
