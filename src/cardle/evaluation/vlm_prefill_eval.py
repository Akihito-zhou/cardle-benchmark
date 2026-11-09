"""Evaluate visual-variable prefill outputs against frozen gold labels."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

from cardle.definitions.constants import PREFILL_VARIABLE_KEYS
from cardle.utils.io_utils import read_json, read_jsonl, write_json


def evaluate_vlm_prefill(
    predictions_path: Path,
    gold_dir: Path,
    output_path: Path,
    prediction_field: str = "normalized_prefill",
) -> Dict[str, object]:
    gold_by_sample = _load_gold(gold_dir)
    rows = []
    parse_error_count = 0

    for record in read_jsonl(predictions_path):
        sample_id = str(record["sample_id"])
        gold = gold_by_sample.get(sample_id)
        if gold is None:
            continue
        if record.get("parse_error"):
            parse_error_count += 1
        prediction = record.get(prediction_field, {}) or {}
        rows.append(_evaluate_row(sample_id, prediction, gold))

    summary = _summarize_rows(
        rows=rows,
        predictions_path=predictions_path,
        gold_dir=gold_dir,
        parse_error_count=parse_error_count,
    )
    write_json(output_path, summary)
    return summary


def _load_gold(gold_dir: Path) -> Dict[str, Dict[str, object]]:
    labels = {}
    for path in sorted(gold_dir.glob("*.json")):
        payload = read_json(path)
        labels[str(payload["sample_id"])] = payload
    return labels


def _evaluate_row(
    sample_id: str,
    prediction: Dict[str, object],
    gold: Dict[str, object],
) -> Dict[str, object]:
    pred_vars = prediction.get("gold_variables_prefill", {}) or {}
    gold_vars = gold.get("gold_variables", {}) or {}
    variable_matches = {
        key: pred_vars.get(key) == gold_vars.get(key)
        for key in PREFILL_VARIABLE_KEYS
    }

    pred_primary = _normalize_factors(prediction.get("primary_factors_prefill", []))
    gold_primary = _normalize_factors(gold.get("primary_factors", []))

    return {
        "sample_id": sample_id,
        "gold_scene_type": gold.get("scene_type"),
        "pred_scene_type": prediction.get("scene_type"),
        "scene_type_correct": prediction.get("scene_type") == gold.get("scene_type"),
        "gold_action": gold.get("gold_action"),
        "pred_action": prediction.get("suggested_gold_action"),
        "action_correct": prediction.get("suggested_gold_action") == gold.get("gold_action"),
        "variable_matches": variable_matches,
        "variable_mismatches": {
            key: {
                "gold": gold_vars.get(key),
                "pred": pred_vars.get(key),
            }
            for key, matched in variable_matches.items()
            if not matched
        },
        "primary_factor_f1": _set_f1(pred_primary, gold_primary),
        "primary_factor_exact": set(pred_primary) == set(gold_primary),
        "gold_primary": gold_primary,
        "pred_primary": pred_primary,
    }


def _summarize_rows(
    rows: List[Dict[str, object]],
    predictions_path: Path,
    gold_dir: Path,
    parse_error_count: int,
) -> Dict[str, object]:
    denominator = float(len(rows)) if rows else 1.0
    variable_correct = Counter()
    variable_total = Counter()
    mismatch_counts = Counter()

    for row in rows:
        for key, matched in row["variable_matches"].items():
            variable_total[key] += 1
            if matched:
                variable_correct[key] += 1
            else:
                mismatch_counts[key] += 1

    variable_accuracy = {
        key: variable_correct[key] / float(variable_total[key])
        for key in PREFILL_VARIABLE_KEYS
        if variable_total[key]
    }

    return {
        "predictions_path": str(predictions_path),
        "gold_dir": str(gold_dir),
        "matched_samples": len(rows),
        "parse_error_count": parse_error_count,
        "scene_type_accuracy": sum(row["scene_type_correct"] for row in rows) / denominator,
        "action_accuracy": sum(row["action_correct"] for row in rows) / denominator,
        "primary_factor_f1": sum(row["primary_factor_f1"] for row in rows) / denominator,
        "primary_factor_exact_accuracy": (
            sum(row["primary_factor_exact"] for row in rows) / denominator
        ),
        "variable_accuracy": variable_accuracy,
        "variable_mismatch_counts": dict(sorted(mismatch_counts.items())),
        "rows": rows,
    }


def _normalize_factors(value: Sequence[str] | object) -> List[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value is None:
        return []
    return [str(value)]


def _set_f1(pred: Sequence[str], gold: Sequence[str]) -> float:
    pred_set = set(pred or [])
    gold_set = set(gold or [])
    if not pred_set and not gold_set:
        return 1.0
    true_positive = len(pred_set & gold_set)
    precision = true_positive / float(len(pred_set)) if pred_set else 0.0
    recall = true_positive / float(len(gold_set)) if gold_set else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
