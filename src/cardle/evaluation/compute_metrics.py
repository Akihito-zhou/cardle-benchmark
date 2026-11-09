#!/usr/bin/env python3
"""Deterministic metric computation for CARDLE experiments.

This module lives under `src/` because it is shared library code. Command-line
usage should go through the package CLI layer so that experiments, smoke tests,
and notebooks all reuse the same evaluator implementation.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from cardle.utils.io_utils import write_json, write_jsonl


def read_records(path: Path) -> List[dict]:
    if path.suffix.lower() == ".jsonl":
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
        return records

    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, list):
            raise ValueError("JSON input must be a list of sample objects.")
        return obj

    raise ValueError(f"Unsupported input format: {path.suffix}")


def _safe_div(num: float, den: float) -> float:
    return 0.0 if den == 0 else num / den


def _set_f1(pred: Sequence[str], gold: Sequence[str]) -> float:
    p = set(pred or [])
    g = set(gold or [])
    if not p and not g:
        return 1.0
    tp = len(p & g)
    precision = _safe_div(tp, len(p))
    recall = _safe_div(tp, len(g))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa = set(a or [])
    sb = set(b or [])
    union = sa | sb
    if not union:
        return 1.0
    return len(sa & sb) / len(union)


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0

    f1_sum = 0.0
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        f1_sum += f1

    return f1_sum / len(labels)


def compute_metrics(records: Iterable[dict]) -> Dict[str, object]:
    y_true: List[str] = []
    y_pred: List[str] = []
    af_scores: List[float] = []
    rca_scores: List[float] = []
    cec_flags: List[int] = []

    iss_num: Dict[str, int] = defaultdict(int)
    iss_den: Dict[str, int] = defaultdict(int)

    diagnostics: List[dict] = []
    total_interventions = 0

    for sample in records:
        sid = sample.get("id", "")
        gold_action = sample.get("gold_action")
        pred_action = sample.get("pred_action")
        if gold_action is None or pred_action is None:
            raise ValueError(f"Sample {sid!r} missing gold_action/pred_action.")

        y_true.append(gold_action)
        y_pred.append(pred_action)

        af = _set_f1(sample.get("pred_factors", []), sample.get("gold_factors", []))
        af_scores.append(af)

        sample_diag = {
            "id": sid,
            "gold_action": gold_action,
            "pred_action": pred_action,
            "action_correct": int(gold_action == pred_action),
            "af": af,
            "interventions": [],
        }

        for iv in sample.get("interventions", []):
            total_interventions += 1
            variable = iv.get("variable", "__unknown__")
            expected_effect = iv.get("expected_effect")
            pred_cf_action = iv.get("pred_cf_action")

            if pred_cf_action is None:
                raise ValueError(
                    f"Sample {sid!r} intervention missing pred_cf_action."
                )

            observed_change = int(pred_cf_action != pred_action)

            cec = None
            if expected_effect in {"must_change", "must_keep"}:
                target_change = int(expected_effect == "must_change")
                cec = int(observed_change == target_change)
                cec_flags.append(cec)

            if expected_effect == "must_change":
                iss_den[variable] += 1
                iss_num[variable] += observed_change

            expected_changed = iv.get("expected_changed_factors")
            if expected_changed is None:
                expected_changed = [] if variable == "__unknown__" else [variable]
            pred_changed = iv.get("pred_changed_factors")
            if pred_changed is not None:
                rca = _jaccard(pred_changed, expected_changed)
                rca_scores.append(rca)
            else:
                rca = None

            sample_diag["interventions"].append(
                {
                    "variable": variable,
                    "expected_effect": expected_effect,
                    "pred_cf_action": pred_cf_action,
                    "observed_change": observed_change,
                    "cec": cec,
                    "rca": rca,
                }
            )

        diagnostics.append(sample_diag)

    action_accuracy = _safe_div(
        sum(1 for t, p in zip(y_true, y_pred) if t == p), len(y_true)
    )
    action_macro_f1 = _macro_f1(y_true, y_pred)
    af_mean = _safe_div(sum(af_scores), len(af_scores))
    cec_mean = _safe_div(sum(cec_flags), len(cec_flags))
    rca_mean = _safe_div(sum(rca_scores), len(rca_scores))

    iss_per_variable = {
        var: _safe_div(iss_num[var], iss_den[var]) for var in sorted(iss_den)
    }
    iss_macro = (
        _safe_div(sum(iss_per_variable.values()), len(iss_per_variable))
        if iss_per_variable
        else 0.0
    )

    summary = {
        "num_samples": len(y_true),
        "num_interventions": total_interventions,
        "num_cec_items": len(cec_flags),
        "num_rca_items": len(rca_scores),
        "E1_action_accuracy": action_accuracy,
        "E1_action_macro_f1": action_macro_f1,
        "CEC": cec_mean,
        "ISS_macro": iss_macro,
        "ISS_per_variable": iss_per_variable,
        "RCA": rca_mean,
        "AF": af_mean,
    }
    return {"summary": summary, "diagnostics": diagnostics}


def run_metric_evaluation(
    input_path: Path,
    output_path: Path,
    diagnostics_path: Path | None = None,
) -> Dict[str, object]:
    """Compute metrics and persist the shared summary/diagnostics artifacts."""

    result = compute_metrics(read_records(input_path))
    write_json(output_path, result["summary"])
    if diagnostics_path is not None:
        write_jsonl(diagnostics_path, result["diagnostics"])
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute CARDLE metrics.")
    parser.add_argument("--input", required=True, help="Path to JSON/JSONL input.")
    parser.add_argument("--output", required=True, help="Path to summary JSON output.")
    parser.add_argument(
        "--diagnostics",
        default="",
        help="Optional path to JSONL diagnostics output.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    diagnostics_path = Path(args.diagnostics) if args.diagnostics else None
    result = run_metric_evaluation(
        input_path=Path(args.input),
        output_path=Path(args.output),
        diagnostics_path=diagnostics_path,
    )

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
