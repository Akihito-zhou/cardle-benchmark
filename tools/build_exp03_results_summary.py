"""Build Exp03 summary artifacts for the current formal-v2 result index."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "artifacts/results/formal_v2_trainval/current"
RUN_DIR = RESULT_ROOT / "03_exp03/runs"
OUTPUT_DIR = RESULT_ROOT / "03_exp03/tables"

METRIC_FIELDS = (
    "record_count",
    "prediction_coverage",
    "parse_error_count",
    "action_mention_accuracy",
    "advice_action_consistency",
    "primary_factor_f1",
    "primary_factor_exact_accuracy",
    "contextual_factor_f1",
    "contextual_factor_exact_accuracy",
    "causal_chain_completeness",
    "counterfactual_sentence_accuracy",
    "unsupported_factor_rate",
    "graph_contradiction_rate",
)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect_rows()
    write_csv(OUTPUT_DIR / "exp03_results.csv", rows)
    write_run_summaries()
    write_readme(rows)
    summary = {
        "row_count": len(rows),
        "runs": dict(Counter(row["run_id"] for row in rows)),
        "run_kinds": dict(Counter(row["run_kind"] for row in rows)),
        "conditions": dict(Counter(row["condition_id"] for row in rows)),
        "models": dict(Counter(row["model"] for row in rows)),
        "outputs": {
            "results": rel(OUTPUT_DIR / "exp03_results.csv"),
            "readme": rel(OUTPUT_DIR / "README.md"),
        },
        "raw_run_root": rel(RUN_DIR),
    }
    (OUTPUT_DIR / "exp03_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def collect_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for eval_path in sorted(
        RUN_DIR.glob("exp03_formal_v2_trainval_*/*/eval_*_raw_prediction.json")
    ):
        run_dir = eval_path.parents[1]
        summary_path = run_dir / "summary.json"
        # Some runs (e.g. the C5/CoT/few-shot baseline batch) ship a
        # build_audit.json instead of a per-condition summary.json and are
        # scored by their own table builders; index their eval rows anyway.
        run_summary = read_json(summary_path) if summary_path.exists() else {}
        condition_id = eval_path.parent.name
        condition_summary = condition_summary_for(run_summary, condition_id)
        eval_data = read_json(eval_path)
        row: dict[str, Any] = {
            "run_id": run_dir.name,
            "run_kind": run_kind(run_dir.name),
            "dataset": dataset_from_run(run_dir.name),
            "condition_id": condition_id,
            "condition_family": condition_summary.get("condition_family", ""),
            "condition_description": condition_summary.get("condition_description", ""),
            "model": model_from_eval_name(eval_path.name),
            "eval_label": eval_label(eval_path.name),
            "sample_count": condition_summary.get("sample_count", ""),
            "run_summary_artifact": rel(run_dir / "summary.json"),
            "eval_artifact": rel(eval_path),
        }
        for field in METRIC_FIELDS:
            row[field] = eval_data.get(field, "")
        rows.append(row)
    return rows


def write_run_summaries() -> None:
    for run_dir in sorted(RUN_DIR.glob("exp03_formal_v2_trainval_*")):
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        target = OUTPUT_DIR / f"{run_kind(run_dir.name)}_run_summary.json"
        data = read_json(summary_path)
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_readme(rows: list[dict[str, Any]]) -> None:
    run_lines = [
        f"- `{run_id}`: {count} condition/model evaluation rows."
        for run_id, count in sorted(Counter(row["run_id"] for row in rows).items())
    ]
    content = """# Exp03 Result Summary

This directory contains the result-index view of Exp03. The full raw
predictions, records, per-condition summaries, and evaluation JSON files are
stored under `artifacts/results/formal_v2_trainval/current/03_exp03/runs/`.

Exp03 was not missing from the project; it was missing from the consolidated
tables layer. The generated `exp03_results.csv` bridges that gap by indexing
the available Exp03 smoke, formal30, and full gold500 evaluations in one table.

## Files

- `exp03_results.csv`: one row per run, condition, and evaluated model label.
- `exp03_summary.json`: compact inventory of indexed runs, conditions, and
  models.
- `full_gold500_run_summary.json`, `formal30_run_summary.json`, and
  `smoke_run_summary.json`: copied run-level summaries for the main Exp03
  runs.

## Indexed Runs

"""
    content += "\n".join(run_lines)
    content += "\n"
    (OUTPUT_DIR / "README.md").write_text(content, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def condition_summary_for(run_summary: dict[str, Any], condition_id: str) -> dict[str, Any]:
    for item in run_summary.get("condition_summaries", []) or []:
        if item.get("condition_id") == condition_id:
            return item
    return {}


def run_kind(run_id: str) -> str:
    if "_full_" in run_id:
        return "full_gold500"
    if "_smoke_" in run_id:
        return "smoke"
    return "formal30"


def dataset_from_run(run_id: str) -> str:
    for dataset in ("gold500", "silver1000", "silver_extra_cap8"):
        if dataset in run_id:
            return dataset
    return ""


def model_from_eval_name(name: str) -> str:
    label = eval_label(name)
    known_models = (
        "internvl35_8b",
        "internvl35_2b",
        "qwen3vl_8b",
        "qwen3vl_2b",
        "llava_ov_7b",
        "gemma3_12b",
        "varco2_14b",
        "oracle",
    )
    for model in known_models:
        if label == model or label.startswith(f"{model}_"):
            return model
    return label.split("_", 1)[0]


def eval_label(name: str) -> str:
    if name.startswith("eval_"):
        name = name[len("eval_") :]
    suffix = "_raw_prediction.json"
    if name.endswith(suffix):
        name = name[: -len(suffix)]
    return name


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
