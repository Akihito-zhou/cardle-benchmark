"""Collect formal_v2_trainval results into one consistently named directory."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "artifacts/results/formal_v2_trainval/current"
EXP01_TABLE_DIR = RESULT_DIR / "01_exp01/tables"
EXP02_TABLE_DIR = RESULT_DIR / "02_exp02/tables"
PREFILL_DIR = ROOT / "artifacts/perception/vlm_prefill/formal_v2_trainval"
EXP01_RUN_DIR = RESULT_DIR / "01_exp01/runs"
EXP02_RUN_DIR = RESULT_DIR / "02_exp02/runs"

DATASET_ORDER = {"gold500": 0, "silver1000": 1, "silver_extra_cap8": 2}
VLM_MODELS = ("internvl35_2b", "qwen3vl_2b", "internvl35_8b")
EXP01_SHARED_CONDITIONS = (
    "A0_no_graph_direct_state",
    "A1_structured_only_graph",
)
EXP01_MODEL_CONDITIONS = (
    "A2_flat_graph",
    "A3_layered_graph",
)
EXP02_STANDARD_CONDITIONS = [
    "B2_direct_state",
    "B3_compact_role_graph",
    "B3_lite_role_graph",
    "B4_natural_graph",
    "B5_shuffled_compact_role_graph",
    "B6_contradictory_compact_role_graph",
]


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    EXP01_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    EXP02_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    prefill_rows = collect_prefill_rows()
    exp01_rows = collect_exp01_rows()
    exp02_rows = collect_exp02_rows()

    write_csv(EXP01_TABLE_DIR / "prefill_results.csv", prefill_rows)
    write_csv(EXP01_TABLE_DIR / "exp01_results.csv", exp01_rows)
    write_csv(EXP02_TABLE_DIR / "exp02_results.csv", exp02_rows)
    write_status_md(prefill_rows, exp01_rows, exp02_rows)
    print(RESULT_DIR)
    return 0


def collect_prefill_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for eval_path in sorted(PREFILL_DIR.glob("*.eval.json")):
        dataset = dataset_from_name(eval_path.name)
        if not dataset:
            continue
        model = eval_path.name.removesuffix(f"_{dataset}.eval.json")
        data = read_json(eval_path)
        pred_path = PREFILL_DIR / f"{model}_{dataset}.predictions.jsonl"
        rows.append(
            {
                "experiment": "Exp01",
                "stage": "vlm_prefill",
                "dataset": dataset,
                "model": model,
                "scope": "full",
                "status": "completed",
                "matched_samples": data.get("matched_samples", ""),
                "prediction_lines": count_jsonl(pred_path),
                "parse_error_count": data.get("parse_error_count", ""),
                "scene_type_accuracy": data.get("scene_type_accuracy", ""),
                "action_accuracy": data.get("action_accuracy", ""),
                "primary_factor_f1": data.get("primary_factor_f1", ""),
                "primary_factor_exact_accuracy": data.get(
                    "primary_factor_exact_accuracy", ""
                ),
                "artifact": rel(eval_path),
            }
        )

    # Include generated prediction files that do not yet have eval summaries.
    evaluated = {(row["model"], row["dataset"]) for row in rows}
    for pred_path in sorted(PREFILL_DIR.glob("*.predictions.jsonl")):
        dataset = dataset_from_name(pred_path.name)
        if not dataset:
            continue
        model = pred_path.name.removesuffix(f"_{dataset}.predictions.jsonl")
        if (model, dataset) in evaluated:
            continue
        ids, bad_json = jsonl_sample_ids(pred_path)
        rows.append(
            {
                "experiment": "Exp01",
                "stage": "vlm_prefill",
                "dataset": dataset,
                "model": model,
                "scope": "full",
                "status": "predictions_only",
                "matched_samples": "",
                "prediction_lines": len(ids) + bad_json,
                "unique_sample_ids": len(set(ids)),
                "duplicate_sample_ids": len(ids) - len(set(ids)),
                "bad_json": bad_json,
                "artifact": rel(pred_path),
            }
        )
    return sorted(rows, key=lambda row: sort_key(row))


def collect_exp01_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for exp_dir in sorted(EXP01_RUN_DIR.glob("exp01_formal_v2_trainval_*")):
        summary_path = exp_dir / "summary.json"
        if not summary_path.exists():
            continue
        dataset = dataset_from_name(exp_dir.name)
        if not dataset:
            continue
        summary = read_json(summary_path)
        for variant in summary.get("variant_summaries", []) or []:
            variant_id = str(variant.get("variant_id", ""))
            model = model_from_exp01_variant(variant_id, exp_dir.name)
            condition = condition_from_variant(variant_id)
            rows.append(
                {
                    "experiment": "Exp01",
                    "stage": "graph_construction",
                    "dataset": dataset,
                    "model": model,
                    "condition": condition,
                    "variant_id": variant_id,
                    "legacy_variant_id": legacy_variant_id(variant_id),
                    "scope": "full",
                    "status": "completed"
                    if variant.get("sample_count")
                    else ("skipped" if variant.get("skipped") else "unknown"),
                    "sample_count": variant.get("sample_count", ""),
                    "gold_action_accuracy": variant.get("gold_action_accuracy", ""),
                    "factor_value_accuracy": variant.get("factor_value_accuracy", ""),
                    "factor_extraction_f1": variant.get("factor_extraction_f1", ""),
                    "primary_factor_accuracy": variant.get("primary_factor_accuracy", ""),
                    "intervention_variable_f1": variant.get(
                        "intervention_variable_f1", ""
                    ),
                    "graph_completeness": variant.get("graph_completeness", ""),
                    "action_path_f1": variant.get("action_path_f1", ""),
                    "action_path_exact": variant.get("action_path_exact", ""),
                    "mean_node_count": variant.get("mean_node_count", ""),
                    "mean_edge_count": variant.get("mean_edge_count", ""),
                    "artifact": rel(exp_dir / variant_id / "summary.json"),
                }
            )
    return sorted(dedupe_exp01_rows(rows), key=lambda row: sort_key(row))


def dedupe_exp01_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    best_by_key: Dict[tuple, Dict[str, object]] = {}
    for row in rows:
        key = (row.get("dataset"), row.get("model"), row.get("condition"))
        current = best_by_key.get(key)
        if current is None or exp01_row_priority(row) > exp01_row_priority(current):
            best_by_key[key] = row
    return list(best_by_key.values())


def exp01_row_priority(row: Dict[str, object]) -> tuple:
    artifact = str(row.get("artifact", ""))
    return (
        1 if row.get("status") == "completed" else 0,
        1 if "matrix_20260521" in artifact else 0,
        1 if not row.get("legacy_variant_id") else 0,
        artifact,
    )


def collect_exp02_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for exp_dir in sorted(EXP02_RUN_DIR.glob("exp02_formal_v2_trainval_*")):
        dataset = dataset_from_name(exp_dir.name)
        if not dataset:
            continue
        exp_scope = "bidirectional" if "bidirectional" in exp_dir.name else "full"
        summary_path = exp_dir / "summary.json"
        if summary_path.exists():
            summary = read_json(summary_path)
            for condition in summary.get("condition_summaries", []) or []:
                condition_id = str(condition.get("condition_id", ""))
                if not condition_id.startswith(("B0_", "B1_")):
                    continue
                rows.append(
                    {
                        "experiment": "Exp02",
                        "stage": "counterfactual_reasoning",
                        "dataset": dataset,
                        "model": "rule_engine",
                        "condition": condition_id,
                        "scope": exp_scope,
                        "prediction_field": "rule_output",
                        "status": "completed",
                        "record_count": condition.get("record_count", ""),
                        "sample_count": condition.get("sample_count", ""),
                        "counterfactual_action_accuracy": condition.get(
                            "counterfactual_action_accuracy", ""
                        ),
                        "intervention_effect_accuracy": condition.get(
                            "intervention_effect_accuracy", ""
                        ),
                        "consequence_type_accuracy": condition.get(
                            "consequence_type_accuracy", ""
                        ),
                        "changed_factor_accuracy": condition.get(
                            "changed_factor_accuracy", ""
                        ),
                        "preservation_accuracy": condition.get(
                            "preservation_accuracy", ""
                        ),
                        "artifact": rel(exp_dir / condition_id / "summary.json"),
                    }
                )

        for eval_path in sorted(exp_dir.glob("B*/eval_*.json")):
            parsed = parse_exp02_eval_name(eval_path.name)
            if not parsed:
                continue
            data = read_json(eval_path)
            family_metrics = exp02_family_metrics(data)
            condition = eval_path.parent.name
            scope = parsed["scope"] if exp_scope == "full" else exp_scope
            rows.append(
                {
                    "experiment": "Exp02",
                    "stage": "counterfactual_reasoning",
                    "dataset": dataset,
                    "model": parsed["model"],
                    "condition": condition,
                    "scope": scope,
                    "prediction_field": parsed["prediction_field"],
                    "status": "completed",
                    "record_count": data.get("record_count", ""),
                    "sample_count": data.get("sample_count", ""),
                    "prediction_coverage": data.get("prediction_coverage", ""),
                    "parse_error_count": data.get("parse_error_count", ""),
                    "format_repaired_count": data.get("format_repaired_count", ""),
                    "counterfactual_action_accuracy": data.get(
                        "counterfactual_action_accuracy", ""
                    ),
                    "intervention_effect_accuracy": data.get(
                        "intervention_effect_accuracy", ""
                    ),
                    "consequence_type_accuracy": data.get(
                        "consequence_type_accuracy", ""
                    ),
                    "changed_factor_accuracy": data.get("changed_factor_accuracy", ""),
                    "changed_factor_f1": data.get("changed_factor_f1", ""),
                    "preservation_accuracy": data.get("preservation_accuracy", ""),
                    "preserved_factor_f1": data.get("preserved_factor_f1", ""),
                    "intervention_localization_accuracy": data.get(
                        "intervention_localization_accuracy", ""
                    ),
                    "ego_action_delta_consistency": data.get(
                        "ego_action_delta_consistency", ""
                    ),
                    "graph_gate_following_accuracy": data.get(
                        "graph_gate_following_accuracy", ""
                    ),
                    "causal_trace_accuracy": data.get("causal_trace_accuracy", ""),
                    **family_metrics,
                    "artifact": rel(eval_path),
                }
            )
    return sorted(rows, key=lambda row: sort_key(row))


def write_status_md(
    prefill_rows: List[Dict[str, object]],
    exp01_rows: List[Dict[str, object]],
    exp02_rows: List[Dict[str, object]],
) -> None:
    lines = [
        "# Formal V2 Trainval Result Status",
        "",
        "Unified result directory for paper-facing and diagnostic runs.",
        "",
        "## Files",
        "",
        "- `01_exp01/tables/prefill_results.csv`: VLM prefill evaluation and prediction-only status.",
        "- `01_exp01/tables/exp01_results.csv`: Exp01 graph-construction summaries.",
        "- `02_exp02/tables/exp02_results.csv`: Exp02 counterfactual-reasoning summaries.",
        "- `03_exp03/tables/exp03_results.csv`: Exp03 advice-generation summary index.",
        "- `04_exp04/tables/`: Exp04 cross-experiment validation and human-review tables.",
        "- `04_exp04/ui/`: Exp04 visual review UI and portable offline bundle.",
        "",
        "## Current Matrix",
        "",
        "### Exp01 Prefill",
        "",
    ]
    lines.extend(
        markdown_table(
            compact_rows(
                prefill_rows,
                [
                    "dataset",
                    "model",
                    "status",
                    "matched_samples",
                    "prediction_lines",
                    "action_accuracy",
                    "primary_factor_f1",
                ],
            )
        )
    )
    lines.extend(["", "### Exp01 Graph Construction", ""])
    lines.extend(
        markdown_table(
            compact_rows(
                exp01_rows,
                [
                    "dataset",
                    "model",
                    "condition",
                    "status",
                    "sample_count",
                    "gold_action_accuracy",
                    "factor_value_accuracy",
                    "primary_factor_accuracy",
                    "action_path_f1",
                ],
            )
        )
    )
    lines.extend(["", "### Exp02 Counterfactual Reasoning", ""])
    exp02_display = [
        row
        for row in exp02_rows
        if row.get("scope") == "full"
        and row.get("prediction_field") in {"normalized", "rule_output"}
    ]
    lines.extend(
        markdown_table(
            compact_rows(
                exp02_display,
                [
                    "dataset",
                    "model",
                    "condition",
                    "status",
                    "record_count",
                    "counterfactual_action_accuracy",
                    "intervention_effect_accuracy",
                    "graph_gate_following_accuracy",
                ],
            )
        )
    )
    missing = expected_missing(prefill_rows, exp01_rows, exp02_rows)
    lines.extend(["", "## Missing / Incomplete", ""])
    if missing:
        lines.extend(f"- {item}" for item in missing)
    else:
        lines.append("- None.")
    lines.append("")
    (RESULT_DIR / "STATUS.md").write_text("\n".join(lines), encoding="utf-8")


def expected_missing(
    prefill_rows: List[Dict[str, object]],
    exp01_rows: List[Dict[str, object]],
    exp02_rows: List[Dict[str, object]],
) -> List[str]:
    missing: List[str] = []
    prefill_done = {
        (row.get("dataset"), row.get("model"))
        for row in prefill_rows
        if row.get("status") == "completed"
    }
    exp01_done = {
        (row.get("dataset"), row.get("model"), row.get("condition"))
        for row in exp01_rows
        if row.get("status") == "completed"
    }
    exp02_done = {
        (row.get("dataset"), row.get("model"), row.get("condition"))
        for row in exp02_rows
        if row.get("scope") == "full"
        and row.get("prediction_field") == "normalized"
        and row.get("status") == "completed"
    }
    for dataset in DATASET_ORDER:
        for model in VLM_MODELS:
            if (dataset, model) not in prefill_done:
                missing.append(f"Exp01 prefill missing or incomplete: {dataset} / {model}")
            for condition in EXP01_MODEL_CONDITIONS:
                if (dataset, model, condition) not in exp01_done:
                    missing.append(
                        f"Exp01 graph result missing: {dataset} / {model} / {condition}"
                    )
        for condition in EXP01_SHARED_CONDITIONS:
            if (dataset, "shared_baseline", condition) not in exp01_done:
                missing.append(f"Exp01 shared baseline missing: {dataset} / {condition}")
        for model in VLM_MODELS:
            for condition in EXP02_STANDARD_CONDITIONS:
                if (dataset, model, condition) not in exp02_done:
                    missing.append(f"Exp02 full normalized missing: {dataset} / {model} / {condition}")
    return missing


def parse_exp02_eval_name(filename: str) -> Dict[str, str] | None:
    match = re.fullmatch(r"eval_(.+)_(normalized|raw_prediction)\.json", filename)
    if not match:
        return None
    label = match.group(1)
    prediction_field = match.group(2)
    scope = "full"
    smoke = re.search(r"_smoke\d+$", label)
    if smoke:
        scope = smoke.group(0).lstrip("_")
        label = label[: smoke.start()]
    return {
        "model": label,
        "scope": scope,
        "prediction_field": prediction_field,
    }


def exp02_family_metrics(data: Dict[str, object]) -> Dict[str, object]:
    per_intervention_type = dict(data.get("per_intervention_type", {}) or {})
    per_expected_effect = dict(data.get("per_expected_effect", {}) or {})
    if not per_expected_effect:
        per_expected_effect = summarize_exp02_rows_by_field(
            data.get("rows", []) or [],
            field="expected_effect",
        )
    causal_action_change = dict(per_intervention_type.get("causal_action_change", {}) or {})
    nuisance_or_context = dict(
        per_intervention_type.get("nuisance_or_context_preservation", {}) or {}
    )
    must_change = dict(per_expected_effect.get("must_change", {}) or {})
    must_keep = dict(per_expected_effect.get("must_keep", {}) or {})
    return {
        "causal_action_change_count": causal_action_change.get("record_count", ""),
        "causal_action_change_action_accuracy": causal_action_change.get(
            "action_accuracy", ""
        ),
        "causal_action_change_effect_accuracy": causal_action_change.get(
            "effect_accuracy", ""
        ),
        "nuisance_or_context_count": nuisance_or_context.get("record_count", ""),
        "nuisance_or_context_action_accuracy": nuisance_or_context.get(
            "action_accuracy", ""
        ),
        "nuisance_or_context_effect_accuracy": nuisance_or_context.get(
            "effect_accuracy", ""
        ),
        "must_change_count": must_change.get("record_count", ""),
        "must_change_action_accuracy": must_change.get("action_accuracy", ""),
        "must_change_effect_accuracy": must_change.get("effect_accuracy", ""),
        "must_keep_count": must_keep.get("record_count", ""),
        "must_keep_action_accuracy": must_keep.get("action_accuracy", ""),
        "must_keep_effect_accuracy": must_keep.get("effect_accuracy", ""),
    }


def summarize_exp02_rows_by_field(rows: Iterable[object], field: str) -> Dict[str, object]:
    totals: Dict[str, Dict[str, float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = str(row.get(field, "unknown"))
        bucket = totals.setdefault(
            key,
            {
                "record_count": 0,
                "present": 0,
                "action_correct": 0,
                "effect_correct": 0,
                "consequence_correct": 0,
                "parse_error_count": 0,
            },
        )
        bucket["record_count"] += 1
        bucket["present"] += int(row.get("prediction_present", 0) or 0)
        bucket["action_correct"] += int(row.get("action_correct", 0) or 0)
        bucket["effect_correct"] += int(row.get("effect_correct", 0) or 0)
        bucket["consequence_correct"] += int(row.get("consequence_correct", 0) or 0)
        bucket["parse_error_count"] += int(row.get("parse_error", 0) or 0)
    output: Dict[str, object] = {}
    for key, counts in totals.items():
        denominator = float(counts["record_count"]) or 1.0
        output[key] = {
            "record_count": int(counts["record_count"]),
            "coverage": counts["present"] / denominator,
            "action_accuracy": counts["action_correct"] / denominator,
            "effect_accuracy": counts["effect_correct"] / denominator,
            "consequence_accuracy": counts["consequence_correct"] / denominator,
            "parse_error_count": int(counts["parse_error_count"]),
        }
    return output


def compact_rows(rows: Iterable[Dict[str, object]], columns: List[str]) -> List[Dict[str, object]]:
    return [{column: row.get(column, "") for column in columns} for row in rows]


def markdown_table(rows: List[Dict[str, object]]) -> List[str]:
    if not rows:
        return ["No rows."]
    columns = list(rows[0])
    output = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        output.append(
            "| "
            + " | ".join(format_value(row.get(column, "")) for column in columns)
            + " |"
        )
    return output


def format_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def dataset_from_name(name: str) -> str:
    if "silver_extra_cap8" in name:
        return "silver_extra_cap8"
    if "gold500" in name:
        return "gold500"
    if "silver1000" in name:
        return "silver1000"
    return ""


def model_from_exp01_variant(variant_id: str, exp_dir_name: str = "") -> str:
    if variant_id.startswith(("A0_", "A1_")):
        return "shared_baseline"
    if "__" in variant_id:
        prefix, _condition = variant_id.split("__", 1)
        if prefix in VLM_MODELS:
            return prefix
    if "internvl35_2b" in variant_id:
        return "internvl35_2b"
    if "internvl35_8b" in variant_id:
        return "internvl35_8b"
    if "qwen3vl_2b" in variant_id:
        return "qwen3vl_2b"
    if "qwen3vl2b" in exp_dir_name:
        return "qwen3vl_2b"
    if "internvl35_8b" in exp_dir_name:
        return "internvl35_8b"
    if "internvl35_2b" in exp_dir_name:
        return "internvl35_2b"
    if "exp01_formal_v2_trainval_" in exp_dir_name and (
        "gold500_20260511" in exp_dir_name
        or "silver1000_20260511" in exp_dir_name
    ):
        return "internvl35_2b"
    return "unknown"


def condition_from_variant(variant_id: str) -> str:
    if "__" in variant_id:
        _model, condition = variant_id.split("__", 1)
        return condition
    if variant_id.startswith("A0_"):
        return "A0_no_graph_direct_state"
    if variant_id.startswith("A1_"):
        return "A1_structured_only_graph"
    if "flat_graph" in variant_id:
        return "A2_flat_graph"
    if "layered_graph" in variant_id:
        return "A3_layered_graph"
    return variant_id


def legacy_variant_id(variant_id: str) -> str:
    if "__" in variant_id:
        return ""
    if variant_id.startswith(("A0_", "A1_")):
        return ""
    if "internvl35_2b" in variant_id or "qwen3vl_2b" in variant_id or "internvl35_8b" in variant_id:
        return variant_id
    return ""


def read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def jsonl_sample_ids(path: Path) -> tuple[List[str], int]:
    sample_ids: List[str] = []
    bad_json = 0
    if not path.exists():
        return sample_ids, bad_json
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            sample_id = record.get("sample_id")
            if not sample_id and isinstance(record.get("sample"), dict):
                sample_id = record["sample"].get("sample_id")
            sample_ids.append(str(sample_id or ""))
    return sample_ids, bad_json


def sort_key(row: Dict[str, object]) -> tuple:
    return (
        DATASET_ORDER.get(str(row.get("dataset", "")), 99),
        str(row.get("experiment", "")),
        str(row.get("model", "")),
        str(row.get("condition", "")),
        str(row.get("scope", "")),
        str(row.get("prediction_field", "")),
    )


def rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
