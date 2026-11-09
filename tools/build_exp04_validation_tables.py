"""Build Exp04 robustness and human-alignment scaffold tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from collections import Counter, defaultdict
from math import sqrt
from typing import Dict, Iterable, List, Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "artifacts/results/formal_v2_trainval/current"
RESULT_DIR = RESULT_ROOT / "04_exp04/tables"
EXP01_RUN_DIR = RESULT_ROOT / "01_exp01/runs"
EXP02_RUN_DIR = RESULT_ROOT / "02_exp02/runs"
EXP03_RUN_DIR = RESULT_ROOT / "03_exp03/runs"


LITERATURE_METRIC_DEFINITIONS = [
    {
        "metric_id": "E1_ACTION_AGREEMENT",
        "metric_name": "action / decision agreement",
        "evaluation_dimension": "ground-truth agreement",
        "reference_anchor": (
            "Nauta2022From; Kadir2023Evaluation; DriveLM/DriveGPT4/"
            "Reason2Drive driving-reasoning benchmarks"
        ),
        "formula": (
            "Exp01 action_correct; Exp02 counterfactual action_correct; "
            "Exp03 natural_language_advice_consistency."
        ),
        "interpretation": "Higher means the graph/counterfactual/advice output matches the expected action.",
        "ci_method": "wilson",
    },
    {
        "metric_id": "CEC_COUNTERFACTUAL_VALIDITY",
        "metric_name": "counterfactual explanation consistency",
        "evaluation_dimension": "counterfactual validity",
        "reference_anchor": "Pearl2009Causality; Guidotti2022Counterfactual; SAFE/SVCE/OCTET",
        "formula": (
            "Exp02 action_correct AND effect_correct; Exp03 C3 "
            "counterfactual_sentence_correct AND no graph_contradiction."
        ),
        "interpretation": "Higher means the what-if output follows the expected intervention result.",
        "ci_method": "wilson",
    },
    {
        "metric_id": "ISS_MUST_CHANGE_SENSITIVITY",
        "metric_name": "must-change intervention sensitivity",
        "evaluation_dimension": "sensitivity / intervention response",
        "reference_anchor": (
            "Guidotti2022Counterfactual; Pearl2009Causality; "
            "counterfactual-driving references in cardle_reference_matrix.csv"
        ),
        "formula": (
            "On expected_effect=must_change rows: Exp02 action_correct AND "
            "effect_correct AND ego_action_delta_consistent; Exp03 C3 "
            "natural_language_advice_consistency AND counterfactual_sentence_correct."
        ),
        "interpretation": "Higher means the output responds correctly when the intervention should change action.",
        "ci_method": "wilson",
    },
    {
        "metric_id": "RCA_CAUSAL_ALIGNMENT",
        "metric_name": "rationale causal alignment",
        "evaluation_dimension": "faithfulness",
        "reference_anchor": "Nauta2022From; Kadir2023Evaluation; Zheng2024F-Fidelity",
        "formula": (
            "Exp01 action_path_f1; Exp02 causal_trace_correct; Exp03 "
            "causal_chain_completeness gated to 0 when graph_contradiction "
            "or unsupported factors are present."
        ),
        "interpretation": "Higher means the stated rationale follows the graph/trace evidence, not only the final action.",
        "ci_method": "mean_only",
    },
    {
        "metric_id": "AF_FACTOR_GROUNDING",
        "metric_name": "factor grounding overlap",
        "evaluation_dimension": "factual grounding / hallucination control",
        "reference_anchor": "Nauta2022From; Kadir2023Evaluation; DriveLM; Reason2Drive",
        "formula": (
            "Exp01 mean(factor_extraction_f1, intervention_variable_f1); "
            "Exp02 mean(changed_factor_f1, preserved_factor_f1); "
            "Exp03 mean(primary_factor_f1, contextual_factor_f1)."
        ),
        "interpretation": "Higher means the explanation uses the expected causal/factual factors.",
        "ci_method": "mean_only",
    },
    {
        "metric_id": "NLU_ADVICE_USABILITY",
        "metric_name": "natural-language advice usability proxy",
        "evaluation_dimension": "plausibility / user usefulness",
        "reference_anchor": "Nauta2022From; Kadir2023Evaluation; LingoQA; NLE-DM; DriveGPT4",
        "formula": (
            "Exp03 driver_advice_quality_proxy when present; otherwise "
            "human_readable_advice AND not label_only_advice."
        ),
        "interpretation": "Higher means the advice is readable, action-consistent, and not schema leakage.",
        "ci_method": "wilson",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Exp04 validation scaffold tables from Exp02/Exp03 artifacts."
    )
    parser.add_argument(
        "--output-dir",
        default=str(RESULT_DIR),
        help="Directory for Exp04 CSV/JSON outputs.",
    )
    parser.add_argument(
        "--packet-size",
        type=int,
        default=100,
        help="Maximum rows in the human-alignment packet.",
    )
    args = parser.parse_args()

    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exp01_rows = collect_exp01_sample_rows()
    exp02_rows = collect_exp02_sample_rows()
    exp03_rows = collect_exp03_sample_rows()
    unified_rows = exp01_rows + exp02_rows + exp03_rows
    ranking_rows = build_ranking_reversal_candidates(exp01_rows, exp02_rows, exp03_rows)
    robustness_rows = build_robustness_summary(unified_rows)
    literature_metric_rows = build_literature_metric_summary(unified_rows)
    metric_manifest_rows = build_literature_metric_manifest()
    taxonomy_rows = build_failure_taxonomy(ranking_rows)
    packet_rows = build_human_packet(ranking_rows, args.packet_size)
    review_sheet_rows = build_human_review_sheet(packet_rows)

    write_csv(output_dir / "exp04_unified_evaluation_index.csv", unified_rows)
    write_csv(output_dir / "exp04_ranking_reversal_candidates.csv", ranking_rows)
    write_csv(output_dir / "exp04_robustness_summary.csv", robustness_rows)
    write_csv(output_dir / "exp04_literature_metric_manifest.csv", metric_manifest_rows)
    write_csv(output_dir / "exp04_literature_grounded_metrics.csv", literature_metric_rows)
    write_csv(output_dir / "exp04_failure_taxonomy.csv", taxonomy_rows)
    write_csv(output_dir / "exp04_human_alignment_packet.csv", packet_rows)
    write_csv(output_dir / "exp04_human_alignment_review_sheet.csv", review_sheet_rows)
    by_experiment = Counter(str(row.get("experiment", "")) for row in unified_rows)
    summary = {
        "exp01_sample_rows": len(exp01_rows),
        "exp02_sample_rows": len(exp02_rows),
        "exp03_sample_rows": len(exp03_rows),
        "unified_rows": len(unified_rows),
        "ranking_reversal_candidates": len(ranking_rows),
        "robustness_summary_rows": len(robustness_rows),
        "literature_metric_rows": len(literature_metric_rows),
        "failure_taxonomy_rows": len(taxonomy_rows),
        "human_packet_rows": len(packet_rows),
        "human_review_sheet_rows": len(review_sheet_rows),
        "unified_rows_by_experiment": dict(sorted(by_experiment.items())),
        "outputs": {
            "unified_index": rel(output_dir / "exp04_unified_evaluation_index.csv"),
            "ranking_reversal_candidates": rel(
                output_dir / "exp04_ranking_reversal_candidates.csv"
            ),
            "robustness_summary": rel(output_dir / "exp04_robustness_summary.csv"),
            "literature_metric_manifest": rel(
                output_dir / "exp04_literature_metric_manifest.csv"
            ),
            "literature_grounded_metrics": rel(
                output_dir / "exp04_literature_grounded_metrics.csv"
            ),
            "failure_taxonomy": rel(output_dir / "exp04_failure_taxonomy.csv"),
            "human_alignment_packet": rel(output_dir / "exp04_human_alignment_packet.csv"),
            "human_alignment_review_sheet": rel(
                output_dir / "exp04_human_alignment_review_sheet.csv"
            ),
        },
    }
    (output_dir / "exp04_validation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def collect_exp01_sample_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for summary_path in sorted(
        EXP01_RUN_DIR.glob("exp01_formal_v2_trainval_*_matrix_20260521/*/summary.json")
    ):
        dataset = dataset_from_name(summary_path.parts[-3])
        if not dataset:
            continue
        variant = summary_path.parts[-2]
        model, condition = exp01_model_condition(variant)
        data = read_json(summary_path)
        for row in data.get("gold_metric_rows", []) or []:
            sample_id = str(row.get("sample_id", ""))
            rows.append(
                {
                    "experiment": "Exp01",
                    "dataset": dataset,
                    "split": "",
                    "model": model,
                    "condition": condition,
                    "sample_id": sample_id,
                    "record_id": f"{dataset}::{variant}::{sample_id}",
                    "action_type": row.get("gold_action", ""),
                    "scene_type": row.get("scene_type", ""),
                    "primary_sampling_stratum": row.get("primary_sampling_stratum", ""),
                    "intervention_variable": "",
                    "expected_effect": "",
                    "metric_primary": row.get("action_correct", ""),
                    "metric_secondary": row.get("action_path_f1", ""),
                    "factor_value_accuracy": row.get("factor_value_accuracy", ""),
                    "primary_factor_accuracy": row.get("primary_factor_accuracy", ""),
                    "intervention_variable_f1": row.get("intervention_variable_f1", ""),
                    "graph_completeness": row.get("graph_completeness", ""),
                    "E1_ACTION_AGREEMENT": row.get("action_correct", ""),
                    "RCA_CAUSAL_ALIGNMENT": row.get("action_path_f1", ""),
                    "AF_FACTOR_GROUNDING": mean_metric_fields(
                        row.get("factor_extraction_f1"),
                        row.get("intervention_variable_f1"),
                    ),
                    "failure_signal": exp01_failure_signal(row),
                    "artifact": rel(summary_path),
                }
            )
    return rows


def collect_exp02_sample_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for eval_path in sorted(
        EXP02_RUN_DIR.glob("exp02_formal_v2_trainval_*/*/eval_*_raw_prediction.json")
    ):
        dataset = dataset_from_name(eval_path.parts[-3])
        if not dataset:
            continue
        condition = eval_path.parts[-2]
        model = model_from_eval_name(eval_path.name)
        data = read_json(eval_path)
        for row in data.get("rows", []) or []:
            rows.append(
                {
                    "experiment": "Exp02",
                    "dataset": dataset,
                    "split": "",
                    "model": model,
                    "condition": condition,
                    "sample_id": row.get("sample_id", ""),
                    "record_id": row.get("record_id", ""),
                    "action_type": row.get("expected_cf_action", ""),
                    "scene_type": "",
                    "primary_sampling_stratum": "",
                    "intervention_variable": row.get("intervention_variable", ""),
                    "expected_effect": row.get("expected_effect", ""),
                    "metric_primary": row.get("action_correct", ""),
                    "metric_secondary": row.get("causal_trace_correct", ""),
                    "E1_ACTION_AGREEMENT": row.get("action_correct", ""),
                    "CEC_COUNTERFACTUAL_VALIDITY": binary_all(
                        row.get("action_correct"),
                        row.get("effect_correct"),
                    ),
                    "ISS_MUST_CHANGE_SENSITIVITY": exp02_must_change_sensitivity(row),
                    "RCA_CAUSAL_ALIGNMENT": row.get("causal_trace_correct", ""),
                    "AF_FACTOR_GROUNDING": mean_metric_fields(
                        row.get("changed_factor_f1"),
                        row.get("preserved_factor_f1"),
                    ),
                    "failure_signal": exp02_failure_signal(row),
                    "artifact": rel(eval_path),
                }
            )
    return rows


def collect_exp03_sample_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for eval_path in sorted(
        EXP03_RUN_DIR.glob("exp03_formal_v2_trainval_*/*/eval_*_raw_prediction.json")
    ):
        dataset = dataset_from_name(eval_path.parts[-3])
        if not dataset:
            dataset = "gold500" if "gold500" in eval_path.parts[-3] else ""
        condition = eval_path.parts[-2]
        model = model_from_eval_name(eval_path.name)
        data = read_json(eval_path)
        for row in data.get("rows", []) or []:
            rows.append(
                {
                    "experiment": "Exp03",
                    "dataset": dataset,
                    "split": row.get("split", ""),
                    "model": model,
                    "condition": condition,
                    "sample_id": row.get("sample_id", ""),
                    "record_id": row.get("record_id", ""),
                    "action_type": row.get("expected_action", ""),
                    "scene_type": row.get("scene_type", ""),
                    "primary_sampling_stratum": "",
                    "intervention_variable": row.get("intervention_variable", ""),
                    "expected_effect": row.get("expected_effect", ""),
                    "metric_primary": exp03_metric_primary(row),
                    "metric_secondary": row.get("causal_chain_completeness", ""),
                    "E1_ACTION_AGREEMENT": exp03_metric_primary(row),
                    "CEC_COUNTERFACTUAL_VALIDITY": exp03_counterfactual_validity(
                        row, condition
                    ),
                    "ISS_MUST_CHANGE_SENSITIVITY": exp03_must_change_sensitivity(
                        row, condition
                    ),
                    "RCA_CAUSAL_ALIGNMENT": exp03_rationale_alignment(row),
                    "AF_FACTOR_GROUNDING": mean_metric_fields(
                        row.get("primary_factor_f1"),
                        row.get("contextual_factor_f1"),
                    ),
                    "NLU_ADVICE_USABILITY": exp03_advice_usability(row),
                    "failure_signal": exp03_failure_signal(row, condition),
                    "artifact": rel(eval_path),
                }
            )
    return rows


def build_ranking_reversal_candidates(
    exp01_rows: List[Dict[str, object]],
    exp02_rows: List[Dict[str, object]],
    exp03_rows: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    candidates: List[Dict[str, object]] = []
    for row in exp01_rows:
        if str(row.get("failure_signal", "")):
            candidates.append(
                {
                    **row,
                    "candidate_source": "exp01_graph_failure",
                    "candidate_reason": row["failure_signal"],
                }
            )
    for row in exp02_rows:
        if str(row.get("failure_signal", "")):
            candidates.append(
                {
                    **row,
                    "candidate_source": "exp02_causal_failure",
                    "candidate_reason": row["failure_signal"],
                }
            )
    for row in exp03_rows:
        if str(row.get("failure_signal", "")):
            candidates.append(
                {
                    **row,
                    "candidate_source": "exp03_advice_failure",
                    "candidate_reason": row["failure_signal"],
                }
            )
    return sorted(
        candidates,
        key=lambda row: (
            str(row.get("experiment", "")),
            str(row.get("dataset", "")),
            str(row.get("model", "")),
            str(row.get("condition", "")),
            str(row.get("sample_id", "")),
        ),
    )


def build_human_packet(
    ranking_rows: List[Dict[str, object]],
    packet_size: int,
) -> List[Dict[str, object]]:
    packet: List[Dict[str, object]] = []
    seen_records: set[str] = set()
    buckets: Dict[tuple[str, str, str, str], List[Dict[str, object]]] = {}
    for row in ranking_rows:
        key = (
            str(row.get("experiment", "")),
            str(row.get("model", "")),
            str(row.get("condition", "")),
            str(row.get("candidate_reason", "")),
        )
        buckets.setdefault(key, []).append(row)
    bucket_order_by_experiment: Dict[str, List[tuple[str, str, str, str]]] = defaultdict(list)
    for key in sorted(buckets):
        bucket_order_by_experiment[key[0]].append(key)
    bucket_positions = {experiment: 0 for experiment in bucket_order_by_experiment}
    experiment_order = sorted(bucket_order_by_experiment)
    while len(packet) < packet_size:
        added = False
        for experiment in experiment_order:
            keys = bucket_order_by_experiment[experiment]
            if not keys:
                continue
            attempts = 0
            while attempts < len(keys):
                position = bucket_positions[experiment] % len(keys)
                bucket_positions[experiment] += 1
                attempts += 1
                key = keys[position]
                bucket = buckets.get(key, [])
                if not bucket:
                    continue
                row = bucket.pop(0)
                added = True
                record_key = (
                    f"{row.get('record_id')}::{row.get('experiment')}::"
                    f"{row.get('model')}::{row.get('condition')}"
                )
                if record_key in seen_records:
                    continue
                seen_records.add(record_key)
                packet.append(human_packet_row(row, len(packet) + 1))
                break
            if len(packet) >= packet_size:
                break
        if not added:
            break
    return packet


def build_human_review_sheet(packet_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for packet_row in packet_rows:
        experiment = str(packet_row.get("experiment", ""))
        artifact_row = lookup_artifact_row(packet_row)
        enriched: Dict[str, object] = {
            "review_id": packet_row.get("review_id", ""),
            "experiment": experiment,
            "dataset": packet_row.get("dataset", ""),
            "model": packet_row.get("model", ""),
            "condition": packet_row.get("condition", ""),
            "sample_id": packet_row.get("sample_id", ""),
            "record_id": packet_row.get("record_id", ""),
            "scene_type": packet_row.get("scene_type", ""),
            "action_type": packet_row.get("action_type", ""),
            "intervention_variable": packet_row.get("intervention_variable", ""),
            "expected_effect": packet_row.get("expected_effect", ""),
            "automatic_metric_primary": packet_row.get("automatic_metric_primary", ""),
            "automatic_metric_secondary": packet_row.get("automatic_metric_secondary", ""),
            "candidate_source": packet_row.get("candidate_source", ""),
            "candidate_reason": packet_row.get("candidate_reason", ""),
            "artifact": packet_row.get("artifact", ""),
        }
        if experiment == "Exp01":
            enriched.update(exp01_review_fields(artifact_row))
        elif experiment == "Exp02":
            enriched.update(exp02_review_fields(artifact_row))
        elif experiment == "Exp03":
            enriched.update(exp03_review_fields(artifact_row))
        enriched.update(
            {
                "human_correctness": "",
                "human_usefulness": "",
                "human_causal_faithfulness": "",
                "review_notes": "",
            }
        )
        rows.append({key: cell(value) for key, value in enriched.items()})
    return rows


def lookup_artifact_row(packet_row: Dict[str, object]) -> Dict[str, object]:
    artifact = ROOT / str(packet_row.get("artifact", ""))
    if not artifact.exists():
        return {}
    data = read_json(artifact)
    experiment = str(packet_row.get("experiment", ""))
    sample_id = str(packet_row.get("sample_id", ""))
    record_id = str(packet_row.get("record_id", ""))
    if experiment == "Exp01":
        for row in data.get("gold_metric_rows", []) or []:
            if str(row.get("sample_id", "")) == sample_id:
                return row
    for row in data.get("rows", []) or []:
        if str(row.get("record_id", "")) == record_id:
            return row
    return {}


def exp01_review_fields(row: Dict[str, object]) -> Dict[str, object]:
    return {
        "gold_action": row.get("gold_action", ""),
        "pred_action": row.get("pred_action", ""),
        "primary_sampling_stratum": row.get("primary_sampling_stratum", ""),
        "factor_value_accuracy": row.get("factor_value_accuracy", ""),
        "factor_extraction_f1": row.get("factor_extraction_f1", ""),
        "primary_factor_accuracy": row.get("primary_factor_accuracy", ""),
        "intervention_variable_f1": row.get("intervention_variable_f1", ""),
        "action_path_f1": row.get("action_path_f1", ""),
        "action_path_exact": row.get("action_path_exact", ""),
        "mismatch_flags": row.get("mismatch_flags", ""),
    }


def exp02_review_fields(row: Dict[str, object]) -> Dict[str, object]:
    return {
        "expected_cf_action": row.get("expected_cf_action", ""),
        "pred_cf_action": row.get("pred_cf_action", ""),
        "pred_effect": row.get("pred_effect", ""),
        "expected_consequence_type": row.get("expected_consequence_type", ""),
        "pred_consequence_type": row.get("pred_consequence_type", ""),
        "expected_changed_factors": row.get("expected_changed_factors", ""),
        "pred_changed_factors": row.get("pred_changed_factors", ""),
        "changed_factor_f1": row.get("changed_factor_f1", ""),
        "preserved_factor_f1": row.get("preserved_factor_f1", ""),
        "intervention_localization_correct": row.get(
            "intervention_localization_correct", ""
        ),
        "ego_action_delta_consistent": row.get("ego_action_delta_consistent", ""),
        "graph_gate_following_correct": row.get("graph_gate_following_correct", ""),
        "causal_trace_correct": row.get("causal_trace_correct", ""),
    }


def exp03_review_fields(row: Dict[str, object]) -> Dict[str, object]:
    return {
        "expected_action": row.get("expected_action", ""),
        "mentioned_action": row.get("mentioned_action", ""),
        "expected_cf_action": row.get("expected_cf_action", ""),
        "advice_text": row.get("advice_text", ""),
        "natural_language_advice_consistency": exp03_metric_primary(row),
        "human_readable_advice": exp03_human_readable_advice(row),
        "label_only_advice": exp03_label_only_advice(row),
        "advice_word_count": exp03_advice_word_count(row),
        "causal_reasoning_steps": row.get("causal_reasoning_steps", ""),
        "failure_layer": row.get("failure_layer", exp03_failure_layer(row)),
        "failure_layer_detail": row.get(
            "failure_layer_detail", exp03_failure_layer_detail(row)
        ),
        "model_layer_localization": row.get("model_layer_localization", ""),
        "model_layer_localization_rationale": row.get(
            "model_layer_localization_rationale", ""
        ),
        "causal_chain_completeness": row.get("causal_chain_completeness", ""),
        "counterfactual_sentence": row.get("counterfactual_sentence", ""),
        "counterfactual_sentence_correct": row.get(
            "counterfactual_sentence_correct", ""
        ),
        "unsupported_factors": row.get("unsupported_factors", ""),
        "unsupported_factor_count": row.get("unsupported_factor_count", ""),
        "graph_contradiction": row.get("graph_contradiction", ""),
        "ignored_nonfactor_items": row.get("ignored_nonfactor_items", ""),
    }


def build_robustness_summary(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    group_specs: List[tuple[str, Sequence[str]]] = [
        ("dataset_model_condition", ("experiment", "dataset", "model", "condition")),
        (
            "split_model_condition",
            ("experiment", "dataset", "split", "model", "condition"),
        ),
        (
            "scene_type",
            ("experiment", "dataset", "model", "condition", "scene_type"),
        ),
        (
            "action_type",
            ("experiment", "dataset", "model", "condition", "action_type"),
        ),
        (
            "expected_effect",
            ("experiment", "dataset", "model", "condition", "expected_effect"),
        ),
        (
            "intervention_variable",
            (
                "experiment",
                "dataset",
                "model",
                "condition",
                "intervention_variable",
            ),
        ),
    ]
    summaries: List[Dict[str, object]] = []
    for group_type, dimensions in group_specs:
        buckets: Dict[tuple[str, ...], List[Dict[str, object]]] = defaultdict(list)
        for row in rows:
            key = tuple(str(row.get(dimension, "")) for dimension in dimensions)
            if is_empty_group_key(group_type, dimensions, key):
                continue
            buckets[key].append(row)
        for key, group_rows in sorted(buckets.items()):
            primary_values = [
                value
                for value in (to_float(row.get("metric_primary")) for row in group_rows)
                if value is not None
            ]
            secondary_values = [
                value
                for value in (to_float(row.get("metric_secondary")) for row in group_rows)
                if value is not None
            ]
            failure_count = sum(1 for row in group_rows if str(row.get("failure_signal", "")))
            primary_mean = mean(primary_values)
            ci_low, ci_high = wilson_ci(primary_values)
            summary: Dict[str, object] = {
                "group_type": group_type,
                "n": len(group_rows),
                "metric_primary_n": len(primary_values),
                "metric_primary_mean": format_float(primary_mean),
                "metric_primary_ci_low": format_float(ci_low),
                "metric_primary_ci_high": format_float(ci_high),
                "metric_secondary_n": len(secondary_values),
                "metric_secondary_mean": format_float(mean(secondary_values)),
                "failure_count": failure_count,
                "failure_rate": format_float(failure_count / len(group_rows)),
            }
            for dimension, value in zip(dimensions, key):
                summary[dimension] = value
            summaries.append(summary)
    return summaries


def build_literature_metric_manifest() -> List[Dict[str, object]]:
    return [dict(row) for row in LITERATURE_METRIC_DEFINITIONS]


def build_literature_metric_summary(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    definitions = {
        str(row["metric_id"]): row for row in LITERATURE_METRIC_DEFINITIONS
    }
    group_specs: List[tuple[str, Sequence[str]]] = [
        ("condition", ("experiment", "dataset", "model", "condition")),
        (
            "split",
            ("experiment", "dataset", "split", "model", "condition"),
        ),
        (
            "scene_type",
            ("experiment", "dataset", "model", "condition", "scene_type"),
        ),
        (
            "intervention_variable",
            (
                "experiment",
                "dataset",
                "model",
                "condition",
                "intervention_variable",
            ),
        ),
    ]
    summaries: List[Dict[str, object]] = []
    for metric_id, definition in definitions.items():
        metric_rows = [
            row for row in rows if to_float(row.get(metric_id)) is not None
        ]
        for group_type, dimensions in group_specs:
            if metric_id != "ISS_MUST_CHANGE_SENSITIVITY" and group_type == "intervention_variable":
                continue
            buckets: Dict[tuple[str, ...], List[Dict[str, object]]] = defaultdict(list)
            for row in metric_rows:
                key = tuple(str(row.get(dimension, "")) for dimension in dimensions)
                if is_empty_literature_metric_group(group_type, key):
                    continue
                buckets[key].append(row)
            for key, group_rows in sorted(buckets.items()):
                values = [
                    value
                    for value in (to_float(row.get(metric_id)) for row in group_rows)
                    if value is not None
                ]
                ci_low, ci_high = (
                    wilson_ci(values)
                    if definition.get("ci_method") == "wilson"
                    else (None, None)
                )
                summary: Dict[str, object] = {
                    "metric_id": metric_id,
                    "metric_name": definition["metric_name"],
                    "evaluation_dimension": definition["evaluation_dimension"],
                    "reference_anchor": definition["reference_anchor"],
                    "group_type": group_type,
                    "n": len(values),
                    "mean": format_float(mean(values)),
                    "ci_low": format_float(ci_low),
                    "ci_high": format_float(ci_high),
                    "formula": definition["formula"],
                    "interpretation": definition["interpretation"],
                }
                for dimension, value in zip(dimensions, key):
                    summary[dimension] = value
                summaries.append(summary)
    return summaries


def build_failure_taxonomy(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    buckets: Counter[tuple[str, str, str, str, str, str]] = Counter()
    for row in rows:
        reason = str(row.get("candidate_reason", ""))
        category = failure_category(reason)
        buckets[
            (
                str(row.get("experiment", "")),
                str(row.get("dataset", "")),
                str(row.get("model", "")),
                str(row.get("condition", "")),
                category,
                reason,
            )
        ] += 1
    return [
        {
            "experiment": experiment,
            "dataset": dataset,
            "model": model,
            "condition": condition,
            "failure_category": category,
            "failure_reason": reason,
            "count": count,
        }
        for (experiment, dataset, model, condition, category, reason), count in sorted(
            buckets.items()
        )
    ]


def human_packet_row(row: Dict[str, object], index: int) -> Dict[str, object]:
    return {
        "review_id": f"exp04_review_{index:03d}",
        "sample_id": row.get("sample_id", ""),
        "record_id": row.get("record_id", ""),
        "experiment": row.get("experiment", ""),
        "dataset": row.get("dataset", ""),
        "model": row.get("model", ""),
        "condition": row.get("condition", ""),
        "action_type": row.get("action_type", ""),
        "scene_type": row.get("scene_type", ""),
        "intervention_variable": row.get("intervention_variable", ""),
        "expected_effect": row.get("expected_effect", ""),
        "automatic_metric_primary": row.get("metric_primary", ""),
        "automatic_metric_secondary": row.get("metric_secondary", ""),
        "candidate_source": row.get("candidate_source", ""),
        "candidate_reason": row.get("candidate_reason", ""),
        "artifact": row.get("artifact", ""),
        "human_correctness": "",
        "human_usefulness": "",
        "human_causal_faithfulness": "",
        "review_notes": "",
    }


def exp01_failure_signal(row: Dict[str, object]) -> str:
    action_correct = to_float(row.get("action_correct"))
    path_f1 = to_float(row.get("action_path_f1"))
    primary_correct = to_float(row.get("primary_factor_accuracy"))
    mismatch_flags = set(row.get("mismatch_flags", []) or [])
    if action_correct == 0 and (path_f1 is None or path_f1 < 1.0):
        return "graph_action_and_path_wrong"
    if action_correct == 0:
        return "graph_action_wrong"
    if action_correct == 1 and path_f1 is not None and path_f1 < 1.0:
        return "action_correct_path_incomplete"
    if primary_correct == 0:
        return "primary_factor_mismatch"
    if "scene_variable_mismatch" in mismatch_flags:
        return "scene_variable_mismatch"
    return ""


def exp02_failure_signal(row: Dict[str, object]) -> str:
    action_correct = str(row.get("action_correct", ""))
    trace_correct = str(row.get("causal_trace_correct", ""))
    gate_correct = str(row.get("graph_gate_following_correct", ""))
    if action_correct == "0" and trace_correct == "0":
        return "answer_wrong_trace_wrong"
    if action_correct == "1" and trace_correct == "0":
        return "answer_correct_trace_wrong"
    if gate_correct == "0":
        return "graph_gate_not_followed"
    return ""


def exp02_must_change_sensitivity(row: Dict[str, object]) -> object:
    if str(row.get("expected_effect", "")) != "must_change":
        return ""
    return binary_all(
        row.get("action_correct"),
        row.get("effect_correct"),
        row.get("ego_action_delta_consistent"),
    )


def exp03_failure_signal(row: Dict[str, object], condition: str) -> str:
    action_correct = str(row.get("action_mention_correct", ""))
    cf_correct = str(row.get("counterfactual_sentence_correct", ""))
    contradiction = str(row.get("graph_contradiction", ""))
    unsupported_count = str(row.get("unsupported_factor_count", ""))
    if exp03_label_only_advice(row):
        return "label_only_advice"
    if not exp03_human_readable_advice(row):
        return "advice_not_human_readable"
    trace_required = condition == "C3_graph_trace_advice"
    if action_correct == "1" and (
        contradiction == "1" or (trace_required and cf_correct == "0")
    ):
        return "fluent_or_action_correct_but_causally_unfaithful"
    if action_correct == "0":
        return "action_advice_wrong"
    if unsupported_count not in {"", "0", "0.0"}:
        return "unsupported_factor_mentioned"
    return ""


def exp03_metric_primary(row: Dict[str, object]) -> object:
    if "natural_language_advice_consistency" in row:
        return row.get("natural_language_advice_consistency", "")
    action_correct = str(row.get("action_mention_correct", ""))
    return int(action_correct == "1" and exp03_human_readable_advice(row))


def exp03_counterfactual_validity(row: Dict[str, object], condition: str) -> object:
    if condition != "C3_graph_trace_advice":
        return ""
    graph_contradiction = to_float(row.get("graph_contradiction"))
    no_graph_contradiction = "" if graph_contradiction is None else int(graph_contradiction == 0)
    return binary_all(row.get("counterfactual_sentence_correct"), no_graph_contradiction)


def exp03_must_change_sensitivity(row: Dict[str, object], condition: str) -> object:
    if condition != "C3_graph_trace_advice":
        return ""
    if str(row.get("expected_effect", "")) != "must_change":
        return ""
    return binary_all(
        exp03_metric_primary(row),
        row.get("counterfactual_sentence_correct"),
    )


def exp03_rationale_alignment(row: Dict[str, object]) -> object:
    chain_completeness = to_float(row.get("causal_chain_completeness"))
    if chain_completeness is None:
        return ""
    graph_contradiction = to_float(row.get("graph_contradiction")) or 0.0
    unsupported_count = to_float(row.get("unsupported_factor_count")) or 0.0
    if graph_contradiction > 0 or unsupported_count > 0:
        return 0.0
    return chain_completeness


def exp03_advice_usability(row: Dict[str, object]) -> object:
    if "driver_advice_quality_proxy" in row:
        return row.get("driver_advice_quality_proxy", "")
    return binary_all(
        exp03_human_readable_advice(row),
        int(not exp03_label_only_advice(row)),
    )


def exp03_label_only_advice(row: Dict[str, object]) -> int:
    if "label_only_advice" in row:
        try:
            return int(float(str(row.get("label_only_advice", "0") or "0")))
        except ValueError:
            return 0
    normalized = re.sub(
        r"[^a-z]+", "", str(row.get("advice_text", "")).strip().lower()
    )
    return int(normalized in {"go", "stop", "yield"})


def exp03_advice_word_count(row: Dict[str, object]) -> int:
    if "advice_word_count" in row:
        try:
            return int(float(str(row.get("advice_word_count", "0") or "0")))
        except ValueError:
            return 0
    return len(re.findall(r"[A-Za-z0-9_]+", str(row.get("advice_text", ""))))


def exp03_human_readable_advice(row: Dict[str, object]) -> int:
    if "human_readable_advice" in row:
        try:
            return int(float(str(row.get("human_readable_advice", "0") or "0")))
        except ValueError:
            return 0
    return int(
        bool(str(row.get("advice_text", "")).strip())
        and not exp03_label_only_advice(row)
        and exp03_advice_word_count(row) >= 8
    )


def exp03_failure_layer(row: Dict[str, object]) -> str:
    action_correct = str(row.get("action_mention_correct", ""))
    if action_correct == "0":
        return "action_decision"
    if exp03_label_only_advice(row) or not exp03_human_readable_advice(row):
        return "advice_language"
    if str(row.get("graph_contradiction", "")) == "1":
        return "graph_topology"
    if str(row.get("counterfactual_sentence_correct", "")) == "0":
        return "counterfactual_trace"
    return "none"


def exp03_failure_layer_detail(row: Dict[str, object]) -> str:
    layer = exp03_failure_layer(row)
    if layer == "action_decision":
        return "mentioned_action_does_not_match_expected_action"
    if exp03_label_only_advice(row):
        return "advice_text_is_only_an_action_label"
    if layer == "advice_language":
        return "advice_text_is_too_short_or_not_a_sentence"
    if layer == "graph_topology":
        return "advice_mentions_unsupported_or_contradictory_graph_facts"
    if layer == "counterfactual_trace":
        return "counterfactual_sentence_does_not_match_expected_trace"
    return ""


def exp01_model_condition(variant: str) -> tuple[str, str]:
    if "__" in variant:
        model, condition = variant.split("__", 1)
        return model, condition
    if variant.startswith(("A0_", "A1_")):
        return "shared_baseline", variant
    return "legacy", variant


def dataset_from_name(name: str) -> str:
    if "silver_extra_cap8" in name:
        return "silver_extra_cap8"
    if "silver1000" in name:
        return "silver1000"
    if "gold500" in name:
        return "gold500"
    return ""


def failure_category(reason: str) -> str:
    mapping = {
        "graph_action_and_path_wrong": "graph_construction_error",
        "graph_action_wrong": "graph_construction_error",
        "action_correct_path_incomplete": "action_correct_but_cause_wrong",
        "primary_factor_mismatch": "graph_construction_error",
        "scene_variable_mismatch": "perception_or_scene_variable_error",
        "answer_wrong_trace_wrong": "counterfactual_reasoning_error",
        "answer_correct_trace_wrong": "action_correct_but_cause_wrong",
        "graph_gate_not_followed": "intervention_insensitive_or_graph_not_followed",
        "fluent_or_action_correct_but_causally_unfaithful": (
            "action_correct_but_causally_unfaithful"
        ),
        "action_advice_wrong": "advice_action_error",
        "unsupported_factor_mentioned": "hallucinated_or_unsupported_factor",
    }
    return mapping.get(reason, "other")


def is_empty_group_key(
    group_type: str,
    dimensions: Sequence[str],
    key: Sequence[str],
) -> bool:
    optional_group_types = {
        "split_model_condition",
        "scene_type",
        "expected_effect",
        "intervention_variable",
    }
    if group_type not in optional_group_types:
        return False
    optional_value = key[-1]
    return optional_value == ""


def is_empty_literature_metric_group(group_type: str, key: Sequence[str]) -> bool:
    optional_last_value_groups = {"split", "scene_type", "intervention_variable"}
    return group_type in optional_last_value_groups and key[-1] == ""


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def mean_metric_fields(*values: object) -> object:
    numeric_values = [value for value in (to_float(value) for value in values) if value is not None]
    return mean(numeric_values) if numeric_values else ""


def binary_all(*values: object) -> object:
    numeric_values = [to_float(value) for value in values]
    if any(value is None for value in numeric_values):
        return ""
    return int(all(value == 1.0 for value in numeric_values))


def wilson_ci(values: Sequence[float]) -> tuple[float | None, float | None]:
    binary_values = [value for value in values if value in {0.0, 1.0}]
    if len(binary_values) != len(values) or not values:
        return None, None
    n = len(binary_values)
    successes = sum(binary_values)
    z = 1.96
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half_width = (
        z
        * sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
        / denom
    )
    return center - half_width, center + half_width


def to_float(value: object) -> float | None:
    if value in {"", None}:
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def cell(value: object) -> object:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def model_from_eval_name(name: str) -> str:
    stem = name.removeprefix("eval_").removesuffix("_raw_prediction.json")
    stem = stem.removesuffix("_normalized.json")
    return stem


def resolve(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
