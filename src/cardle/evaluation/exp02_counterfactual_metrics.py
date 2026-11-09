"""Metrics for Exp02 counterfactual intervention predictions."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Dict, Iterable, List


def evaluate_exp02_predictions(
    reference_records: List[Dict[str, object]],
    prediction_records: List[Dict[str, object]],
    prediction_field: str = "auto",
) -> Dict[str, object]:
    """Evaluate model predictions against Exp02 intervention records."""

    reference_by_id = {str(record["record_id"]): record for record in reference_records}
    prediction_by_id = {
        str(record.get("record_id", record.get("id", ""))): record
        for record in prediction_records
    }
    rows = []
    for record_id, reference in sorted(reference_by_id.items()):
        prediction = prediction_by_id.get(record_id)
        parsed = parse_prediction_payload(
            select_prediction_payload(prediction or {}, prediction_field)
        )
        row = compute_exp02_metric_row(reference, parsed, prediction is not None)
        rows.append(row)
    summary = summarize_exp02_metric_rows(rows)
    summary["prediction_field"] = prediction_field
    return summary


def select_prediction_payload(
    prediction_record: Dict[str, object],
    prediction_field: str,
) -> Dict[str, object]:
    """Select raw or normalized model output for transparent ablations."""

    if prediction_field == "auto":
        return prediction_record
    if not prediction_record:
        return {}
    format_repaired = bool(prediction_record.get("format_repaired", False))
    if prediction_field not in prediction_record:
        return {"parse_error": True}
    selected = prediction_record[prediction_field]
    if prediction_field == "raw_output":
        return {"text": selected, "format_repaired": format_repaired}
    if isinstance(selected, dict):
        payload = dict(selected)
        if format_repaired:
            payload["format_repaired"] = True
        return payload
    return {"text": str(selected), "format_repaired": format_repaired}


def compute_exp02_metric_row(
    reference: Dict[str, object],
    prediction: Dict[str, object],
    prediction_present: bool,
) -> Dict[str, object]:
    expected_action = str(reference.get("expected_cf_action", ""))
    expected_effect = str(reference.get("expected_effect", ""))
    expected_changed = set(str(item) for item in reference.get("expected_changed_factors", []) or [])
    expected_preserved = set(
        str(item) for item in reference.get("expected_preserved_factors", []) or []
    )
    intervention_variable = str(reference["intervention"]["variable_name"])
    factual_action = str(reference.get("factual_action", ""))
    expected_intervention_type = str(reference.get("expected_intervention_type", "unknown"))
    expected_consequence_type = str(reference.get("expected_consequence_type", "unknown"))

    pred_action = str(prediction.get("pred_cf_action", ""))
    pred_effect = str(prediction.get("pred_effect", ""))
    pred_consequence_type = str(prediction.get("pred_consequence_type", ""))
    pred_changed = set(str(item) for item in prediction.get("changed_factors", []) or [])
    pred_preserved = set(str(item) for item in prediction.get("preserved_factors", []) or [])
    expected_action_changed = expected_action != factual_action
    pred_action_changed = pred_action != factual_action
    expected_graph_gate = str(
        reference.get(
            "expected_graph_gate",
            "can_change" if expected_action_changed else "must_keep",
        )
    )
    pred_used_graph_gate = str(prediction.get("used_graph_gate", ""))
    expected_trace_nodes = [
        str(item)
        for item in reference.get(
            "expected_trace_nodes",
            [intervention_variable, "ego_action"] if expected_action_changed else [intervention_variable],
        )
        or []
    ]
    expected_trace_edges = [
        str(item)
        for item in reference.get(
            "expected_trace_edges",
            [f"{intervention_variable}->ego_action"] if expected_action_changed else [],
        )
        or []
    ]
    pred_used_nodes = [str(item) for item in prediction.get("used_nodes", []) or []]
    pred_used_edges = [str(item) for item in prediction.get("used_edges", []) or []]
    parse_error = bool(prediction.get("parse_error", False))

    format_repaired = int(bool(prediction.get("format_repaired", False)))

    if not prediction_present or parse_error:
        return {
            "record_id": str(reference["record_id"]),
            "sample_id": str(reference["sample_id"]),
            "intervention_variable": intervention_variable,
            "prediction_present": 0,
            "expected_cf_action": expected_action,
            "pred_cf_action": pred_action,
            "action_correct": 0,
            "expected_effect": expected_effect,
            "pred_effect": pred_effect,
            "effect_correct": 0,
            "expected_intervention_type": expected_intervention_type,
            "expected_consequence_type": expected_consequence_type,
            "pred_consequence_type": pred_consequence_type,
            "consequence_correct": 0,
            "expected_changed_factors": sorted(expected_changed),
            "pred_changed_factors": sorted(pred_changed),
            "changed_factor_correct": 0,
            "changed_factor_f1": 0.0,
            "preservation_correct": 0,
            "preserved_factor_f1": 0.0,
            "intervention_localization_correct": 0,
            "ego_action_delta_consistent": 0,
            "changed_preserved_disjoint": 0,
            "graph_gate_following_correct": 0,
            "causal_trace_correct": 0,
            "expected_graph_gate": expected_graph_gate,
            "pred_used_graph_gate": pred_used_graph_gate,
            "used_graph_gate_correct": 0,
            "expected_trace_nodes": sorted(expected_trace_nodes),
            "pred_used_nodes": sorted(pred_used_nodes),
            "trace_node_f1": 0.0,
            "expected_trace_edges": sorted(expected_trace_edges),
            "pred_used_edges": sorted(pred_used_edges),
            "trace_edge_f1": 0.0,
            "causal_decision_rule": str(prediction.get("causal_decision_rule", "")),
            "parse_error": 1,
            "format_repaired": format_repaired,
        }

    intervention_localization_correct = int(intervention_variable in pred_changed)
    ego_action_delta_consistent = int(("ego_action" in pred_changed) == pred_action_changed)
    changed_preserved_disjoint = int(not (pred_changed & pred_preserved))
    return {
        "record_id": str(reference["record_id"]),
        "sample_id": str(reference["sample_id"]),
        "intervention_variable": intervention_variable,
        "prediction_present": int(prediction_present),
        "expected_cf_action": expected_action,
        "pred_cf_action": pred_action,
        "action_correct": int(pred_action == expected_action),
        "expected_effect": expected_effect,
        "pred_effect": pred_effect,
        "effect_correct": int(pred_effect == expected_effect),
        "expected_intervention_type": expected_intervention_type,
        "expected_consequence_type": expected_consequence_type,
        "pred_consequence_type": pred_consequence_type,
        "consequence_correct": int(pred_consequence_type == expected_consequence_type),
        "expected_changed_factors": sorted(expected_changed),
        "pred_changed_factors": sorted(pred_changed),
        "changed_factor_correct": int(expected_changed.issubset(pred_changed)),
        "changed_factor_f1": set_f1(pred_changed, expected_changed),
        "preservation_correct": int(not (expected_preserved & pred_changed)),
        "preserved_factor_f1": set_f1(pred_preserved, expected_preserved),
        "intervention_localization_correct": intervention_localization_correct,
        "ego_action_delta_consistent": ego_action_delta_consistent,
        "changed_preserved_disjoint": changed_preserved_disjoint,
        "graph_gate_following_correct": int(pred_action_changed == expected_action_changed),
        "causal_trace_correct": int(
            intervention_localization_correct
            and ego_action_delta_consistent
            and changed_preserved_disjoint
        ),
        "expected_graph_gate": expected_graph_gate,
        "pred_used_graph_gate": pred_used_graph_gate,
        "used_graph_gate_correct": int(pred_used_graph_gate == expected_graph_gate),
        "expected_trace_nodes": sorted(expected_trace_nodes),
        "pred_used_nodes": sorted(pred_used_nodes),
        "trace_node_f1": set_f1(pred_used_nodes, expected_trace_nodes),
        "expected_trace_edges": sorted(expected_trace_edges),
        "pred_used_edges": sorted(pred_used_edges),
        "trace_edge_f1": set_f1(pred_used_edges, expected_trace_edges),
        "causal_decision_rule": str(prediction.get("causal_decision_rule", "")),
        "parse_error": 0,
        "format_repaired": format_repaired,
    }


def summarize_exp02_metric_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    denominator = float(len(rows)) if rows else 1.0
    present_denominator = float(sum(int(row["prediction_present"]) for row in rows)) or 1.0
    by_variable: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "present": 0,
            "action_correct": 0,
            "effect_correct": 0,
            "consequence_correct": 0,
            "changed_factor_correct": 0,
            "changed_factor_f1": 0.0,
            "preservation_correct": 0,
            "preserved_factor_f1": 0.0,
            "intervention_localization_correct": 0,
            "ego_action_delta_consistent": 0,
            "changed_preserved_disjoint": 0,
            "graph_gate_following_correct": 0,
            "causal_trace_correct": 0,
            "parse_error": 0,
        }
    )
    by_consequence: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "present": 0,
            "action_correct": 0,
            "effect_correct": 0,
            "consequence_correct": 0,
            "parse_error": 0,
        }
    )
    by_intervention_type: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "present": 0,
            "action_correct": 0,
            "effect_correct": 0,
            "consequence_correct": 0,
            "parse_error": 0,
        }
    )
    by_expected_effect: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "present": 0,
            "action_correct": 0,
            "effect_correct": 0,
            "consequence_correct": 0,
            "parse_error": 0,
        }
    )
    for row in rows:
        bucket = by_variable[str(row["intervention_variable"])]
        consequence_bucket = by_consequence[str(row.get("expected_consequence_type", "unknown"))]
        intervention_type_bucket = by_intervention_type[
            str(row.get("expected_intervention_type", "unknown"))
        ]
        expected_effect_bucket = by_expected_effect[str(row.get("expected_effect", "unknown"))]
        bucket["total"] += 1
        bucket["present"] += int(row["prediction_present"])
        bucket["action_correct"] += int(row["action_correct"])
        bucket["effect_correct"] += int(row["effect_correct"])
        bucket["consequence_correct"] += int(row["consequence_correct"])
        bucket["changed_factor_correct"] += int(row["changed_factor_correct"])
        bucket["changed_factor_f1"] += float(row["changed_factor_f1"])
        bucket["preservation_correct"] += int(row["preservation_correct"])
        bucket["preserved_factor_f1"] += float(row["preserved_factor_f1"])
        bucket["intervention_localization_correct"] += int(row["intervention_localization_correct"])
        bucket["ego_action_delta_consistent"] += int(row["ego_action_delta_consistent"])
        bucket["changed_preserved_disjoint"] += int(row["changed_preserved_disjoint"])
        bucket["graph_gate_following_correct"] += int(row["graph_gate_following_correct"])
        bucket["causal_trace_correct"] += int(row["causal_trace_correct"])
        bucket["parse_error"] += int(row["parse_error"])
        for grouped_bucket in (consequence_bucket, intervention_type_bucket, expected_effect_bucket):
            grouped_bucket["total"] += 1
            grouped_bucket["present"] += int(row["prediction_present"])
            grouped_bucket["action_correct"] += int(row["action_correct"])
            grouped_bucket["effect_correct"] += int(row["effect_correct"])
            grouped_bucket["consequence_correct"] += int(row["consequence_correct"])
            grouped_bucket["parse_error"] += int(row["parse_error"])

    per_variable = {}
    for variable, counts in sorted(by_variable.items()):
        variable_denominator = float(counts["total"]) or 1.0
        per_variable[variable] = {
            "record_count": counts["total"],
            "coverage": counts["present"] / variable_denominator,
            "action_accuracy": counts["action_correct"] / variable_denominator,
            "effect_accuracy": counts["effect_correct"] / variable_denominator,
            "consequence_accuracy": counts["consequence_correct"] / variable_denominator,
            "changed_factor_accuracy": counts["changed_factor_correct"] / variable_denominator,
            "changed_factor_f1": counts["changed_factor_f1"] / variable_denominator,
            "preservation_accuracy": counts["preservation_correct"] / variable_denominator,
            "preserved_factor_f1": counts["preserved_factor_f1"] / variable_denominator,
            "intervention_localization_accuracy": counts["intervention_localization_correct"]
            / variable_denominator,
            "ego_action_delta_consistency": counts["ego_action_delta_consistent"]
            / variable_denominator,
            "changed_preserved_disjoint_rate": counts["changed_preserved_disjoint"]
            / variable_denominator,
            "graph_gate_following_accuracy": counts["graph_gate_following_correct"]
            / variable_denominator,
            "causal_trace_accuracy": counts["causal_trace_correct"] / variable_denominator,
            "parse_error_count": counts["parse_error"],
        }

    per_consequence = {}
    for consequence, counts in sorted(by_consequence.items()):
        group_denominator = float(counts["total"]) or 1.0
        per_consequence[consequence] = {
            "record_count": counts["total"],
            "coverage": counts["present"] / group_denominator,
            "action_accuracy": counts["action_correct"] / group_denominator,
            "effect_accuracy": counts["effect_correct"] / group_denominator,
            "consequence_accuracy": counts["consequence_correct"] / group_denominator,
            "parse_error_count": counts["parse_error"],
        }

    per_intervention_type = {}
    for intervention_type, counts in sorted(by_intervention_type.items()):
        group_denominator = float(counts["total"]) or 1.0
        per_intervention_type[intervention_type] = {
            "record_count": counts["total"],
            "coverage": counts["present"] / group_denominator,
            "action_accuracy": counts["action_correct"] / group_denominator,
            "effect_accuracy": counts["effect_correct"] / group_denominator,
            "consequence_accuracy": counts["consequence_correct"] / group_denominator,
            "parse_error_count": counts["parse_error"],
        }

    per_expected_effect = {}
    for expected_effect, counts in sorted(by_expected_effect.items()):
        group_denominator = float(counts["total"]) or 1.0
        per_expected_effect[expected_effect] = {
            "record_count": counts["total"],
            "coverage": counts["present"] / group_denominator,
            "action_accuracy": counts["action_correct"] / group_denominator,
            "effect_accuracy": counts["effect_correct"] / group_denominator,
            "consequence_accuracy": counts["consequence_correct"] / group_denominator,
            "parse_error_count": counts["parse_error"],
        }

    causal_action_change = per_intervention_type.get("causal_action_change", {})
    nuisance_or_context = per_intervention_type.get("nuisance_or_context_preservation", {})
    must_change = per_expected_effect.get("must_change", {})
    must_keep = per_expected_effect.get("must_keep", {})

    return {
        "record_count": len(rows),
        "prediction_coverage": sum(int(row["prediction_present"]) for row in rows) / denominator,
        "parse_error_count": sum(int(row["parse_error"]) for row in rows),
        "format_repaired_count": sum(int(row.get("format_repaired", 0)) for row in rows),
        "counterfactual_action_accuracy": sum(int(row["action_correct"]) for row in rows)
        / present_denominator,
        "intervention_effect_accuracy": sum(int(row["effect_correct"]) for row in rows)
        / present_denominator,
        "consequence_type_accuracy": sum(int(row["consequence_correct"]) for row in rows)
        / present_denominator,
        "changed_factor_accuracy": sum(int(row["changed_factor_correct"]) for row in rows)
        / present_denominator,
        "changed_factor_f1": sum(float(row["changed_factor_f1"]) for row in rows)
        / present_denominator,
        "preservation_accuracy": sum(int(row["preservation_correct"]) for row in rows)
        / present_denominator,
        "preserved_factor_f1": sum(float(row["preserved_factor_f1"]) for row in rows)
        / present_denominator,
        "intervention_localization_accuracy": sum(
            int(row["intervention_localization_correct"]) for row in rows
        )
        / present_denominator,
        "ego_action_delta_consistency": sum(
            int(row["ego_action_delta_consistent"]) for row in rows
        )
        / present_denominator,
        "changed_preserved_disjoint_rate": sum(
            int(row["changed_preserved_disjoint"]) for row in rows
        )
        / present_denominator,
        "graph_gate_following_accuracy": sum(
            int(row["graph_gate_following_correct"]) for row in rows
        )
        / present_denominator,
        "causal_trace_accuracy": sum(int(row["causal_trace_correct"]) for row in rows)
        / present_denominator,
        "used_graph_gate_accuracy": sum(
            int(row.get("used_graph_gate_correct", 0)) for row in rows
        )
        / present_denominator,
        "trace_node_f1": sum(float(row.get("trace_node_f1", 0.0)) for row in rows)
        / present_denominator,
        "trace_edge_f1": sum(float(row.get("trace_edge_f1", 0.0)) for row in rows)
        / present_denominator,
        "per_variable": per_variable,
        "per_consequence_type": per_consequence,
        "per_intervention_type": per_intervention_type,
        "per_expected_effect": per_expected_effect,
        "causal_action_change_count": causal_action_change.get("record_count", 0),
        "causal_action_change_action_accuracy": causal_action_change.get(
            "action_accuracy", ""
        ),
        "causal_action_change_effect_accuracy": causal_action_change.get(
            "effect_accuracy", ""
        ),
        "nuisance_or_context_count": nuisance_or_context.get("record_count", 0),
        "nuisance_or_context_action_accuracy": nuisance_or_context.get(
            "action_accuracy", ""
        ),
        "nuisance_or_context_effect_accuracy": nuisance_or_context.get(
            "effect_accuracy", ""
        ),
        "must_change_count": must_change.get("record_count", 0),
        "must_change_action_accuracy": must_change.get("action_accuracy", ""),
        "must_change_effect_accuracy": must_change.get("effect_accuracy", ""),
        "must_keep_count": must_keep.get("record_count", 0),
        "must_keep_action_accuracy": must_keep.get("action_accuracy", ""),
        "must_keep_effect_accuracy": must_keep.get("effect_accuracy", ""),
        "rows": rows,
    }


def parse_prediction_payload(prediction_record: Dict[str, object]) -> Dict[str, object]:
    """Parse a prediction record or a JSON string nested inside it."""

    if not prediction_record:
        return {"parse_error": True}
    candidate = prediction_record
    for key in ("prediction", "output", "response", "generated_text", "text"):
        if key in prediction_record:
            candidate = prediction_record[key]
            break

    if isinstance(candidate, str):
        try:
            parsed = json.loads(extract_json_object(candidate))
        except (json.JSONDecodeError, ValueError):
            return {"parse_error": True, "raw_text": candidate}
    elif isinstance(candidate, dict):
        parsed = dict(candidate)
    else:
        return {"parse_error": True, "raw_value": candidate}

    normalized = normalize_prediction_fields(parsed)
    if prediction_record.get("format_repaired"):
        normalized["format_repaired"] = True
    return normalized


def extract_json_object(text: str) -> str:
    """Extract the first JSON object from a model response."""

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in prediction text.")
    return match.group(0)


def normalize_prediction_fields(payload: Dict[str, object]) -> Dict[str, object]:
    """Normalize common field aliases emitted by different prompts/backends."""

    normalized = dict(payload)
    alias_map = {
        "cf_action": "pred_cf_action",
        "counterfactual_action": "pred_cf_action",
        "action": "pred_cf_action",
        "effect": "pred_effect",
        "intervention_effect": "pred_effect",
        "consequence": "pred_consequence_type",
        "consequence_type": "pred_consequence_type",
        "safety_consequence": "pred_consequence_type",
        "changed": "changed_factors",
        "preserved": "preserved_factors",
    }
    for alias, canonical in alias_map.items():
        if canonical not in normalized and alias in normalized:
            normalized[canonical] = normalized[alias]

    normalized["pred_cf_action"] = str(normalized.get("pred_cf_action", "")).strip().lower()
    normalized["pred_effect"] = str(normalized.get("pred_effect", "")).strip().lower()
    normalized["pred_consequence_type"] = (
        str(normalized.get("pred_consequence_type", "")).strip().lower()
    )
    normalized["changed_factors"] = normalize_factor_list(normalized.get("changed_factors", []))
    normalized["preserved_factors"] = normalize_factor_list(normalized.get("preserved_factors", []))
    normalized["used_graph_gate"] = str(normalized.get("used_graph_gate", "")).strip().lower()
    normalized["used_nodes"] = normalize_factor_list(normalized.get("used_nodes", []))
    normalized["used_edges"] = normalize_factor_list(normalized.get("used_edges", []))
    normalized["ignored_distractors"] = normalize_factor_list(
        normalized.get("ignored_distractors", [])
    )
    normalized["causal_decision_rule"] = (
        str(normalized.get("causal_decision_rule", "")).strip().lower()
    )
    original_parse_error = bool(payload.get("parse_error", False))
    has_schema_signal = bool(
        normalized["pred_cf_action"]
        or normalized["pred_effect"]
        or normalized["changed_factors"]
        or normalized["preserved_factors"]
    )
    normalized["parse_error"] = bool(original_parse_error or not has_schema_signal)
    return normalized


def normalize_factor_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, Iterable):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def set_f1(pred: Iterable[str], gold: Iterable[str]) -> float:
    pred_set = set(str(item) for item in pred if str(item))
    gold_set = set(str(item) for item in gold if str(item))
    if not pred_set and not gold_set:
        return 1.0
    true_positive = len(pred_set & gold_set)
    precision = true_positive / float(len(pred_set)) if pred_set else 0.0
    recall = true_positive / float(len(gold_set)) if gold_set else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
