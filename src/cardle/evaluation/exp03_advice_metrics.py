"""Metrics for Exp03 causal natural-language advice predictions."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List

from cardle.evaluation.exp02_counterfactual_metrics import (
    extract_json_object,
    normalize_factor_list,
    select_prediction_payload,
    set_f1,
)

NON_FACTOR_UNSUPPORTED_ITEMS = {
    "go",
    "stop",
    "yield",
}
ACTION_LABELS = {"go", "stop", "yield"}
MIN_ADVICE_WORDS = 8
GRAPH_LAYER_ORDER = {
    "L0_perception_evidence": 0,
    "L1_scene_understanding": 1,
    "L2_planning_constraints": 2,
    "L3_counterfactual_reasoning": 3,
    "L4_driving_advice": 4,
}


def evaluate_exp03_predictions(
    reference_records: List[Dict[str, object]],
    prediction_records: List[Dict[str, object]],
    prediction_field: str = "auto",
) -> Dict[str, object]:
    """Evaluate model advice JSON against Exp03 reference records."""

    reference_by_id = {str(record["record_id"]): record for record in reference_records}
    prediction_by_id = {
        str(record.get("record_id", record.get("id", ""))): record for record in prediction_records
    }
    rows = []
    for record_id, reference in sorted(reference_by_id.items()):
        prediction_record = prediction_by_id.get(record_id)
        parsed = parse_exp03_prediction_payload(
            select_prediction_payload(prediction_record or {}, prediction_field)
        )
        rows.append(
            compute_exp03_metric_row(
                reference=reference,
                prediction=parsed,
                prediction_present=prediction_record is not None,
            )
        )
    summary = summarize_exp03_metric_rows(rows)
    summary["prediction_field"] = prediction_field
    return summary


def parse_exp03_prediction_payload(prediction_record: Dict[str, object]) -> Dict[str, object]:
    """Parse and normalize one Exp03 prediction payload."""

    if not prediction_record:
        return {"parse_error": True}
    candidate: object = prediction_record
    for key in ("prediction", "output", "response", "generated_text", "text", "raw_output"):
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

    normalized = normalize_exp03_fields(parsed)
    if prediction_record.get("format_repaired"):
        normalized["format_repaired"] = True
    return normalized


def normalize_exp03_fields(payload: Dict[str, object]) -> Dict[str, object]:
    """Normalize common aliases emitted by advice-generation models."""

    normalized = dict(payload)
    alias_map = {
        "advice": "advice_text",
        "driving_advice": "advice_text",
        "driver_advice": "driver_advice_text",
        "human_advice": "driver_advice_text",
        "action": "mentioned_action",
        "recommended_action": "mentioned_action",
        "primary_factors": "mentioned_primary_factors",
        "contextual_factors": "mentioned_contextual_factors",
        "chain": "causal_chain",
        "reasoning_steps": "causal_reasoning_steps",
        "reasoning": "causal_reasoning_steps",
        "counterfactual": "counterfactual_sentence",
        "trace_sentence": "engineer_trace_sentence",
        "audit_trace_sentence": "engineer_trace_sentence",
        "unsupported": "unsupported_factors",
        "hallucinated_factors": "unsupported_factors",
        "failure_layer": "layer_localization",
        "layer": "layer_localization",
        "layer_rationale": "layer_localization_rationale",
    }
    for alias, canonical in alias_map.items():
        if canonical not in normalized and alias in normalized:
            normalized[canonical] = normalized[alias]

    if "driver_advice_text" in normalized and "advice_text" not in normalized:
        normalized["advice_text"] = normalized["driver_advice_text"]
    if "advice_text" in normalized and "driver_advice_text" not in normalized:
        normalized["driver_advice_text"] = normalized["advice_text"]
    normalized["driver_advice_text"] = str(
        normalized.get("driver_advice_text", "")
    ).strip()
    normalized["advice_text"] = str(normalized.get("advice_text", "")).strip()
    normalized["mentioned_action"] = normalize_action(normalized.get("mentioned_action", ""))
    normalized["mentioned_primary_factors"] = normalize_text_list(
        normalized.get("mentioned_primary_factors", [])
    )
    normalized["mentioned_contextual_factors"] = normalize_text_list(
        normalized.get("mentioned_contextual_factors", [])
    )
    normalized["causal_chain"] = normalize_text_list(normalized.get("causal_chain", []))
    normalized["causal_reasoning_steps"] = normalize_text_list(
        normalized.get("causal_reasoning_steps", [])
    )
    normalized["counterfactual_sentence"] = str(
        normalized.get("counterfactual_sentence", "")
    ).strip()
    normalized["engineer_trace_sentence"] = str(
        normalized.get("engineer_trace_sentence", "")
    ).strip()
    normalized["unsupported_factors"] = normalize_text_list(
        normalized.get("unsupported_factors", [])
    )
    normalized["layer_localization"] = normalize_layer_localization(
        normalized.get("layer_localization", "")
    )
    normalized["layer_localization_rationale"] = str(
        normalized.get("layer_localization_rationale", "")
    ).strip()
    has_schema_signal = bool(
        normalized["advice_text"]
        or normalized["mentioned_action"]
        or normalized["mentioned_primary_factors"]
        or normalized["causal_chain"]
    )
    normalized["parse_error"] = bool(payload.get("parse_error", False) or not has_schema_signal)
    return normalized


def compute_exp03_metric_row(
    reference: Dict[str, object],
    prediction: Dict[str, object],
    prediction_present: bool,
) -> Dict[str, object]:
    """Compute one row of Exp03 advice metrics."""

    expected_action = str(
        reference.get("graph_derived_action") or reference.get("factual_action", "")
    ).strip().lower()
    expected_primary = set(
        str(item) for item in reference.get("source_primary_factors", []) or []
    )
    expected_contextual = set(
        str(item) for item in reference.get("source_contextual_factors", []) or []
    )
    expected_chain = set(
        str(item) for item in reference.get("expected_causal_chain_nodes", []) or []
    )
    allowed_factors = factor_universe(reference)
    parse_error = bool(prediction.get("parse_error", False))

    pred_action = str(prediction.get("mentioned_action", "")).strip().lower()
    pred_primary, ignored_primary = split_factor_tokens(
        prediction.get("mentioned_primary_factors", []) or []
    )
    pred_contextual, ignored_contextual = split_factor_tokens(
        prediction.get("mentioned_contextual_factors", []) or []
    )
    pred_chain, ignored_chain = split_factor_tokens(prediction.get("causal_chain", []) or [])
    causal_reasoning_steps = normalize_text_list(
        prediction.get("causal_reasoning_steps", []) or []
    )
    pred_unsupported, ignored_unsupported = split_factor_tokens(
        prediction.get("unsupported_factors", []) or []
    )
    ignored_nonfactors = ignored_primary | ignored_contextual | ignored_chain | ignored_unsupported
    mentioned_factors = pred_primary | pred_contextual | pred_chain
    unknown_mentions = {item for item in mentioned_factors if item not in allowed_factors}
    unsupported = pred_unsupported | unknown_mentions
    driver_advice_text = str(prediction.get("driver_advice_text") or prediction.get("advice_text", ""))
    advice_text = str(prediction.get("advice_text") or driver_advice_text)
    advice_words = advice_word_count(driver_advice_text)
    label_only = int(is_label_only_advice(driver_advice_text))
    human_readable = int(is_human_readable_advice(driver_advice_text))
    template_leakage = int(has_driver_template_leakage(driver_advice_text))
    counterfactual_leakage = int(
        has_driver_counterfactual_leakage(reference, driver_advice_text)
    )
    model_layer = normalize_layer_localization(prediction.get("layer_localization", ""))
    model_layer_rationale = str(
        prediction.get("layer_localization_rationale", "")
    ).strip()

    if not prediction_present or parse_error:
        graph_layer, graph_layer_detail, graph_layer_nodes = localize_graph_layer(
            reference=reference,
            failure_layer="output_schema",
            missing_primary=expected_primary - pred_primary,
            missing_contextual=expected_contextual - pred_contextual,
            missing_chain=expected_chain - pred_chain,
            unsupported=unsupported,
        )
        return {
            **reference_keys(reference),
            "prediction_present": int(prediction_present),
            "parse_error": 1,
            "mentioned_action": pred_action,
            "action_mention_correct": 0,
            "advice_action_consistency": 0,
            "primary_factor_f1": 0.0,
            "primary_factor_exact": 0,
            "contextual_factor_f1": 0.0,
            "contextual_factor_exact": 0,
            "causal_chain_completeness": 0.0,
            "counterfactual_sentence_correct": 0,
            "unsupported_factor_count": len(unsupported),
            "unsupported_factor_rate": 1.0 if unsupported else 0.0,
            "graph_contradiction": 1,
            "natural_language_advice_consistency": 0,
            "human_readable_advice": human_readable,
            "label_only_advice": label_only,
            "driver_advice_template_leakage": template_leakage,
            "driver_advice_counterfactual_leakage": counterfactual_leakage,
            "driver_advice_quality_proxy": 0,
            "advice_word_count": advice_words,
            "failure_layer": "output_schema",
            "failure_layer_detail": "prediction_missing_or_parse_error",
            "graph_layer_localization": graph_layer,
            "graph_layer_localization_detail": graph_layer_detail,
            "graph_layer_evidence_nodes": graph_layer_nodes,
            "advice_text": advice_text,
            "driver_advice_text": driver_advice_text,
            "expected_primary_factors": sorted(expected_primary),
            "mentioned_primary_factors": sorted(pred_primary),
            "missing_primary_factors": sorted(expected_primary - pred_primary),
            "expected_contextual_factors": sorted(expected_contextual),
            "mentioned_contextual_factors": sorted(pred_contextual),
            "missing_contextual_factors": sorted(expected_contextual - pred_contextual),
            "expected_causal_chain_nodes": sorted(expected_chain),
            "causal_chain": sorted(pred_chain),
            "missing_causal_chain_nodes": sorted(expected_chain - pred_chain),
            "causal_reasoning_steps": causal_reasoning_steps,
            "counterfactual_sentence": str(prediction.get("counterfactual_sentence", "")),
            "engineer_trace_sentence": str(prediction.get("engineer_trace_sentence", "")),
            "unsupported_factors": sorted(unsupported),
            "ignored_nonfactor_items": sorted(ignored_nonfactors),
            "model_layer_localization": model_layer,
            "model_layer_localization_rationale": model_layer_rationale,
        }

    action_correct = int(pred_action == expected_action)
    driver_quality_proxy = int(
        bool(action_correct)
        and bool(human_readable)
        and not bool(label_only)
        and not bool(template_leakage)
        and not bool(counterfactual_leakage)
        and action_in_text(expected_action, driver_advice_text)
    )
    advice_action_consistency = int(action_correct and action_in_text(expected_action, driver_advice_text))
    natural_language_consistency = int(
        advice_action_consistency
        and human_readable
        and not template_leakage
        and not counterfactual_leakage
    )
    primary_f1 = set_f1(pred_primary, expected_primary)
    contextual_f1 = set_f1(pred_contextual, expected_contextual)
    chain_completeness = subset_recall(pred_chain, expected_chain)
    counterfactual_correct = int(counterfactual_sentence_matches(reference, prediction))
    unsupported_denominator = float(len(mentioned_factors | pred_unsupported)) or 1.0
    unsupported_rate = len(unsupported) / unsupported_denominator
    graph_contradiction = int(
        not action_correct
        or bool(unsupported)
        or bool(pred_primary - allowed_factors)
        or bool(pred_contextual - allowed_factors)
    )
    failure_layer, failure_layer_detail = classify_failure_layer(
        action_correct=action_correct,
        human_readable=bool(human_readable),
        label_only=bool(label_only),
        primary_f1=primary_f1,
        contextual_f1=contextual_f1,
        chain_completeness=chain_completeness,
        counterfactual_correct=counterfactual_correct,
        unsupported=unsupported,
        graph_contradiction=bool(graph_contradiction),
        template_leakage=bool(template_leakage),
        counterfactual_leakage=bool(counterfactual_leakage),
    )
    graph_layer, graph_layer_detail, graph_layer_nodes = localize_graph_layer(
        reference=reference,
        failure_layer=failure_layer,
        missing_primary=expected_primary - pred_primary,
        missing_contextual=expected_contextual - pred_contextual,
        missing_chain=expected_chain - pred_chain,
        unsupported=unsupported,
    )
    return {
        **reference_keys(reference),
        "prediction_present": 1,
        "parse_error": 0,
        "mentioned_action": pred_action,
        "action_mention_correct": action_correct,
        "advice_action_consistency": advice_action_consistency,
        "primary_factor_f1": primary_f1,
        "primary_factor_exact": int(pred_primary == expected_primary),
        "contextual_factor_f1": contextual_f1,
        "contextual_factor_exact": int(pred_contextual == expected_contextual),
        "causal_chain_completeness": chain_completeness,
        "counterfactual_sentence_correct": counterfactual_correct,
        "unsupported_factor_count": len(unsupported),
        "unsupported_factor_rate": unsupported_rate,
        "graph_contradiction": graph_contradiction,
        "natural_language_advice_consistency": natural_language_consistency,
        "human_readable_advice": human_readable,
        "label_only_advice": label_only,
        "driver_advice_template_leakage": template_leakage,
        "driver_advice_counterfactual_leakage": counterfactual_leakage,
        "driver_advice_quality_proxy": driver_quality_proxy,
        "advice_word_count": advice_words,
        "failure_layer": failure_layer,
        "failure_layer_detail": failure_layer_detail,
        "graph_layer_localization": graph_layer,
        "graph_layer_localization_detail": graph_layer_detail,
        "graph_layer_evidence_nodes": graph_layer_nodes,
        "advice_text": advice_text,
        "driver_advice_text": driver_advice_text,
        "expected_primary_factors": sorted(expected_primary),
        "mentioned_primary_factors": sorted(pred_primary),
        "missing_primary_factors": sorted(expected_primary - pred_primary),
        "expected_contextual_factors": sorted(expected_contextual),
        "mentioned_contextual_factors": sorted(pred_contextual),
        "missing_contextual_factors": sorted(expected_contextual - pred_contextual),
        "expected_causal_chain_nodes": sorted(expected_chain),
        "causal_chain": sorted(pred_chain),
        "missing_causal_chain_nodes": sorted(expected_chain - pred_chain),
        "causal_reasoning_steps": causal_reasoning_steps,
        "counterfactual_sentence": str(prediction.get("counterfactual_sentence", "")),
        "engineer_trace_sentence": str(prediction.get("engineer_trace_sentence", "")),
        "unsupported_factors": sorted(unsupported),
        "ignored_nonfactor_items": sorted(ignored_nonfactors),
        "model_layer_localization": model_layer,
        "model_layer_localization_rationale": model_layer_rationale,
    }


def summarize_exp03_metric_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Summarize Exp03 metric rows."""

    denominator = float(len(rows)) if rows else 1.0
    present_denominator = float(sum(int(row["prediction_present"]) for row in rows)) or 1.0
    by_effect: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by_action: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by_graph_layer = Counter(
        str(row.get("graph_layer_localization", ""))
        for row in rows
        if str(row.get("graph_layer_localization", ""))
    )
    failure_graph_matrix: Dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        failure_graph_matrix[str(row.get("failure_layer", ""))][
            str(row.get("graph_layer_localization", ""))
        ] += 1
        for bucket in (
            by_effect[str(row.get("expected_effect", ""))],
            by_action[str(row.get("expected_action", ""))],
        ):
            bucket["total"] += 1
            bucket["present"] += int(row["prediction_present"])
            bucket["action_correct"] += int(row["action_mention_correct"])
            bucket["counterfactual_correct"] += int(row["counterfactual_sentence_correct"])
            bucket["graph_contradiction"] += int(row["graph_contradiction"])

    return {
        "record_count": len(rows),
        "prediction_coverage": sum(int(row["prediction_present"]) for row in rows) / denominator,
        "parse_error_count": sum(int(row["parse_error"]) for row in rows),
        "action_mention_accuracy": mean_present(rows, "action_mention_correct", present_denominator),
        "advice_action_consistency": mean_present(
            rows, "advice_action_consistency", present_denominator
        ),
        "natural_language_advice_consistency": mean_present(
            rows, "natural_language_advice_consistency", present_denominator
        ),
        "human_readable_advice_rate": mean_present(
            rows, "human_readable_advice", present_denominator
        ),
        "label_only_advice_rate": mean_present(
            rows, "label_only_advice", present_denominator
        ),
        "driver_advice_template_leakage_rate": mean_present(
            rows, "driver_advice_template_leakage", present_denominator
        ),
        "driver_advice_counterfactual_leakage_rate": mean_present(
            rows, "driver_advice_counterfactual_leakage", present_denominator
        ),
        "driver_advice_quality_proxy": mean_present(
            rows, "driver_advice_quality_proxy", present_denominator
        ),
        "primary_factor_f1": mean_present(rows, "primary_factor_f1", present_denominator),
        "primary_factor_exact_accuracy": mean_present(
            rows, "primary_factor_exact", present_denominator
        ),
        "contextual_factor_f1": mean_present(rows, "contextual_factor_f1", present_denominator),
        "contextual_factor_exact_accuracy": mean_present(
            rows, "contextual_factor_exact", present_denominator
        ),
        "causal_chain_completeness": mean_present(
            rows, "causal_chain_completeness", present_denominator
        ),
        "counterfactual_sentence_accuracy": mean_present(
            rows, "counterfactual_sentence_correct", present_denominator
        ),
        "unsupported_factor_rate": mean_present(
            rows, "unsupported_factor_rate", present_denominator
        ),
        "graph_contradiction_rate": mean_present(rows, "graph_contradiction", present_denominator),
        "graph_layer_localization_distribution": summarize_counts(
            by_graph_layer, denominator
        ),
        "failure_layer_by_graph_layer": summarize_counter_matrix(failure_graph_matrix),
        "per_expected_effect": summarize_group(by_effect),
        "per_expected_action": summarize_group(by_action),
        "rows": rows,
    }


def reference_keys(reference: Dict[str, object]) -> Dict[str, object]:
    intervention = dict(reference.get("intervention", {}) or {})
    expected_action = str(
        reference.get("graph_derived_action") or reference.get("factual_action", "")
    ).strip().lower()
    return {
        "record_id": str(reference.get("record_id", "")),
        "sample_id": str(reference.get("sample_id", "")),
        "dataset": str(reference.get("dataset", "")),
        "split": str(reference.get("split", "")),
        "condition_id": str(reference.get("condition_id", "")),
        "condition_family": str(reference.get("condition_family", "")),
        "scene_type": str(reference.get("scene_type", "")),
        "intervention_variable": str(intervention.get("variable_name", "")),
        "expected_action": expected_action,
        "expected_effect": str(reference.get("expected_effect", "")),
        "expected_cf_action": str(reference.get("expected_cf_action", "")),
    }


def factor_universe(reference: Dict[str, object]) -> set[str]:
    source_state = dict(reference.get("source_state", {}) or {})
    graph_facts = dict(reference.get("graph_facts", {}) or {})
    nodes = {
        str(node.get("name", ""))
        for node in graph_facts.get("nodes", []) or []
        if isinstance(node, dict) and node.get("name")
    }
    edges = {
        str(edge.get("source", ""))
        for edge in graph_facts.get("edges", []) or []
        if isinstance(edge, dict)
    } | {
        str(edge.get("target", ""))
        for edge in graph_facts.get("edges", []) or []
        if isinstance(edge, dict)
    }
    return (
        set(str(key) for key in source_state)
        | set(str(item) for item in reference.get("source_primary_factors", []) or [])
        | set(str(item) for item in reference.get("source_contextual_factors", []) or [])
        | nodes
        | edges
        | {"ego_action", "no_active_hazard"}
    )


def localize_graph_layer(
    *,
    reference: Dict[str, object],
    failure_layer: str,
    missing_primary: Iterable[str],
    missing_contextual: Iterable[str],
    missing_chain: Iterable[str],
    unsupported: Iterable[str],
) -> tuple[str, str, List[str]]:
    """Project an Exp03 failure type back onto the Exp01 layered graph schema."""

    failure_layer = str(failure_layer or "")
    if failure_layer == "none":
        return "none", "", []
    if failure_layer == "output_schema":
        return "output_protocol", "model_output_could_not_be_scored_as_advice_json", []
    if failure_layer in {"advice_language", "action_decision"}:
        return "L4_driving_advice", f"{failure_layer}_failure_affects_final_advice", ["ego_action"]
    if failure_layer == "counterfactual_trace":
        nodes = graph_nodes_for_trace(reference)
        return (
            "L3_counterfactual_reasoning",
            "counterfactual_trace_failure_maps_to_counterfactual_reasoning_layer",
            nodes,
        )

    if failure_layer == "primary_factor":
        nodes = sorted(set(str(item) for item in missing_primary if str(item)))
        layer = earliest_graph_layer(reference, nodes) or "L1_scene_understanding"
        return layer, "missing_primary_factor_mapped_to_graph_node_layer", nodes
    if failure_layer == "contextual_factor":
        nodes = sorted(set(str(item) for item in missing_contextual if str(item)))
        layer = earliest_graph_layer(reference, nodes) or "L1_scene_understanding"
        return layer, "missing_contextual_factor_mapped_to_graph_node_layer", nodes
    if failure_layer == "causal_chain":
        nodes = sorted(set(str(item) for item in missing_chain if str(item)))
        layer = earliest_graph_layer(reference, nodes) or "L2_planning_constraints"
        return layer, "missing_causal_chain_node_mapped_to_graph_node_layer", nodes
    if failure_layer == "graph_topology":
        nodes = sorted(set(str(item) for item in unsupported if str(item)))
        layer = earliest_graph_layer(reference, nodes) or "unmapped_graph_topology"
        return layer, "unsupported_or_contradictory_graph_node_layer", nodes
    return "unmapped_failure_layer", f"no_graph_layer_mapping_for_{failure_layer}", []


def graph_nodes_for_trace(reference: Dict[str, object]) -> List[str]:
    trace = dict(reference.get("expected_counterfactual_trace", {}) or {})
    nodes = [
        str(item)
        for item in trace.get("trace_nodes", []) or []
        if str(item)
    ]
    variable = str(trace.get("intervention_variable", "") or "")
    if variable:
        nodes.append(variable)
    return sorted(set(nodes))


def earliest_graph_layer(reference: Dict[str, object], nodes: Iterable[str]) -> str:
    layer_map = graph_node_layer_map(reference)
    candidate_layers = [
        layer_map[node]
        for node in nodes
        if node in layer_map and layer_map[node] in GRAPH_LAYER_ORDER
    ]
    if not candidate_layers:
        return ""
    return sorted(candidate_layers, key=lambda layer: GRAPH_LAYER_ORDER[layer])[0]


def graph_node_layer_map(reference: Dict[str, object]) -> Dict[str, str]:
    graph_facts = dict(reference.get("graph_facts", {}) or {})
    layer_map: Dict[str, str] = {}
    for node in graph_facts.get("nodes", []) or []:
        if not isinstance(node, dict):
            continue
        name = str(node.get("name", "") or "")
        layer = str(node.get("layer", "") or "")
        if name and layer:
            layer_map[name] = layer
    layer_map.setdefault("no_active_hazard", "L2_planning_constraints")
    layer_map.setdefault("ego_action", "L4_driving_advice")
    for action in ACTION_LABELS:
        layer_map.setdefault(action, "L4_driving_advice")
    return layer_map


def counterfactual_sentence_matches(
    reference: Dict[str, object],
    prediction: Dict[str, object],
) -> bool:
    sentence = str(
        prediction.get("engineer_trace_sentence")
        or prediction.get("counterfactual_sentence", "")
    ).lower()
    if not sentence:
        return False
    intervention = dict(reference.get("intervention", {}) or {})
    variable = str(intervention.get("variable_name", "")).lower()
    source_value = str(intervention.get("source_value", "")).lower()
    target_value = str(intervention.get("target_value", "")).lower()
    expected_effect = str(reference.get("expected_effect", "")).lower()
    expected_cf_action = str(reference.get("expected_cf_action", "")).lower()
    if variable and variable not in sentence:
        return False
    if source_value and not value_in_counterfactual_sentence(source_value, sentence):
        return False
    if target_value and not value_in_counterfactual_sentence(target_value, sentence):
        return False
    if expected_cf_action and not action_in_text(expected_cf_action, sentence):
        return False
    if expected_effect and expected_effect not in sentence:
        return False
    return True


def value_in_counterfactual_sentence(value: str, sentence: str) -> bool:
    normalized = str(value).strip().lower()
    if not normalized:
        return True
    aliases = {
        "true": {"true", "present", "yes"},
        "false": {"false", "absent", "none", "no"},
    }.get(normalized, {normalized})
    return any(re.search(rf"\b{re.escape(alias)}\b", sentence) for alias in aliases)


def action_in_text(action: str, text: str) -> bool:
    if not action:
        return False
    lowered = text.lower()
    if action == "go":
        return "go" in lowered or "proceed" in lowered or "continue" in lowered
    if action == "stop":
        return "stop" in lowered or "halt" in lowered
    if action == "yield":
        return "yield" in lowered or "slow" in lowered or "give way" in lowered
    return action in lowered


def advice_word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_]+", str(text)))


def is_label_only_advice(text: str) -> bool:
    normalized = re.sub(r"[^a-z]+", "", str(text).strip().lower())
    return normalized in ACTION_LABELS


def is_human_readable_advice(text: str) -> bool:
    stripped = str(text).strip()
    return bool(stripped) and not is_label_only_advice(stripped) and advice_word_count(stripped) >= MIN_ADVICE_WORDS


def has_driver_template_leakage(text: str) -> bool:
    lowered = str(text or "").lower()
    forbidden_tokens = {
        "expected_cf_action",
        "expected_effect",
        "must_change",
        "must_keep",
        "graph_derived_action",
        "action_contract",
        "counterfactual_sentence_contract",
        "engineer_trace_sentence",
        "driver_advice_text",
        "advice_text",
        "ego_action",
    }
    if any(token in lowered for token in forbidden_tokens):
        return True
    if re.search(r"\bexpected_[a-z0-9_]*\b", lowered):
        return True
    if re.search(r"\b[a-z]+_[a-z0-9_]*\b", lowered):
        return True
    return False


def has_driver_counterfactual_leakage(reference: Dict[str, object], text: str) -> bool:
    """Flag what-if/future-state language inside human-facing driver advice."""

    lowered = str(text or "").lower()
    if not lowered.strip():
        return False
    counterfactual_patterns = [
        r"\bif\b",
        r"\bwould\b",
        r"\bcould\b",
        r"\bmight\b",
        r"\bwere\b",
        r"\bchanged?\b",
        r"\bincreased?\b",
        r"\bdecreased?\b",
        r"\breduc(?:e|ed|ing)\b",
        r"\bset\s+to\b",
        r"\bfrom\s+\w+\s+to\s+\w+\b",
        r"\buntil\s+it\s+turns\b",
        r"\bturns?\s+(?:green|red|stop|none|low|medium|high)\b",
    ]
    if any(re.search(pattern, lowered) for pattern in counterfactual_patterns):
        return True
    return intervention_target_state_mentioned(reference, lowered)


def intervention_target_state_mentioned(reference: Dict[str, object], lowered_text: str) -> bool:
    intervention = dict(reference.get("intervention", {}) or {})
    variable = str(intervention.get("variable_name", "")).strip().lower()
    source_value = str(intervention.get("source_value", "")).strip().lower()
    target_value = str(intervention.get("target_value", "")).strip().lower()
    if not variable or not target_value or source_value == target_value:
        return False
    variable_terms = variable_text_terms(variable)
    target_terms = counterfactual_value_aliases(target_value)
    return any(term in lowered_text for term in variable_terms) and any(
        re.search(rf"\b{re.escape(term)}\b", lowered_text) for term in target_terms
    )


def variable_text_terms(variable: str) -> set[str]:
    phrase = variable.replace("_", " ")
    terms = {variable, phrase}
    semantic_terms = {
        "adjacent_lane_blocked": {"adjacent lane", "lane"},
        "front_obstacle_presence": {"front obstacle", "obstacle"},
        "pedestrian_crossing_status": {"pedestrian crossing", "crossing"},
        "pedestrian_presence": {"pedestrian"},
        "traffic_light_state": {"traffic light", "light"},
        "traffic_sign_state": {"traffic sign", "sign"},
        "vehicle_density": {"vehicle density", "traffic density", "density"},
    }
    terms.update(semantic_terms.get(variable, set()))
    return {term for term in terms if term}


def counterfactual_value_aliases(value: str) -> set[str]:
    normalized = str(value).strip().lower()
    aliases = {
        "true": {"true", "present", "visible", "yes"},
        "false": {"false", "absent", "not present", "none", "no"},
        "none": {"none", "absent", "no"},
    }.get(normalized, {normalized})
    return {alias for alias in aliases if alias}


def normalize_layer_localization(value: object) -> str:
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "scene": "scene_state",
        "state": "scene_state",
        "scene_variable": "scene_state",
        "primary": "primary_factor",
        "primary_factors": "primary_factor",
        "context": "contextual_factor",
        "contextual": "contextual_factor",
        "contextual_factors": "contextual_factor",
        "graph": "graph_topology",
        "topology": "graph_topology",
        "counterfactual": "counterfactual_trace",
        "trace": "counterfactual_trace",
        "language": "advice_language",
        "advice": "advice_language",
        "output": "advice_language",
    }
    raw = aliases.get(raw, raw)
    allowed = {
        "scene_state",
        "primary_factor",
        "contextual_factor",
        "graph_topology",
        "counterfactual_trace",
        "advice_language",
        "action_decision",
        "causal_chain",
        "output_schema",
        "none",
    }
    return raw if raw in allowed else ""


def classify_failure_layer(
    *,
    action_correct: int,
    human_readable: bool,
    label_only: bool,
    template_leakage: bool,
    counterfactual_leakage: bool,
    primary_f1: float,
    contextual_f1: float,
    chain_completeness: float,
    counterfactual_correct: int,
    unsupported: set[str],
    graph_contradiction: bool,
) -> tuple[str, str]:
    if not action_correct:
        return "action_decision", "mentioned_action_does_not_match_expected_action"
    if label_only:
        return "advice_language", "advice_text_is_only_an_action_label"
    if not human_readable:
        return "advice_language", "advice_text_is_too_short_or_not_a_sentence"
    if template_leakage:
        return "advice_language", "driver_advice_contains_audit_or_schema_tokens"
    if counterfactual_leakage:
        return "advice_language", "driver_advice_contains_counterfactual_or_future_state"
    if unsupported or graph_contradiction:
        return "graph_topology", "advice_mentions_unsupported_or_contradictory_graph_facts"
    if primary_f1 < 1.0:
        return "primary_factor", "primary_factor_grounding_is_incomplete"
    if chain_completeness < 1.0:
        return "causal_chain", "causal_chain_omits_expected_nodes"
    if not counterfactual_correct:
        return "counterfactual_trace", "counterfactual_sentence_does_not_match_expected_trace"
    if contextual_f1 < 1.0:
        return "contextual_factor", "contextual_factor_grounding_is_incomplete"
    return "none", ""


def subset_recall(pred: Iterable[str], gold: Iterable[str]) -> float:
    gold_set = set(str(item) for item in gold if str(item))
    if not gold_set:
        return 1.0
    pred_set = set(str(item) for item in pred if str(item))
    return len(pred_set & gold_set) / float(len(gold_set))


def mean_present(rows: List[Dict[str, object]], key: str, denominator: float) -> float:
    return sum(float(row.get(key, 0.0)) for row in rows if int(row["prediction_present"])) / denominator


def summarize_counts(counts: Counter[str], denominator: float) -> Dict[str, Dict[str, float]]:
    return {
        name: {
            "count": int(count),
            "rate": count / denominator,
        }
        for name, count in sorted(counts.items())
    }


def summarize_counter_matrix(
    matrix: Dict[str, Counter[str]],
) -> Dict[str, Dict[str, int]]:
    return {
        row_name: {
            column_name: int(count)
            for column_name, count in sorted(counts.items())
            if column_name
        }
        for row_name, counts in sorted(matrix.items())
    }


def summarize_group(group: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    for name, counts in sorted(group.items()):
        denominator = counts["total"] or 1.0
        result[name] = {
            "record_count": int(counts["total"]),
            "coverage": counts["present"] / denominator,
            "action_mention_accuracy": counts["action_correct"] / denominator,
            "counterfactual_sentence_accuracy": counts["counterfactual_correct"] / denominator,
            "graph_contradiction_rate": counts["graph_contradiction"] / denominator,
        }
    return result


def normalize_action(value: object) -> str:
    raw = str(value or "").strip().lower()
    if raw in {"go", "stop", "yield"}:
        return raw
    if "stop" in raw or "halt" in raw:
        return "stop"
    if "yield" in raw or "give way" in raw:
        return "yield"
    if "go" in raw or "proceed" in raw or "continue" in raw:
        return "go"
    return raw


def split_factor_tokens(value: Iterable[object]) -> tuple[set[str], set[str]]:
    factors: set[str] = set()
    ignored: set[str] = set()
    for item in value:
        token = str(item).strip()
        if not token:
            continue
        if token.lower() in NON_FACTOR_UNSUPPORTED_ITEMS:
            ignored.add(token.lower())
            continue
        factors.add(token)
    return factors, ignored


def normalize_text_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return normalize_factor_list(value)
    if isinstance(value, dict):
        return [str(item).strip() for item in value.values() if str(item).strip()]
    if isinstance(value, Iterable):
        items = []
        for item in value:
            if isinstance(item, dict):
                items.extend(str(v).strip() for v in item.values() if str(v).strip())
            elif str(item).strip():
                items.append(str(item).strip())
        return items
    return [str(value).strip()]
