"""Gold-label metrics for Experiment 01 graph construction."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence

from cardle.definitions.constants import DECISION_NODE


EDGE_SOURCE_VARIABLES = (
    "pedestrian_presence",
    "pedestrian_crossing_status",
    "traffic_light_state",
    "traffic_sign_state",
    "front_obstacle_presence",
    "adjacent_lane_blocked",
    "vehicle_density",
    "two_wheeler_presence",
)


def compute_gold_metric_row(
    record: Dict[str, object],
    gold: Dict[str, object],
) -> Dict[str, object]:
    graph = record["graph"]
    pred_action = str(graph["suggested_action"])
    gold_action = str(gold["gold_action"])
    pred_primary = normalize_primary_factors(graph.get("primary_factors", []), pred_action)
    gold_primary = normalize_primary_factors(gold.get("primary_factors", []), gold_action)
    pred_interventions = graph.get("candidate_interventions", [])
    gold_interventions = gold.get("interventions", [])
    pred_variables = dict(graph.get("variable_state", {}) or {})
    gold_variables = dict(gold.get("gold_variables", {}) or {})

    cec_flags: List[int] = []
    iss_num: Dict[str, int] = defaultdict(int)
    iss_den: Dict[str, int] = defaultdict(int)
    pred_interventions_by_var = {
        str(intervention.get("variable_name")): intervention
        for intervention in pred_interventions
    }

    for gold_intervention in gold_interventions:
        variable_name = str(gold_intervention["variable_name"])
        action_effect = str(gold_intervention["action_effect"])
        pred_intervention = pred_interventions_by_var.get(variable_name)
        pred_cf_action = pred_action
        if pred_intervention is not None:
            pred_cf_action = str(
                pred_intervention.get("coupled_updates", {}).get("ego_action", pred_action)
            )
        observed_change = pred_cf_action != pred_action

        if action_effect in {"must_change", "no_change"}:
            target_change = action_effect == "must_change"
            cec_flags.append(int(observed_change == target_change))
        if action_effect == "must_change":
            iss_den[variable_name] += 1
            iss_num[variable_name] += int(observed_change)

    gold_intervention_vars = [
        str(intervention["variable_name"]) for intervention in gold_interventions
    ]
    pred_intervention_vars = [
        str(intervention["variable_name"]) for intervention in pred_interventions
    ]

    return {
        "sample_id": record["sample"]["sample_id"],
        "scene_type": str(gold.get("scene_type", "")),
        "primary_sampling_stratum": str(
            gold.get("sampling_metadata", {}).get("primary_sampling_stratum")
            or gold.get("primary_sampling_stratum", "")
        ),
        "gold_action": gold_action,
        "pred_action": pred_action,
        "action_correct": int(gold_action == pred_action),
        "factor_value_accuracy": factor_value_accuracy(pred_variables, gold_variables),
        "factor_extraction_f1": set_f1(pred_primary, gold_primary),
        "primary_factor_accuracy": int(set(pred_primary) == set(gold_primary)),
        "intervention_variable_f1": set_f1(pred_intervention_vars, gold_intervention_vars),
        "graph_completeness": graph_completeness(pred_variables, gold_variables),
        "action_path_f1": action_path_f1(graph, gold_primary),
        "action_path_exact": action_path_exact(graph, gold_primary),
        "mismatch_flags": mismatch_flags(
            gold_action=gold_action,
            pred_action=pred_action,
            pred_variables=pred_variables,
            gold_variables=gold_variables,
            pred_primary=pred_primary,
            gold_primary=gold_primary,
            pred_intervention_vars=pred_intervention_vars,
            gold_intervention_vars=gold_intervention_vars,
        ),
        "cec_flags": cec_flags,
        "iss_num": dict(iss_num),
        "iss_den": dict(iss_den),
    }


def summarize_gold_metric_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    denominator = float(len(rows))
    cec_flags: List[int] = []
    iss_num: Dict[str, int] = defaultdict(int)
    iss_den: Dict[str, int] = defaultdict(int)
    flag_counts: Counter[str] = Counter()

    for row in rows:
        cec_flags.extend(int(flag) for flag in row["cec_flags"])
        flag_counts.update(str(flag) for flag in row.get("mismatch_flags", []) or [])
        for variable_name, count in row["iss_num"].items():
            iss_num[variable_name] += int(count)
        for variable_name, count in row["iss_den"].items():
            iss_den[variable_name] += int(count)

    iss_per_variable = {
        variable_name: iss_num[variable_name] / float(iss_den[variable_name])
        for variable_name in sorted(iss_den)
        if iss_den[variable_name]
    }
    iss_macro = (
        sum(iss_per_variable.values()) / float(len(iss_per_variable))
        if iss_per_variable
        else 0.0
    )

    return {
        "gold_action_accuracy": sum(row["action_correct"] for row in rows) / denominator,
        "factor_value_accuracy": (
            sum(row["factor_value_accuracy"] for row in rows) / denominator
        ),
        "factor_extraction_f1": sum(row["factor_extraction_f1"] for row in rows) / denominator,
        "primary_factor_accuracy": (
            sum(row["primary_factor_accuracy"] for row in rows) / denominator
        ),
        "intervention_variable_f1": (
            sum(row["intervention_variable_f1"] for row in rows) / denominator
        ),
        "graph_completeness": sum(row["graph_completeness"] for row in rows) / denominator,
        "action_path_f1": sum(row["action_path_f1"] for row in rows) / denominator,
        "action_path_exact": sum(row["action_path_exact"] for row in rows) / denominator,
        "CEC": sum(cec_flags) / float(len(cec_flags)) if cec_flags else 0.0,
        "ISS_macro": iss_macro,
        "ISS_per_variable": iss_per_variable,
        "mismatch_flag_counts": dict(sorted(flag_counts.items())),
        "gold_metric_rows": rows,
    }


def summarize_gold_metric_rows_by_key(
    rows: List[Dict[str, object]],
    key: str,
) -> Dict[str, Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        group_name = str(row.get(key, "") or "unknown")
        grouped[group_name].append(row)

    summaries = {}
    for group_name, group_rows in sorted(grouped.items()):
        group_summary = summarize_gold_metric_rows(group_rows)
        group_summary.pop("gold_metric_rows", None)
        group_summary["record_count"] = len(group_rows)
        summaries[group_name] = group_summary
    return summaries


def normalize_primary_factors(factors: Sequence[str], action: str) -> List[str]:
    normalized = [str(factor) for factor in factors if str(factor) != "no_active_hazard"]
    if not normalized and action == "go":
        return ["no_active_hazard"]
    return normalized


def set_f1(pred: Sequence[str], gold: Sequence[str]) -> float:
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


def factor_value_accuracy(
    pred_variables: Dict[str, object],
    gold_variables: Dict[str, object],
) -> float:
    """Mean exact-match accuracy over reviewed gold variable values."""

    if not gold_variables:
        return 0.0
    correct = 0
    for key, gold_value in gold_variables.items():
        correct += int(canonical_value(pred_variables.get(key)) == canonical_value(gold_value))
    return correct / float(len(gold_variables))


def graph_completeness(
    pred_variables: Dict[str, object],
    gold_variables: Dict[str, object],
) -> float:
    """Fraction of reviewed gold variables represented in the graph state."""

    if not gold_variables:
        return 0.0
    present = sum(1 for key in gold_variables if key in pred_variables)
    return present / float(len(gold_variables))


def action_path_f1(graph: Dict[str, object], gold_primary: Sequence[str]) -> float:
    """F1 over source variables with a graph path into the ego-action node."""

    if not graph.get("edges"):
        return 0.0
    return set_f1(
        predicted_action_path_sources(graph),
        expected_action_path_sources(gold_primary),
    )


def action_path_exact(graph: Dict[str, object], gold_primary: Sequence[str]) -> int:
    if not graph.get("edges"):
        return 0
    return int(
        set(predicted_action_path_sources(graph)) == set(expected_action_path_sources(gold_primary))
    )


def expected_action_path_sources(gold_primary: Sequence[str]) -> List[str]:
    return [
        str(factor)
        for factor in gold_primary
        if str(factor) in EDGE_SOURCE_VARIABLES and str(factor) != "no_active_hazard"
    ]


def predicted_action_path_sources(graph: Dict[str, object]) -> List[str]:
    """Return scene variables that can reach the decision node through graph edges."""

    adjacency: Dict[str, set[str]] = defaultdict(set)
    for edge in graph.get("edges", []) or []:
        source = str(edge.get("source", ""))
        target = str(edge.get("target", ""))
        if source and target:
            adjacency[source].add(target)

    sources = []
    for variable_name in EDGE_SOURCE_VARIABLES:
        if has_path(adjacency, variable_name, DECISION_NODE):
            sources.append(variable_name)
    return sources


def mismatch_flags(
    gold_action: str,
    pred_action: str,
    pred_variables: Dict[str, object],
    gold_variables: Dict[str, object],
    pred_primary: Sequence[str],
    gold_primary: Sequence[str],
    pred_intervention_vars: Sequence[str],
    gold_intervention_vars: Sequence[str],
) -> List[str]:
    flags = []
    if pred_action != gold_action:
        flags.append("action_mismatch")
    if factor_value_accuracy(pred_variables, gold_variables) < 1.0:
        flags.append("scene_variable_mismatch")
    if set(pred_primary) != set(gold_primary):
        flags.append("primary_factor_mismatch")
    if set(pred_intervention_vars) != set(gold_intervention_vars):
        flags.append("intervention_set_mismatch")
    if not flags:
        flags.append("review_pass_candidate")
    return flags


def has_path(adjacency: Dict[str, set[str]], source: str, target: str) -> bool:
    if source == target:
        return True
    visited = set()
    stack = [source]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        for next_node in adjacency.get(node, set()):
            if next_node == target:
                return True
            stack.append(next_node)
    return False


def canonical_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip().lower()
