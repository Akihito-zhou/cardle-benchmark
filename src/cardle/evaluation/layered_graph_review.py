"""Human-review export for layered causal graph records."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from cardle.utils.io_utils import read_json, read_jsonl, write_json


LAYER_ORDER = (
    "L0_perception_evidence",
    "L1_scene_understanding",
    "L2_planning_constraints",
    "L3_counterfactual_reasoning",
    "L4_driving_advice",
    "unlayered",
)


def export_layered_graph_review(
    records_path: Path,
    gold_dir: Path,
    output_json: Path,
    output_markdown: Path | None = None,
) -> Dict[str, object]:
    """Export a per-sample human-review report for layered graph chains."""

    records = read_jsonl(records_path)
    gold_labels = _load_gold_labels(gold_dir)
    rows = []

    records_by_sample_id = {
        str(record["sample"]["sample_id"]): record
        for record in records
    }
    for sample_id, gold in sorted(gold_labels.items()):
        record = records_by_sample_id.get(sample_id)
        if record is None:
            rows.append(
                {
                    "sample_id": sample_id,
                    "missing_record": True,
                    "review_flags": ["missing_record"],
                }
            )
            continue
        rows.append(_build_review_row(record, gold))

    review = _summarize_review(
        records_path=records_path,
        gold_dir=gold_dir,
        rows=rows,
        total_records=len(records),
        total_gold_labels=len(gold_labels),
    )
    write_json(output_json, review)
    if output_markdown is not None:
        output_markdown.parent.mkdir(parents=True, exist_ok=True)
        output_markdown.write_text(_format_markdown(review), encoding="utf-8")
    return review


def _load_gold_labels(gold_dir: Path) -> Dict[str, Dict[str, object]]:
    labels = {}
    for path in sorted(gold_dir.glob("*.json")):
        payload = read_json(path)
        labels[str(payload["sample_id"])] = payload
    return labels


def _build_review_row(record: Dict[str, object], gold: Dict[str, object]) -> Dict[str, object]:
    graph = record["graph"]
    sample = record["sample"]
    variable_state = graph.get("variable_state", {})
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    gold_variables = gold.get("gold_variables", {})

    pred_action = str(graph.get("suggested_action"))
    gold_action = str(gold.get("gold_action"))
    pred_primary = _normalize_primary_factors(graph.get("primary_factors", []), pred_action)
    gold_primary = _normalize_primary_factors(gold.get("primary_factors", []), gold_action)
    pred_interventions = [
        str(intervention.get("variable_name"))
        for intervention in graph.get("candidate_interventions", [])
    ]
    gold_interventions = [
        str(intervention.get("variable_name"))
        for intervention in gold.get("interventions", [])
    ]

    variable_comparison = []
    for variable_name, gold_value in gold_variables.items():
        if variable_name == "scene_location":
            continue
        pred_value = variable_state.get(variable_name, "__missing__")
        variable_comparison.append(
            {
                "variable": variable_name,
                "gold": gold_value,
                "pred": pred_value,
                "match": pred_value == gold_value,
            }
        )

    layer_nodes = _group_nodes_by_layer(nodes)
    layer_edges = _group_edges_by_transition(edges)
    review_flags = _build_review_flags(
        graph_schema=str(variable_state.get("graph_schema", "")),
        pred_action=pred_action,
        gold_action=gold_action,
        pred_primary=pred_primary,
        gold_primary=gold_primary,
        variable_comparison=variable_comparison,
        pred_interventions=pred_interventions,
        gold_interventions=gold_interventions,
        counterfactual_probe_targets=variable_state.get("counterfactual_probe_targets", []),
    )

    return {
        "sample_id": sample["sample_id"],
        "scene_name": sample["scene_name"],
        "scene_type": gold.get("scene_type"),
        "graph_schema": variable_state.get("graph_schema", "flat_or_unset"),
        "perception_prefill_enabled": variable_state.get("perception_prefill_enabled", False),
        "perception_prefill_model": variable_state.get("perception_prefill_model", ""),
        "gold_action": gold_action,
        "pred_action": pred_action,
        "gold_primary_factors": gold_primary,
        "pred_primary_factors": pred_primary,
        "gold_intervention_vars": gold_interventions,
        "pred_intervention_vars": pred_interventions,
        "counterfactual_probe_targets": list(
            variable_state.get("counterfactual_probe_targets", []) or []
        ),
        "active_interaction_constraints": list(
            variable_state.get("active_interaction_constraints", []) or []
        ),
        "variable_comparison": variable_comparison,
        "layer_nodes": layer_nodes,
        "layer_edges": layer_edges,
        "causal_propagation_trace": list(
            variable_state.get("causal_propagation_trace", []) or []
        ),
        "review_flags": review_flags,
        "human_review": {
            "chain_correct": None,
            "needs_rule_change": None,
            "error_source": "",
            "notes": "",
        },
    }


def _group_nodes_by_layer(nodes: Iterable[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for node in nodes:
        layer = str(node.get("layer", "") or "unlayered")
        grouped[layer].append(
            {
                "name": node.get("name"),
                "value": node.get("value"),
                "node_type": node.get("node_type", ""),
                "provenance": node.get("provenance", ""),
                "notes": node.get("notes", ""),
            }
        )
    return {layer: grouped[layer] for layer in LAYER_ORDER if grouped.get(layer)}


def _group_edges_by_transition(edges: Iterable[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for edge in edges:
        transition = str(edge.get("evidence", {}).get("layer_transition", "") or "unlayered")
        grouped[transition].append(
            {
                "source": edge.get("source"),
                "relation": edge.get("relation"),
                "target": edge.get("target"),
                "rationale": edge.get("rationale", ""),
            }
        )
    return dict(sorted(grouped.items()))


def _build_review_flags(
    graph_schema: str,
    pred_action: str,
    gold_action: str,
    pred_primary: List[str],
    gold_primary: List[str],
    variable_comparison: List[Dict[str, object]],
    pred_interventions: List[str],
    gold_interventions: List[str],
    counterfactual_probe_targets: List[str],
) -> List[str]:
    flags = []
    if graph_schema != "layered_causal_graph_v1":
        flags.append("not_layered_graph")
    if pred_action != gold_action:
        flags.append("advice_mismatch")
    if set(pred_primary) != set(gold_primary):
        flags.append("primary_factor_mismatch")
    if any(not item["match"] for item in variable_comparison):
        flags.append("scene_variable_mismatch")
    if set(pred_interventions) != set(gold_interventions):
        flags.append("intervention_set_mismatch")

    gold_probe_targets = [factor for factor in gold_primary if factor != "no_active_hazard"]
    if set(counterfactual_probe_targets) != set(gold_probe_targets):
        flags.append("counterfactual_probe_mismatch")
    if not flags:
        flags.append("review_pass_candidate")
    return flags


def _summarize_review(
    records_path: Path,
    gold_dir: Path,
    rows: List[Dict[str, object]],
    total_records: int,
    total_gold_labels: int,
) -> Dict[str, object]:
    flag_counts: Counter[str] = Counter()
    layer_counts: Counter[str] = Counter()
    transition_counts: Counter[str] = Counter()

    for row in rows:
        flag_counts.update(row.get("review_flags", []))
        for layer_name, layer_nodes in row.get("layer_nodes", {}).items():
            layer_counts[layer_name] += len(layer_nodes)
        for transition, transition_edges in row.get("layer_edges", {}).items():
            transition_counts[transition] += len(transition_edges)

    return {
        "records_path": str(records_path),
        "gold_dir": str(gold_dir),
        "total_records": total_records,
        "total_gold_labels": total_gold_labels,
        "reviewed_gold_records": len(rows),
        "review_flag_counts": dict(sorted(flag_counts.items())),
        "node_layer_counts": dict(layer_counts),
        "edge_transition_counts": dict(sorted(transition_counts.items())),
        "rows": rows,
    }


def _format_markdown(review: Dict[str, object]) -> str:
    lines = [
        "# Layered Causal Graph Review",
        "",
        f"- Records: `{review['records_path']}`",
        f"- Gold labels: `{review['gold_dir']}`",
        f"- Gold records in review: {review['reviewed_gold_records']} / {review['total_gold_labels']}",
        "",
        "## Aggregate",
        "",
        _format_mapping("Review flags", review["review_flag_counts"]),
        _format_mapping("Node layers", review["node_layer_counts"]),
        _format_mapping("Edge transitions", review["edge_transition_counts"]),
        "",
        "## Human Review Checklist",
        "",
        "- Confirm whether each perception evidence node is visually plausible.",
        "- Confirm whether each scene-understanding variable matches the gold label.",
        "- Confirm whether planning constraints are activated only by action-relevant variables.",
        "- Confirm whether counterfactual probes target the true primary causal factors.",
        "- Confirm whether the final driving advice follows from the validated causal chain.",
        "",
        "## Sample Reviews",
        "",
    ]

    for index, row in enumerate(review["rows"], start=1):
        lines.extend(_format_row_markdown(index, row))
    return "\n".join(lines).rstrip() + "\n"


def _format_row_markdown(index: int, row: Dict[str, object]) -> List[str]:
    if row.get("missing_record"):
        return [
            f"### {index}. `{row['sample_id']}`",
            "",
            "- Missing exp01 record for this gold sample.",
            "",
        ]

    lines = [
        f"### {index}. `{row['sample_id']}`",
        "",
        f"- Scene: `{row['scene_name']}`; type: `{row['scene_type']}`",
        f"- Schema: `{row['graph_schema']}`; prefill: `{row['perception_prefill_enabled']}`; model: `{row['perception_prefill_model']}`",
        f"- Advice: pred=`{row['pred_action']}`; gold=`{row['gold_action']}`",
        f"- Primary factors: pred={row['pred_primary_factors']}; gold={row['gold_primary_factors']}",
        f"- Counterfactual probes: pred={row['counterfactual_probe_targets']}; gold={[factor for factor in row['gold_primary_factors'] if factor != 'no_active_hazard']}",
        f"- Interventions: pred={row['pred_intervention_vars']}; gold={row['gold_intervention_vars']}",
        f"- Review flags: {', '.join(row['review_flags'])}",
        "- Human review:",
        "  - chain_correct: [ ] yes [ ] no",
        "  - needs_rule_change: [ ] yes [ ] no",
        "  - error_source: [ ] vlm_prefill [ ] graph_builder_rule [ ] gold_review_needed [ ] none",
        "  - notes:",
        "",
        "#### Scene Variable Comparison",
        "",
    ]
    for item in row["variable_comparison"]:
        mark = "OK" if item["match"] else "CHECK"
        lines.append(
            f"- `{item['variable']}`: pred=`{item['pred']}`; gold=`{item['gold']}`; {mark}"
        )

    lines.extend(["", "#### Layered Nodes", ""])
    for layer_name, nodes in row["layer_nodes"].items():
        lines.append(f"**{layer_name}**")
        for node in nodes:
            lines.append(
                f"- `{node['name']}` = `{node['value']}` ({node['node_type']})"
            )
        lines.append("")

    lines.extend(["#### Cross-Layer Edges", ""])
    for transition, edges in row["layer_edges"].items():
        lines.append(f"**{transition}**")
        for edge in edges:
            lines.append(
                f"- `{edge['source']}` --{edge['relation']}--> `{edge['target']}`"
            )
        lines.append("")

    lines.extend(["#### Propagation Trace", ""])
    for step in row["causal_propagation_trace"]:
        lines.append(
            f"- `{step['from_layer']}` -> `{step['to_layer']}`: "
            f"`{step['source']}` -> `{step['target']}` = `{step['value']}`"
        )
    lines.append("")
    return lines


def _format_mapping(title: str, mapping: Dict[str, object]) -> str:
    if not mapping:
        return f"### {title}\n\n- none\n"
    lines = [f"### {title}", ""]
    lines.extend(f"- `{key}`: {value}" for key, value in mapping.items())
    return "\n".join(lines) + "\n"


def _normalize_primary_factors(factors: Iterable[str], action: str) -> List[str]:
    normalized = [str(factor) for factor in factors if str(factor) != "no_active_hazard"]
    if not normalized and action == "go":
        return ["no_active_hazard"]
    return normalized
