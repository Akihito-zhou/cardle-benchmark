"""Pilot error analysis for Experiment 01 graph construction."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

from cardle.utils.io_utils import read_json, read_jsonl, write_json


NO_ACTIVE_HAZARD = "no_active_hazard"
VISUAL_OR_HUMAN_VARIABLES = {
    "traffic_light_state",
    "traffic_sign_state",
    "pedestrian_crossing_status",
    "adjacent_lane_blocked",
}


def analyze_exp01_errors(
    records_path: Path,
    gold_dir: Path,
    output_json: Path,
    output_markdown: Path | None = None,
) -> Dict[str, object]:
    """Compare one exp01 variant's graph records against frozen gold labels."""

    records = read_jsonl(records_path)
    gold_labels = _load_gold_labels(gold_dir)
    rows = []

    for record in records:
        sample_id = str(record["sample"]["sample_id"])
        gold = gold_labels.get(sample_id)
        if gold is None:
            continue
        rows.append(_analyze_record(record, gold))

    analysis = _summarize_rows(
        records_path=records_path,
        gold_dir=gold_dir,
        rows=rows,
        total_records=len(records),
        total_gold_labels=len(gold_labels),
    )
    write_json(output_json, analysis)
    if output_markdown is not None:
        output_markdown.parent.mkdir(parents=True, exist_ok=True)
        output_markdown.write_text(_format_markdown(analysis), encoding="utf-8")
    return analysis


def _load_gold_labels(gold_dir: Path) -> Dict[str, Dict[str, object]]:
    labels = {}
    for path in sorted(gold_dir.glob("*.json")):
        payload = read_json(path)
        labels[str(payload["sample_id"])] = payload
    return labels


def _analyze_record(record: Dict[str, object], gold: Dict[str, object]) -> Dict[str, object]:
    graph = record["graph"]
    sample = record["sample"]
    variable_state = graph.get("variable_state", {})
    gold_variables = gold.get("gold_variables", {})
    pred_action = str(graph.get("suggested_action"))
    gold_action = str(gold.get("gold_action"))

    pred_primary = _normalize_primary_factors(graph.get("primary_factors", []), pred_action)
    gold_primary = _normalize_primary_factors(gold.get("primary_factors", []), gold_action)

    variable_mismatches = []
    perception_required = []
    for variable_name, gold_value in gold_variables.items():
        if variable_name == "scene_location":
            continue
        pred_value = variable_state.get(variable_name, "__missing__")
        if pred_value != gold_value:
            variable_mismatches.append(
                {
                    "variable": variable_name,
                    "gold": gold_value,
                    "pred": pred_value,
                }
            )
            if variable_name in VISUAL_OR_HUMAN_VARIABLES:
                perception_required.append(variable_name)

    gold_intervention_vars = [
        str(intervention["variable_name"]) for intervention in gold.get("interventions", [])
    ]
    pred_intervention_vars = [
        str(intervention["variable_name"])
        for intervention in graph.get("candidate_interventions", [])
    ]

    error_tags = []
    if pred_action != gold_action:
        error_tags.append("action_mismatch")
    if set(pred_primary) != set(gold_primary):
        error_tags.append("primary_factor_mismatch")
    if perception_required:
        error_tags.append("perception_required")
    if gold_primary == [NO_ACTIVE_HAZARD] and pred_primary != [NO_ACTIVE_HAZARD]:
        error_tags.append("over_triggered_hazard")
    if "traffic_light_state" in gold_primary and variable_state.get("traffic_light_state") in {
        "__missing__",
        "unknown",
    }:
        error_tags.append("missing_signal_state")
    if "traffic_sign_state" in gold_primary and variable_state.get("traffic_sign_state") in {
        "__missing__",
        "none",
        "unknown",
    }:
        error_tags.append("missing_sign_state")
    if set(pred_intervention_vars) != set(gold_intervention_vars):
        error_tags.append("intervention_set_mismatch")

    return {
        "sample_id": sample["sample_id"],
        "scene_name": sample["scene_name"],
        "scene_type": gold["scene_type"],
        "gold_action": gold_action,
        "pred_action": pred_action,
        "gold_primary_factors": gold_primary,
        "pred_primary_factors": pred_primary,
        "primary_missing": sorted(set(gold_primary) - set(pred_primary)),
        "primary_spurious": sorted(set(pred_primary) - set(gold_primary)),
        "variable_mismatches": variable_mismatches,
        "gold_intervention_vars": gold_intervention_vars,
        "pred_intervention_vars": pred_intervention_vars,
        "intervention_missing": sorted(set(gold_intervention_vars) - set(pred_intervention_vars)),
        "intervention_spurious": sorted(set(pred_intervention_vars) - set(gold_intervention_vars)),
        "error_tags": sorted(set(error_tags)),
    }


def _summarize_rows(
    records_path: Path,
    gold_dir: Path,
    rows: List[Dict[str, object]],
    total_records: int,
    total_gold_labels: int,
) -> Dict[str, object]:
    tag_counts: Counter[str] = Counter()
    variable_mismatch_counts: Counter[str] = Counter()
    primary_missing_counts: Counter[str] = Counter()
    primary_spurious_counts: Counter[str] = Counter()
    scene_type_counts: Counter[str] = Counter()

    for row in rows:
        tag_counts.update(row["error_tags"])
        scene_type_counts[row["scene_type"]] += 1
        variable_mismatch_counts.update(
            mismatch["variable"] for mismatch in row["variable_mismatches"]
        )
        primary_missing_counts.update(row["primary_missing"])
        primary_spurious_counts.update(row["primary_spurious"])

    recommendations = _build_recommendations(
        tag_counts=tag_counts,
        variable_mismatch_counts=variable_mismatch_counts,
        primary_missing_counts=primary_missing_counts,
        primary_spurious_counts=primary_spurious_counts,
    )

    return {
        "records_path": str(records_path),
        "gold_dir": str(gold_dir),
        "total_records": total_records,
        "total_gold_labels": total_gold_labels,
        "matched_gold_records": len(rows),
        "error_tag_counts": dict(sorted(tag_counts.items())),
        "variable_mismatch_counts": dict(sorted(variable_mismatch_counts.items())),
        "primary_missing_counts": dict(sorted(primary_missing_counts.items())),
        "primary_spurious_counts": dict(sorted(primary_spurious_counts.items())),
        "scene_type_counts": dict(sorted(scene_type_counts.items())),
        "recommendations": recommendations,
        "rows": rows,
    }


def _build_recommendations(
    tag_counts: Counter[str],
    variable_mismatch_counts: Counter[str],
    primary_missing_counts: Counter[str],
    primary_spurious_counts: Counter[str],
) -> List[str]:
    recommendations = []
    if variable_mismatch_counts.get("traffic_light_state", 0):
        recommendations.append(
            "Add a perception-backed traffic_light_state prefill path. The current structured-only nuScenes adapter leaves signal state as unknown, so red-light primary factors cannot be recovered automatically."
        )
    if variable_mismatch_counts.get("traffic_sign_state", 0):
        recommendations.append(
            "Add or verify a perception-backed traffic_sign_state path. STOP-sign primary factors must be represented explicitly in the graph instead of being absorbed into generic obstacle or normal-driving labels."
        )
    if primary_spurious_counts.get("two_wheeler_presence", 0):
        recommendations.append(
            "Downgrade two_wheeler_presence from primary to contextual unless a more specific action-critical variable is present."
        )
    if primary_spurious_counts.get("pedestrian_presence", 0):
        recommendations.append(
            "Tighten pedestrian_presence primary-factor logic with crossing/path relevance; raw nearby pedestrian count over-triggers stop decisions."
        )
    if primary_spurious_counts.get("vehicle_density", 0) or variable_mismatch_counts.get(
        "vehicle_density", 0
    ):
        recommendations.append(
            "Align vehicle_density construction with the v1_front_triplet policy instead of whole-sample actor count."
        )
    if tag_counts.get("over_triggered_hazard", 0):
        recommendations.append(
            "Add an explicit no_active_hazard branch for normal_driving samples so contextual actors do not become causal blockers."
        )
    if not recommendations:
        recommendations.append("No dominant pilot failure mode detected.")
    return recommendations


def _format_markdown(analysis: Dict[str, object]) -> str:
    lines = [
        "# Exp01 Pilot Error Analysis",
        "",
        f"- Records: `{analysis['records_path']}`",
        f"- Gold labels: `{analysis['gold_dir']}`",
        f"- Matched gold records: {analysis['matched_gold_records']} / {analysis['total_gold_labels']}",
        "",
        "## Aggregate Counts",
        "",
        _format_mapping("Error tags", analysis["error_tag_counts"]),
        _format_mapping("Variable mismatches", analysis["variable_mismatch_counts"]),
        _format_mapping("Primary factors missing from prediction", analysis["primary_missing_counts"]),
        _format_mapping("Spurious predicted primary factors", analysis["primary_spurious_counts"]),
        "",
        "## Recommendations",
        "",
    ]
    lines.extend(f"- {item}" for item in analysis["recommendations"])
    lines.extend(["", "## Sample Rows", ""])
    for row in analysis["rows"]:
        lines.append(
            f"- `{row['sample_id']}`: gold_action={row['gold_action']}, "
            f"pred_action={row['pred_action']}, tags={', '.join(row['error_tags']) or 'none'}"
        )
        if row["primary_missing"] or row["primary_spurious"]:
            lines.append(
                f"  - primary missing={row['primary_missing']}; spurious={row['primary_spurious']}"
            )
        if row["variable_mismatches"]:
            mismatch_text = ", ".join(
                f"{item['variable']} gold={item['gold']} pred={item['pred']}"
                for item in row["variable_mismatches"]
            )
            lines.append(f"  - variable mismatches: {mismatch_text}")
    lines.append("")
    return "\n".join(lines)


def _format_mapping(title: str, mapping: Dict[str, object]) -> str:
    if not mapping:
        return f"### {title}\n\n- none\n"
    lines = [f"### {title}", ""]
    lines.extend(f"- `{key}`: {value}" for key, value in mapping.items())
    return "\n".join(lines) + "\n"


def _normalize_primary_factors(factors: Sequence[str], action: str) -> List[str]:
    normalized = [str(factor) for factor in factors if str(factor) != NO_ACTIVE_HAZARD]
    if not normalized and action == "go":
        return [NO_ACTIVE_HAZARD]
    return normalized
