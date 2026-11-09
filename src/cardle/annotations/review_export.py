"""Export draft annotation review queues and progress summaries."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

from cardle.annotations.gold_management import validate_gold_annotation
from cardle.utils.io_utils import read_json, read_yaml, resolve_path, write_json, write_jsonl


def export_annotation_review_queue(
    drafts_dir: Path,
    output_csv: Path,
    output_jsonl: Path | None = None,
    summary_path: Path | None = None,
    schema_path: Path | None = None,
    project_root: Path | None = None,
    expected_policy_version: str = "v1_front_triplet",
    expected_annotator_id: str | None = "00",
) -> Dict[str, object]:
    """Export draft annotations to flat files for human review bookkeeping."""

    annotation_paths = sorted(drafts_dir.glob("*.json"))
    if not annotation_paths:
        raise ValueError(f"No draft annotation files found under {drafts_dir}")

    schema = read_yaml(schema_path) if schema_path is not None else None
    rows = [
        _annotation_to_review_row(
            path=path,
            schema=schema,
            project_root=project_root,
            expected_policy_version=expected_policy_version,
            expected_annotator_id=expected_annotator_id,
        )
        for path in annotation_paths
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if output_jsonl is not None:
        write_jsonl(output_jsonl, rows)

    summary = _summarize_rows(rows)
    summary.update(
        {
            "drafts_dir": str(drafts_dir),
            "output_csv": str(output_csv),
            "output_jsonl": str(output_jsonl) if output_jsonl is not None else "",
            "summary_path": str(summary_path) if summary_path is not None else "",
            "schema_path": str(schema_path) if schema_path is not None else "",
        }
    )
    if summary_path is not None:
        write_json(summary_path, summary)
    return summary


def _annotation_to_review_row(
    path: Path,
    schema: Dict[str, object] | None,
    project_root: Path | None,
    expected_policy_version: str,
    expected_annotator_id: str | None,
) -> Dict[str, object]:
    annotation = read_json(path)
    metadata = dict(annotation.get("annotation_metadata", {}) or {})
    sampling = dict(annotation.get("sampling_metadata", {}) or {})
    variables = dict(annotation.get("gold_variables", {}) or {})
    interventions = list(annotation.get("interventions", []) or [])
    source_records = dict(annotation.get("prefill_metadata", {}).get("source_records", {}) or {})
    sensor_files = dict(source_records.get("sensor_files", {}) or {})

    validation_errors: List[str] = []
    if schema is not None:
        validation_errors = validate_gold_annotation(
            annotation=annotation,
            schema=schema,
            expected_review_status="reviewed",
            expected_policy_version=expected_policy_version,
            expected_annotator_id=expected_annotator_id,
        )

    return {
        "review_status": str(metadata.get("review_status", "")),
        "adjudication_status": str(metadata.get("adjudication_status", "")),
        "annotator_id": str(metadata.get("annotator_id", "")),
        "sample_id": str(annotation.get("sample_id", "")),
        "scene_name": str(annotation.get("scene_name", "")),
        "split": str(annotation.get("split", "")),
        "scene_type": str(annotation.get("scene_type", "")),
        "primary_sampling_stratum": str(sampling.get("primary_sampling_stratum", "")),
        "secondary_sampling_tags": _join(sampling.get("secondary_sampling_tags", [])),
        "needs_human_stratum_confirmation": bool(
            sampling.get("needs_human_stratum_confirmation", False)
        ),
        "gold_action": str(annotation.get("gold_action", "")),
        "primary_factors": _join(annotation.get("primary_factors", [])),
        "primary_factor_count": len(annotation.get("primary_factors", []) or []),
        "contextual_factors": _join(annotation.get("contextual_factors", [])),
        "intervention_count": len(interventions),
        "intervention_variables": _join(
            intervention.get("variable_name", "") for intervention in interventions
        ),
        "intervention_effects": _join(
            intervention.get("action_effect", "") for intervention in interventions
        ),
        "intervention_expected_cf_actions": _join(
            intervention.get("expected_cf_action", "") for intervention in interventions
        ),
        "pedestrian_presence": variables.get("pedestrian_presence", ""),
        "pedestrian_crossing_status": variables.get("pedestrian_crossing_status", ""),
        "traffic_light_state": variables.get("traffic_light_state", ""),
        "front_obstacle_presence": variables.get("front_obstacle_presence", ""),
        "adjacent_lane_blocked": variables.get("adjacent_lane_blocked", ""),
        "vehicle_density": variables.get("vehicle_density", ""),
        "two_wheeler_presence": variables.get("two_wheeler_presence", ""),
        "scene_location": variables.get("scene_location", ""),
        "cam_front": _local_path(sensor_files.get("CAM_FRONT", ""), project_root),
        "cam_front_left": _local_path(sensor_files.get("CAM_FRONT_LEFT", ""), project_root),
        "cam_front_right": _local_path(sensor_files.get("CAM_FRONT_RIGHT", ""), project_root),
        "lidar_top": _local_path(sensor_files.get("LIDAR_TOP", ""), project_root),
        "annotation_path": str(path),
        "freeze_ready": not validation_errors,
        "validation_error_count": len(validation_errors),
        "validation_errors": " | ".join(validation_errors),
    }


def _summarize_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "sample_count": len(rows),
        "freeze_ready_count": sum(1 for row in rows if row["freeze_ready"]),
        "not_freeze_ready_count": sum(1 for row in rows if not row["freeze_ready"]),
        "missing_primary_factor_count": sum(
            1 for row in rows if int(row["primary_factor_count"]) == 0
        ),
        "needs_human_stratum_confirmation_count": sum(
            1 for row in rows if row["needs_human_stratum_confirmation"]
        ),
        "review_status_counts": _counter(rows, "review_status"),
        "adjudication_status_counts": _counter(rows, "adjudication_status"),
        "split_counts": _counter(rows, "split"),
        "scene_type_counts": _counter(rows, "scene_type"),
        "primary_sampling_stratum_counts": _counter(rows, "primary_sampling_stratum"),
        "gold_action_counts": _counter(rows, "gold_action"),
        "intervention_count_distribution": _counter(rows, "intervention_count"),
        "validation_error_count_distribution": _counter(rows, "validation_error_count"),
    }


def _counter(rows: Iterable[Dict[str, object]], key: str) -> Dict[str, int]:
    return dict(Counter(str(row.get(key, "")) for row in rows))


def _join(values: Iterable[object]) -> str:
    return "|".join(str(value) for value in values if str(value))


def _local_path(value: object, project_root: Path | None) -> str:
    if not value:
        return ""
    if project_root is None:
        return str(value)
    return str(resolve_path(project_root, str(value)))
