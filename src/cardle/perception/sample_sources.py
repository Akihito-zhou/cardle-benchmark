"""Sample loading helpers for visual prefill workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

from cardle.utils.io_utils import read_json, read_jsonl, resolve_path

from .schema import FRONT_TRIPLET


def load_prefill_samples(
    project_root: Path,
    annotations_dir: Path | None,
    records_path: Path | None,
) -> Iterable[Dict[str, object]]:
    if annotations_dir is None and records_path is None:
        raise ValueError("Either annotations_dir or records_path is required.")
    if annotations_dir is not None and records_path is not None:
        yield from _load_samples_from_records_filtered_by_annotations(
            project_root,
            annotations_dir,
            records_path,
        )
        return
    if annotations_dir is not None:
        yield from _load_samples_from_annotations(project_root, annotations_dir)
    if records_path is not None:
        yield from _load_samples_from_records(project_root, records_path)


def _load_samples_from_annotations(
    project_root: Path,
    annotations_dir: Path,
) -> Iterable[Dict[str, object]]:
    for annotation_path in sorted(annotations_dir.glob("*.json")):
        annotation = read_json(annotation_path)
        source_records = annotation.get("prefill_metadata", {}).get("source_records", {})
        sensor_paths = source_records.get("sensor_files", {})
        structured_prior = source_records.get("structured_object_prior", {})
        yield {
            "sample_id": annotation["sample_id"],
            "scene_name": annotation["scene_name"],
            "split": annotation.get("split", ""),
            "location": annotation.get("gold_variables", {}).get("scene_location", ""),
            "sensor_paths": resolve_front_triplet_paths(project_root, sensor_paths),
            "object_summary": structured_prior.get("object_summary", {}),
            "derived_features": structured_prior.get("derived_features", {}),
        }


def _load_samples_from_records(
    project_root: Path,
    records_path: Path,
) -> Iterable[Dict[str, object]]:
    for record in read_jsonl(records_path):
        sample = record["sample"]
        yield {
            "sample_id": sample["sample_id"],
            "scene_name": sample["scene_name"],
            "split": sample.get("split", ""),
            "location": sample.get("location", ""),
            "sensor_paths": resolve_front_triplet_paths(project_root, sample.get("sensor_paths", {})),
            "object_summary": sample.get("object_summary", {}),
            "derived_features": sample.get("derived_features", {}),
        }


def _load_samples_from_records_filtered_by_annotations(
    project_root: Path,
    annotations_dir: Path,
    records_path: Path,
) -> Iterable[Dict[str, object]]:
    annotation_ids = []
    for annotation_path in sorted(annotations_dir.glob("*.json")):
        annotation = read_json(annotation_path)
        annotation_ids.append(str(annotation["sample_id"]))
    wanted_ids = set(annotation_ids)

    record_by_id = {}
    for sample in _load_samples_from_records(project_root, records_path):
        sample_id = str(sample["sample_id"])
        if sample_id in wanted_ids and sample_id not in record_by_id:
            record_by_id[sample_id] = sample

    missing_ids = [sample_id for sample_id in annotation_ids if sample_id not in record_by_id]
    if missing_ids:
        raise ValueError(
            "Records file is missing samples required by annotations: "
            + ", ".join(missing_ids[:10])
            + (" ..." if len(missing_ids) > 10 else "")
        )

    for sample_id in annotation_ids:
        yield record_by_id[sample_id]


def resolve_front_triplet_paths(
    project_root: Path,
    sensor_paths: Dict[str, str],
) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    missing = []
    for channel in FRONT_TRIPLET:
        raw_path = sensor_paths.get(channel, "")
        path = resolve_path(project_root, raw_path) if raw_path else Path("")
        if not raw_path or not path.exists():
            missing.append(f"{channel}: {raw_path}")
        resolved[channel] = str(path)
    if missing:
        raise FileNotFoundError("Missing front-triplet image paths: " + "; ".join(missing))
    return resolved
