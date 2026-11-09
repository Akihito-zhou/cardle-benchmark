"""Attach nuScenes structured priors to annotation drafts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from cardle.config.global_settings import load_global_settings
from cardle.data import build_dataset_adapter
from cardle.utils.io_utils import read_json, read_yaml, write_json


def enrich_annotation_structured_prior(
    project_root: Path,
    drafts_dir: Path,
    experiment_config_path: Path,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Backfill structured object priors into existing draft annotations."""

    draft_paths = sorted(drafts_dir.glob("*.json"))
    if not draft_paths:
        raise ValueError(f"No draft annotation files found under {drafts_dir}")

    settings = load_global_settings(project_root)
    experiment_config = read_yaml(experiment_config_path)
    dataset_cfg = dict(experiment_config.get("dataset", {}))
    adapter = build_dataset_adapter(
        adapter_name=str(dataset_cfg.get("adapter", "nuscenes")),
        settings=settings,
        config=dataset_cfg,
    )

    updated_count = 0
    skipped_count = 0
    for draft_path in draft_paths:
        annotation = read_json(draft_path)
        prefill_metadata = dict(annotation.get("prefill_metadata", {}) or {})
        source_records = dict(prefill_metadata.get("source_records", {}) or {})
        existing_prior = source_records.get("structured_object_prior")
        if existing_prior and not overwrite:
            skipped_count += 1
            continue

        raw_tokens = dict(source_records.get("raw_tokens", {}) or {})
        sample_token = str(raw_tokens.get("sample_token", "") or prefill_metadata.get("sample_token", ""))
        scene_name = str(annotation.get("scene_name", ""))
        split = str(annotation.get("split", ""))
        if not sample_token or not scene_name:
            raise ValueError(f"Draft is missing scene/sample token metadata: {draft_path}")

        sample = adapter._build_normalized_sample(  # Internal adapter method, same source as draft generation.
            split_name=split,
            scene_name=scene_name,
            sample_token=sample_token,
        )
        source_records["structured_object_prior"] = {
            "object_summary": sample.object_summary.to_dict(),
            "derived_features": dict(sample.derived_features),
            "source": "nuscenes_adapter_table_geometry_v1",
            "usage_policy": (
                "Auxiliary structured prior for object presence, distances, and "
                "ego-corridor traffic density. Traffic-light state remains a visual "
                "judgement and must not be copied from this prior."
            ),
        }
        prefill_metadata["source_records"] = source_records
        annotation["prefill_metadata"] = prefill_metadata
        write_json(draft_path, annotation)
        updated_count += 1

    return {
        "drafts_dir": str(drafts_dir),
        "experiment_config": str(experiment_config_path),
        "draft_count": len(draft_paths),
        "updated_count": updated_count,
        "skipped_count": skipped_count,
        "overwrite": overwrite,
    }
