"""Orchestration for front-triplet visual-variable prefill."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from cardle.utils.io_utils import append_jsonl, read_jsonl

from .backends import build_prefill_backend
from .normalization import NORMALIZATION_VERSION, normalize_prefill
from .prompting import (
    build_visual_prefill_prompt,
    resolve_visual_prefill_prompt_template_path,
)
from .records import build_prefill_record
from .sample_sources import load_prefill_samples


def run_vlm_prefill(
    project_root: Path,
    output_path: Path,
    annotations_dir: Path | None = None,
    records_path: Path | None = None,
    review_export_path: Path | None = None,
    review_subset: str = "todo",
    sample_ids_file: Path | None = None,
    backend: str = "dry_run",
    model_name: str = "",
    offset: int = 0,
    limit: int | None = None,
    max_new_tokens: int = 1200,
    prompt_template_path: str | Path | None = None,
) -> List[Dict[str, object]]:
    """Run visual prefill on samples from gold annotations or exp records."""

    samples = list(
        load_prefill_samples(
            project_root=project_root,
            annotations_dir=annotations_dir,
            records_path=records_path,
        )
    )
    if review_export_path is not None:
        samples = _filter_samples_by_review_export(
            samples=samples,
            review_export_path=review_export_path,
            review_subset=review_subset,
        )
    if sample_ids_file is not None:
        samples = _filter_samples_by_sample_ids_file(
            samples=samples,
            sample_ids_file=sample_ids_file,
        )
    if offset:
        samples = samples[offset:]
    if limit is not None:
        samples = samples[:limit]

    existing_records = read_jsonl(output_path)
    sample_by_id = {str(sample["sample_id"]): sample for sample in samples}
    existing_backends = {str(record.get("backend", "")) for record in existing_records}
    if existing_backends and existing_backends != {backend}:
        raise ValueError(
            f"Existing prefill output uses backend(s) {sorted(existing_backends)}, "
            f"but requested backend is {backend}: {output_path}"
        )
    if model_name:
        existing_model_names = {
            str(record.get("model_name", ""))
            for record in existing_records
            if record.get("model_name")
        }
        if existing_model_names and existing_model_names != {model_name}:
            raise ValueError(
                "Existing prefill output uses model(s) "
                f"{sorted(existing_model_names)}, but requested model is {model_name}: "
                f"{output_path}"
            )
    _validate_existing_prompt_compatibility(
        existing_records=existing_records,
        sample_by_id=sample_by_id,
        prompt_template_path=prompt_template_path,
        output_path=output_path,
    )
    _validate_existing_normalization_compatibility(
        existing_records=existing_records,
        output_path=output_path,
    )
    completed_sample_ids = {str(record["sample_id"]) for record in existing_records}
    pending_samples = [
        sample
        for sample in samples
        if str(sample["sample_id"]) not in completed_sample_ids
    ]
    if not pending_samples:
        return existing_records

    resolved_prompt_template_path = resolve_visual_prefill_prompt_template_path(
        prompt_template_path
    )
    predictor = build_prefill_backend(
        backend=backend,
        model_name=model_name,
        max_new_tokens=max_new_tokens,
    )
    resolved_model_name = str(getattr(predictor, "model_name", model_name))

    records = list(existing_records)
    for sample in pending_samples:
        prompt = build_visual_prefill_prompt(
            sample,
            prompt_template_path=prompt_template_path,
        )
        prediction = predictor.generate(sample=sample, prompt=prompt)
        normalized_prefill, validation_warnings = normalize_prefill(
            prediction["parsed_prefill"],
            sample=sample,
        )
        records.append(
            build_prefill_record(
                sample=sample,
                backend=backend,
                model_name=resolved_model_name,
                prompt=prompt,
                prediction=prediction,
                normalized_prefill=normalized_prefill,
                validation_warnings=validation_warnings,
                prompt_template_path=resolved_prompt_template_path,
            )
        )
        append_jsonl(output_path, records[-1])

    return records


def _validate_existing_prompt_compatibility(
    existing_records: List[Dict[str, object]],
    sample_by_id: Dict[str, Dict[str, object]],
    prompt_template_path: str | Path | None,
    output_path: Path,
) -> None:
    """Prevent silent resume when a prediction file was made with another prompt."""

    for record in existing_records:
        sample_id = str(record.get("sample_id", ""))
        existing_prompt = record.get("prompt")
        if not sample_id or not isinstance(existing_prompt, str):
            continue
        sample = sample_by_id.get(sample_id)
        if sample is None:
            continue
        expected_prompt = build_visual_prefill_prompt(
            sample,
            prompt_template_path=prompt_template_path,
        )
        if existing_prompt != expected_prompt:
            raise ValueError(
                "Existing prefill output was generated with a different prompt "
                f"for sample_id={sample_id}: {output_path}. Use a new output "
                "path or intentionally regenerate the file."
            )


def _validate_existing_normalization_compatibility(
    existing_records: List[Dict[str, object]],
    output_path: Path,
) -> None:
    """Prevent silent resume from prefill files normalized with old semantics."""

    if not existing_records:
        return
    versions = {
        str(record.get("normalization_version", "missing"))
        for record in existing_records
    }
    if versions != {NORMALIZATION_VERSION}:
        raise ValueError(
            "Existing prefill output was generated with normalization version(s) "
            f"{sorted(versions)}, but the current version is "
            f"{NORMALIZATION_VERSION}: {output_path}. Use a new output path or "
            "intentionally regenerate the file."
        )


def _filter_samples_by_review_export(
    samples: List[Dict[str, object]],
    review_export_path: Path,
    review_subset: str,
) -> List[Dict[str, object]]:
    review_ids = _review_export_sample_ids(review_export_path, review_subset)
    sample_by_id = {str(sample["sample_id"]): sample for sample in samples}
    missing_ids = [sample_id for sample_id in review_ids if sample_id not in sample_by_id]
    if missing_ids:
        raise ValueError(
            "Samples missing from source records: "
            + ", ".join(missing_ids[:10])
            + (" ..." if len(missing_ids) > 10 else "")
        )
    return [sample_by_id[sample_id] for sample_id in review_ids]


def _filter_samples_by_sample_ids_file(
    samples: List[Dict[str, object]],
    sample_ids_file: Path,
) -> List[Dict[str, object]]:
    sample_ids = [
        line.strip()
        for line in sample_ids_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    sample_by_id = {str(sample["sample_id"]): sample for sample in samples}
    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in sample_by_id]
    if missing_ids:
        raise ValueError(
            "Samples missing from source annotations/records: "
            + ", ".join(missing_ids[:10])
            + (" ..." if len(missing_ids) > 10 else "")
        )
    return [sample_by_id[sample_id] for sample_id in sample_ids]


def _review_export_sample_ids(path: Path, subset: str) -> List[str]:
    if subset not in {"todo", "gold", "all"}:
        raise ValueError("--review-subset must be one of: todo, gold, all")
    ids: List[str] = []
    for row in read_jsonl(path):
        sample_id = str(row.get("sample_id", ""))
        if not sample_id:
            continue
        is_gold = row.get("status") == "correct" or row.get("promote_to_human_gold") == "yes"
        if subset == "all" or (subset == "todo" and not is_gold) or (subset == "gold" and is_gold):
            ids.append(sample_id)
    if not ids:
        raise ValueError(f"No sample ids found for review subset '{subset}' in {path}.")
    return ids
