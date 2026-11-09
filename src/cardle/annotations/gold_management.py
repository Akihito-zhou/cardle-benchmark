"""Freeze and validate reviewed gold annotation files."""

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from cardle.utils.io_utils import portable_path_name, read_json, read_yaml, write_json


NO_ACTIVE_HAZARD = "no_active_hazard"


def freeze_reviewed_gold_annotations(
    drafts_dir: Path,
    output_dir: Path,
    schema_path: Path,
    source_manifest_path: Path | None = None,
    gold_id: str = "pilot_gold_v1",
    expected_review_status: str = "reviewed",
    expected_policy_version: str = "v1_front_triplet",
    expected_annotator_id: str | None = "00",
    overwrite: bool = False,
) -> Dict[str, object]:
    """Copy reviewed draft annotations into a frozen gold directory.

    The copied files are byte-for-byte annotation JSON payloads. The manifest
    records hashes so later validation can detect accidental edits.
    """

    schema = read_yaml(schema_path)
    source_files = sorted(drafts_dir.glob("*.json"))
    if not source_files:
        raise ValueError(f"No draft annotation files found under {drafts_dir}")

    final_dir = output_dir / "final"
    if final_dir.exists() and any(final_dir.glob("*.json")) and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing frozen gold files without --overwrite: {final_dir}"
        )
    final_dir.mkdir(parents=True, exist_ok=True)

    frozen_records: List[Dict[str, object]] = []
    for source_path in source_files:
        annotation = read_json(source_path)
        errors = validate_gold_annotation(
            annotation=annotation,
            schema=schema,
            expected_review_status=expected_review_status,
            expected_policy_version=expected_policy_version,
            expected_annotator_id=expected_annotator_id,
        )
        if errors:
            joined = "\n".join(f"- {error}" for error in errors)
            raise ValueError(f"Cannot freeze invalid annotation {source_path}:\n{joined}")

        destination_path = final_dir / source_path.name
        shutil.copyfile(source_path, destination_path)
        frozen_records.append(
            {
                "sample_id": annotation["sample_id"],
                "scene_name": annotation["scene_name"],
                "split": annotation["split"],
                "scene_type": annotation["scene_type"],
                "gold_action": annotation["gold_action"],
                "primary_factors": annotation.get("primary_factors", []),
                "intervention_count": len(annotation.get("interventions", [])),
                "path": str(destination_path),
                "sha256": _sha256_file(destination_path),
            }
        )

    manifest = {
        "gold_id": gold_id,
        "schema_id": schema["schema"]["id"],
        "schema_version": schema["schema"].get("version"),
        "schema_status": schema["schema"].get("status"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_drafts_dir": str(drafts_dir),
        "source_manifest_path": str(source_manifest_path) if source_manifest_path else "",
        "output_dir": str(output_dir),
        "final_dir": str(final_dir),
        "expected_review_status": expected_review_status,
        "expected_policy_version": expected_policy_version,
        "expected_annotator_id": expected_annotator_id,
        "sample_count": len(frozen_records),
        "records": frozen_records,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def validate_gold_directory(
    annotations_dir: Path,
    schema_path: Path,
    manifest_path: Path | None = None,
    expected_review_status: str = "reviewed",
    expected_policy_version: str = "v1_front_triplet",
    expected_annotator_id: str | None = "00",
) -> Dict[str, object]:
    """Validate all gold annotation files in a directory."""

    schema = read_yaml(schema_path)
    annotation_paths = sorted(annotations_dir.glob("*.json"))
    errors_by_file: Dict[str, List[str]] = {}

    if not annotation_paths:
        errors_by_file[str(annotations_dir)] = ["No annotation JSON files found."]

    for annotation_path in annotation_paths:
        annotation = read_json(annotation_path)
        errors = validate_gold_annotation(
            annotation=annotation,
            schema=schema,
            expected_review_status=expected_review_status,
            expected_policy_version=expected_policy_version,
            expected_annotator_id=expected_annotator_id,
        )
        if errors:
            errors_by_file[str(annotation_path)] = errors

    manifest_errors: List[str] = []
    if manifest_path is not None and manifest_path.exists():
        manifest_errors = _validate_manifest_hashes(manifest_path, annotation_paths)
        if manifest_errors:
            errors_by_file[str(manifest_path)] = manifest_errors

    return {
        "ok": not errors_by_file,
        "annotation_count": len(annotation_paths),
        "errors_by_file": errors_by_file,
    }


def validate_gold_annotation(
    annotation: Dict[str, object],
    schema: Dict[str, object],
    expected_review_status: str,
    expected_policy_version: str,
    expected_annotator_id: str | None,
) -> List[str]:
    """Return validation errors for one annotation payload."""

    errors: List[str] = []
    schema_id = schema["schema"]["id"]
    if annotation.get("schema_id") != schema_id:
        errors.append(f"schema_id must be {schema_id!r}.")

    required_top_level = [
        "sample_id",
        "dataset",
        "dataset_version",
        "scene_name",
        "split",
        "scene_type",
        "gold_action",
        "gold_variables",
        "primary_factors",
        "contextual_factors",
        "interventions",
        "annotation_metadata",
    ]
    for key in required_top_level:
        if key not in annotation:
            errors.append(f"Missing required field: {key}.")

    if errors:
        return errors

    action_values = set(schema["actions"]["ego_action"]["allowed_values"])
    if annotation["gold_action"] not in action_values:
        errors.append(f"gold_action {annotation['gold_action']!r} is not allowed.")

    scene_type_values = set(schema["scene_types"]["allowed_values"])
    if annotation["scene_type"] not in scene_type_values:
        errors.append(f"scene_type {annotation['scene_type']!r} is not allowed.")

    metadata = annotation["annotation_metadata"]
    if metadata.get("review_status") != expected_review_status:
        errors.append(f"review_status must be {expected_review_status!r}.")
    if metadata.get("policy_version") != expected_policy_version:
        errors.append(f"policy_version must be {expected_policy_version!r}.")
    if expected_annotator_id is not None and metadata.get("annotator_id") != expected_annotator_id:
        errors.append(f"annotator_id must be {expected_annotator_id!r}.")

    variable_specs = {item["name"]: item for item in schema["variables"]}
    gold_variables = annotation["gold_variables"]
    for variable_name, spec in variable_specs.items():
        if spec.get("role") == "derived_context":
            continue
        if variable_name not in gold_variables:
            errors.append(f"gold_variables missing {variable_name!r}.")
            continue
        _validate_variable_value(errors, variable_name, gold_variables[variable_name], spec)

    allowed_primary = set(schema["primary_factor_policy"]["allowed_primary_variables"])
    primary_factors = annotation.get("primary_factors", [])
    if not isinstance(primary_factors, list):
        errors.append("primary_factors must be a list.")
        primary_factors = []
    if not primary_factors:
        errors.append("primary_factors must contain at least one item.")
    for factor in primary_factors:
        if factor != NO_ACTIVE_HAZARD and factor not in allowed_primary:
            errors.append(f"primary factor {factor!r} is not allowed.")
    if NO_ACTIVE_HAZARD in primary_factors and annotation["gold_action"] != "go":
        errors.append("no_active_hazard can only be primary for gold_action='go'.")
    gold_variables = annotation["gold_variables"]
    if "vehicle_density" in primary_factors and gold_variables.get("vehicle_density") == "low":
        errors.append("vehicle_density=low cannot be an action-critical primary factor.")
    if "two_wheeler_presence" in primary_factors:
        errors.append(
            "two_wheeler_presence must remain contextual; use a more specific primary factor."
        )

    effect_values = set(schema["intervention_effect_labels"]["action"]["allowed_values"])
    legality_ids = {item["id"] for item in schema["legality_rules"]}
    interventions = annotation.get("interventions", [])
    if not isinstance(interventions, list):
        errors.append("interventions must be a list.")
        interventions = []
    seen_intervention_ids = set()
    for index, intervention in enumerate(interventions):
        _validate_intervention(
            errors=errors,
            intervention=intervention,
            index=index,
            action_values=action_values,
            effect_values=effect_values,
            legality_ids=legality_ids,
            variable_specs=variable_specs,
            gold_variables=gold_variables,
            gold_action=str(annotation["gold_action"]),
            seen_intervention_ids=seen_intervention_ids,
        )

    return errors


def _validate_variable_value(
    errors: List[str],
    variable_name: str,
    value: object,
    spec: Dict[str, object],
) -> None:
    data_type = spec.get("data_type")
    allowed_values = spec.get("allowed_values", [])

    if data_type == "boolean":
        if not isinstance(value, bool):
            errors.append(f"{variable_name} must be boolean.")
        return

    if data_type == "categorical":
        if value not in allowed_values:
            errors.append(f"{variable_name}={value!r} is not in {allowed_values!r}.")
        return

    if data_type == "string":
        if not isinstance(value, str) or not value:
            errors.append(f"{variable_name} must be a non-empty string.")


def _validate_intervention(
    errors: List[str],
    intervention: Dict[str, object],
    index: int,
    action_values: set[str],
    effect_values: set[str],
    legality_ids: set[str],
    variable_specs: Dict[str, Dict[str, object]],
    gold_variables: Dict[str, object],
    gold_action: str,
    seen_intervention_ids: set[str],
) -> None:
    prefix = f"interventions[{index}]"
    required = [
        "id",
        "variable_name",
        "target_value",
        "action_effect",
        "rationale_effect",
        "expected_cf_action",
        "expected_changed_factors",
        "legality_rule_ids",
        "coupled_updates",
    ]
    for key in required:
        if key not in intervention:
            errors.append(f"{prefix} missing {key!r}.")
    if any(key not in intervention for key in required):
        return

    intervention_id = str(intervention["id"])
    if intervention_id in seen_intervention_ids:
        errors.append(f"{prefix}.id {intervention_id!r} is duplicated.")
    seen_intervention_ids.add(intervention_id)

    variable_name = str(intervention["variable_name"])
    if variable_name not in variable_specs:
        errors.append(f"{prefix}.variable_name {variable_name!r} is unknown.")
    elif variable_specs[variable_name].get("intervention_support") == "not_editable":
        errors.append(f"{prefix}.variable_name {variable_name!r} is not editable.")
    elif intervention["target_value"] == gold_variables.get(variable_name):
        errors.append(
            f"{prefix}.target_value should differ from the factual value for {variable_name!r}."
        )

    action_effect = intervention["action_effect"]
    rationale_effect = intervention["rationale_effect"]
    if action_effect not in effect_values:
        errors.append(f"{prefix}.action_effect {action_effect!r} is not allowed.")
    if rationale_effect not in effect_values:
        errors.append(f"{prefix}.rationale_effect {rationale_effect!r} is not allowed.")

    expected_cf_action = intervention["expected_cf_action"]
    if expected_cf_action not in action_values:
        errors.append(f"{prefix}.expected_cf_action {expected_cf_action!r} is not allowed.")
    if action_effect == "must_change" and expected_cf_action == gold_action:
        errors.append(f"{prefix} action_effect=must_change but expected_cf_action equals gold_action.")
    if action_effect == "no_change" and expected_cf_action != gold_action:
        errors.append(f"{prefix} action_effect=no_change but expected_cf_action differs from gold_action.")

    changed_factors = intervention["expected_changed_factors"]
    if not isinstance(changed_factors, list) or not changed_factors:
        errors.append(f"{prefix}.expected_changed_factors must be a non-empty list.")
    else:
        for factor in changed_factors:
            if factor not in variable_specs and factor != "ego_action":
                errors.append(f"{prefix}.expected_changed_factors contains unknown {factor!r}.")

    intervention_legality_ids = intervention["legality_rule_ids"]
    if not isinstance(intervention_legality_ids, list) or not intervention_legality_ids:
        errors.append(f"{prefix}.legality_rule_ids must be a non-empty list.")
    else:
        for rule_id in intervention_legality_ids:
            if rule_id not in legality_ids:
                errors.append(f"{prefix}.legality_rule_ids contains unknown {rule_id!r}.")

    if not isinstance(intervention["coupled_updates"], dict):
        errors.append(f"{prefix}.coupled_updates must be an object.")


def _validate_manifest_hashes(manifest_path: Path, annotation_paths: List[Path]) -> List[str]:
    manifest = read_json(manifest_path)
    expected_by_name = {
        portable_path_name(record["path"]): record["sha256"]
        for record in manifest.get("records", [])
    }
    errors: List[str] = []
    for annotation_path in annotation_paths:
        expected_hash = expected_by_name.get(annotation_path.name)
        if expected_hash is None:
            errors.append(f"Manifest missing record for {annotation_path.name}.")
            continue
        actual_hash = _sha256_file(annotation_path)
        if actual_hash != expected_hash:
            errors.append(
                f"Hash mismatch for {annotation_path.name}: expected {expected_hash}, got {actual_hash}."
            )
    return errors


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
