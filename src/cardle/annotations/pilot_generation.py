"""Pilot annotation subset generation for gold causal-factor labeling."""

from __future__ import annotations

import copy
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from cardle.config.global_settings import load_global_settings
from cardle.data import build_dataset_adapter
from cardle.graphs import build_graph_builder
from cardle.interventions import build_intervention_engine
from cardle.utils.io_utils import read_json, read_yaml, resolve_path, write_json, write_yaml


def generate_pilot_annotation_subset(
    project_root: Path,
    experiment_config_path: Path,
    schema_path: Path,
    template_path: Path,
    output_dir: Path,
    samples_per_scene_type: int,
    seed: int,
) -> Dict[str, object]:
    """Generate a small draft annotation subset from the current CARDLE pipeline.

    The generator intentionally reuses the same adapter, graph builder, and
    symbolic intervention engine as the experiment code. This keeps the gold
    annotation prefill aligned with the current system while still leaving final
    decisions to human annotators.
    """

    settings = load_global_settings(project_root)
    experiment_config = read_yaml(experiment_config_path)
    schema = read_yaml(schema_path)
    template = json.loads(template_path.read_text(encoding="utf-8"))

    dataset_cfg = dict(experiment_config.get("dataset", {}))
    graph_builder_cfg = dict(experiment_config.get("graph_builder", {}))
    intervention_cfg = dict(experiment_config.get("intervention_engine", {}))
    split_payload = read_json(resolve_path(project_root, str(dataset_cfg["split_file"])))

    scene_names_by_split = {
        split_name: list(split_payload["scene_names"].get(split_name, []))
        for split_name in dataset_cfg.get("splits", ["train", "val", "test"])
    }

    adapter = build_dataset_adapter(
        adapter_name=str(dataset_cfg.get("adapter", "nuscenes")),
        settings=settings,
        config=dataset_cfg,
    )
    graph_builder = build_graph_builder(graph_builder_cfg)
    intervention_engine = build_intervention_engine(intervention_cfg)

    candidates = []
    for sample in adapter.iter_normalized_samples(
        scene_names_by_split=scene_names_by_split,
        samples_per_scene=int(dataset_cfg.get("samples_per_scene", 2)),
        max_scenes_per_split=dataset_cfg.get("max_scenes_per_split"),
    ):
        graph_record = graph_builder.build(sample)
        graph_record.candidate_interventions = intervention_engine.generate(sample, graph_record)
        draft_scene_type, scene_type_source = _infer_scene_type(graph_record.variable_state)
        candidates.append(
            {
                "sample": sample,
                "graph_record": graph_record,
                "draft_scene_type": draft_scene_type,
                "scene_type_source": scene_type_source,
            }
        )

    selection = _select_candidates_by_scene_type(
        candidates=candidates,
        allowed_scene_types=schema["scene_types"]["allowed_values"],
        samples_per_scene_type=samples_per_scene_type,
        seed=seed,
    )

    drafts_dir = output_dir / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)

    draft_records: List[Dict[str, object]] = []
    for item in selection["selected_candidates"]:
        draft = _build_annotation_draft(
            template=template,
            schema_id=str(schema["schema"]["id"]),
            sample=item["sample"],
            graph_record=item["graph_record"],
            draft_scene_type=str(item["draft_scene_type"]),
            scene_type_source=str(item["scene_type_source"]),
        )
        draft_path = drafts_dir / f"{_safe_filename(draft['sample_id'])}.json"
        write_json(draft_path, draft)
        draft_records.append(
            {
                "sample_id": draft["sample_id"],
                "scene_name": draft["scene_name"],
                "split": draft["split"],
                "scene_type": draft["scene_type"],
                "scene_type_source": str(item["scene_type_source"]),
                "draft_path": str(draft_path),
            }
        )

    manifest = {
        "schema_id": schema["schema"]["id"],
        "experiment_config": str(experiment_config_path),
        "samples_per_scene_type": samples_per_scene_type,
        "seed": seed,
        "output_dir": str(output_dir),
        "available_counts_by_scene_type": selection["available_counts_by_scene_type"],
        "selected_counts_by_scene_type": selection["selected_counts_by_scene_type"],
        "selected_sample_count": len(draft_records),
        "draft_records": draft_records,
        "notes": [
            "All scene types are heuristic prefills and must be reviewed by a human annotator.",
            "traffic_light_interaction and adjacent_lane_interaction are likely under-covered until extra perception support is added.",
        ],
    }

    write_json(output_dir / "manifest.json", manifest)
    write_yaml(output_dir / "selection_summary.yaml", manifest)
    return manifest


def _infer_scene_type(variable_state: Dict[str, object]) -> Tuple[str, str]:
    """Infer a draft scene type from the current heuristic graph state.

    This is only a prefill. Human review is still required because the current
    mini-only pipeline does not yet recover all scene-type evidence reliably.
    """

    has_pedestrian = bool(variable_state.get("pedestrian_presence"))
    has_signal = str(variable_state.get("traffic_light_state", "unknown")) in {
        "red",
        "yellow",
        "green",
    }
    has_front_obstacle = bool(variable_state.get("front_obstacle_presence"))
    has_adjacent_lane = bool(variable_state.get("adjacent_lane_blocked", False))

    active_core_types = sum(
        int(flag)
        for flag in (has_pedestrian, has_signal, has_front_obstacle, has_adjacent_lane)
    )
    if active_core_types >= 2:
        return "mixed_interaction", "heuristic_multi_factor"
    if has_signal:
        return "traffic_light_interaction", "heuristic_signal"
    if has_pedestrian:
        return "pedestrian_interaction", "heuristic_pedestrian"
    if has_front_obstacle:
        return "frontal_obstacle_interaction", "heuristic_obstacle"
    if has_adjacent_lane:
        return "adjacent_lane_interaction", "heuristic_adjacent_lane"

    # The current pipeline does not recover adjacent-lane state directly.
    if str(variable_state.get("vehicle_density", "low")) == "high":
        return "adjacent_lane_interaction", "weak_heuristic_vehicle_density"
    return "mixed_interaction", "weak_heuristic_fallback"


def _select_candidates_by_scene_type(
    candidates: List[Dict[str, object]],
    allowed_scene_types: List[str],
    samples_per_scene_type: int,
    seed: int,
) -> Dict[str, object]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for item in candidates:
        grouped[str(item["draft_scene_type"])].append(item)

    rng = random.Random(seed)
    selected_candidates: List[Dict[str, object]] = []
    selected_counts_by_scene_type: Dict[str, int] = {}
    available_counts_by_scene_type: Dict[str, int] = {}

    for scene_type in allowed_scene_types:
        bucket = list(grouped.get(scene_type, []))
        available_counts_by_scene_type[scene_type] = len(bucket)
        rng.shuffle(bucket)

        chosen = _choose_diverse_subset(
            candidates=bucket,
            limit=samples_per_scene_type,
        )
        selected_candidates.extend(chosen)
        selected_counts_by_scene_type[scene_type] = len(chosen)

    return {
        "selected_candidates": selected_candidates,
        "selected_counts_by_scene_type": selected_counts_by_scene_type,
        "available_counts_by_scene_type": available_counts_by_scene_type,
    }


def _choose_diverse_subset(candidates: List[Dict[str, object]], limit: int) -> List[Dict[str, object]]:
    """Prefer scene diversity when selecting a small pilot subset."""

    selected: List[Dict[str, object]] = []
    seen_scene_names = set()

    for item in candidates:
        if len(selected) >= limit:
            break
        scene_name = item["sample"].scene_name
        if scene_name in seen_scene_names:
            continue
        selected.append(item)
        seen_scene_names.add(scene_name)

    if len(selected) >= limit:
        return selected

    for item in candidates:
        if len(selected) >= limit:
            break
        if item in selected:
            continue
        selected.append(item)

    return selected


def _build_annotation_draft(
    template: Dict[str, object],
    schema_id: str,
    sample,
    graph_record,
    draft_scene_type: str,
    scene_type_source: str,
) -> Dict[str, object]:
    """Fill the gold annotation template from one normalized sample and graph."""

    variable_state = graph_record.variable_state
    draft = copy.deepcopy(template)
    draft["schema_id"] = schema_id
    draft["sample_id"] = sample.sample_id
    draft["dataset"] = sample.dataset_name
    draft["dataset_version"] = sample.dataset_version
    draft["scene_name"] = sample.scene_name
    draft["split"] = sample.split
    draft["scene_type"] = draft_scene_type
    draft["gold_action"] = graph_record.suggested_action
    draft["gold_variables"] = {
        "pedestrian_presence": bool(variable_state.get("pedestrian_presence", False)),
        "pedestrian_crossing_status": _default_pedestrian_crossing_status(variable_state),
        "traffic_light_state": str(variable_state.get("traffic_light_state", "unknown")),
        "front_obstacle_presence": bool(variable_state.get("front_obstacle_presence", False)),
        "adjacent_lane_blocked": bool(variable_state.get("adjacent_lane_blocked", False)),
        "vehicle_density": str(variable_state.get("vehicle_density", "low")),
        "two_wheeler_presence": bool(variable_state.get("two_wheeler_presence", False)),
        "scene_location": sample.location,
    }
    draft["primary_factors"] = _normalize_primary_factors(graph_record.primary_factors)
    draft["contextual_factors"] = _build_contextual_factor_names(variable_state)
    draft["interventions"] = _build_intervention_entries(
        graph_record=graph_record,
        gold_action=str(draft["gold_action"]),
    )
    draft["annotation_metadata"] = {
        "annotator_id": "",
        "review_status": "draft_prefill",
        "adjudication_status": "not_started",
        "annotation_notes": "",
    }
    draft["prefill_metadata"] = {
        "scene_type_source": scene_type_source,
        "graph_builder_source": "heuristic_causal_graph_builder",
        "intervention_source": "symbolic_rule_engine",
        "sample_token": sample.sample_token,
        "scene_token": sample.raw_record_refs.get("scene_token", ""),
        "source_records": _build_source_records(sample),
    }
    return draft


def _default_pedestrian_crossing_status(variable_state: Dict[str, object]) -> str:
    if not variable_state.get("pedestrian_presence", False):
        return "none"
    return "unclear"


def _normalize_primary_factors(primary_factors: List[str]) -> List[str]:
    if primary_factors == ["no_active_hazard"]:
        return []
    return [factor for factor in primary_factors if factor != "no_active_hazard"]


def _build_contextual_factor_names(variable_state: Dict[str, object]) -> List[str]:
    contextual_factors = ["scene_location"]
    if str(variable_state.get("vehicle_density", "low")) in {"medium", "high"}:
        contextual_factors.append("vehicle_density")
    if bool(variable_state.get("two_wheeler_presence", False)):
        contextual_factors.append("two_wheeler_presence")
    return contextual_factors


def _build_intervention_entries(graph_record, gold_action: str) -> List[Dict[str, object]]:
    interventions: List[Dict[str, object]] = []
    for index, intervention in enumerate(graph_record.candidate_interventions, start=1):
        expected_cf_action = str(intervention.coupled_updates.get("ego_action", gold_action))
        action_effect = "must_change" if expected_cf_action != gold_action else "no_change"
        rationale_effect = (
            "must_change"
            if intervention.variable_name in graph_record.primary_factors
            else "may_change"
        )

        expected_changed_factors = [intervention.variable_name]
        for key in intervention.coupled_updates:
            if key != "ego_action" and key not in expected_changed_factors:
                expected_changed_factors.append(key)

        interventions.append(
            {
                "id": f"iv_{index:02d}_{intervention.variable_name}",
                "variable_name": intervention.variable_name,
                "target_value": intervention.target_value,
                "action_effect": action_effect,
                "rationale_effect": rationale_effect,
                "expected_cf_action": expected_cf_action,
                "expected_changed_factors": expected_changed_factors,
                "legality_rule_ids": _map_legality_rule_ids(intervention),
                "coupled_updates": dict(intervention.coupled_updates),
                "notes": intervention.reason,
            }
        )
    return interventions


def _map_legality_rule_ids(intervention) -> List[str]:
    legality_rule_ids: List[str] = []
    if intervention.variable_name == "pedestrian_presence":
        legality_rule_ids.append("legality_pedestrian_removal")
    if intervention.variable_name == "traffic_light_state":
        legality_rule_ids.append("legality_signal_flip")
    if intervention.variable_name == "adjacent_lane_blocked":
        legality_rule_ids.append("legality_lane_block")
    if intervention.coupled_updates:
        legality_rule_ids.append("legality_coupled_updates")
    if not legality_rule_ids:
        legality_rule_ids.append("legality_ambiguous_exclusion")
    return legality_rule_ids


def _safe_filename(sample_id: str) -> str:
    return sample_id.replace(":", "__").replace("/", "_").replace("\\", "_")


def _build_source_records(sample) -> Dict[str, object]:
    """Record exactly which raw nuScenes assets were used to prefill this draft.

    This metadata is intentionally verbose so annotators can trace every prefill
    value back to specific official nuScenes tables and sensor files.
    """

    version = str(sample.dataset_version)
    table_root = f"data/raw/nuscenes/{version}"

    return {
        "official_table_files": {
            "scene": f"{table_root}/scene.json",
            "sample": f"{table_root}/sample.json",
            "sample_annotation": f"{table_root}/sample_annotation.json",
            "sample_data": f"{table_root}/sample_data.json",
            "ego_pose": f"{table_root}/ego_pose.json",
            "log": f"{table_root}/log.json",
        },
        "raw_tokens": {
            "scene_token": sample.raw_record_refs.get("scene_token", ""),
            "sample_token": sample.raw_record_refs.get("sample_token", sample.sample_token),
            "log_token": sample.raw_record_refs.get("log_token", ""),
        },
        "sensor_files": dict(sample.sensor_paths),
        "structured_object_prior": {
            "object_summary": sample.object_summary.to_dict(),
            "derived_features": dict(sample.derived_features),
            "source": "nuscenes_adapter_table_geometry_v1",
            "usage_policy": (
                "Auxiliary structured prior for object presence, distances, and "
                "ego-corridor traffic density. Traffic-light state remains a visual "
                "judgement and must not be copied from this prior."
            ),
        },
        "modality_usage_in_current_prefill": {
            "camera_pixels_used": False,
            "lidar_points_used": False,
            "radar_points_used": False,
            "used_inputs": [
                "sample/sample_annotation category statistics",
                "sample_data + ego_pose for ego-reference distance",
                "log location metadata",
            ],
            "note": (
                "Current prefill is table-driven heuristics. Sensor file paths are kept only "
                "for manual review/traceability and are not parsed by a vision model yet."
            ),
        },
    }
