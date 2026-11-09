"""Formal gold-annotation draft generation with quota-based sampling."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from cardle.config.global_settings import load_global_settings
from cardle.data import build_dataset_adapter
from cardle.graphs import build_graph_builder
from cardle.interventions import build_intervention_engine
from cardle.utils.io_utils import read_json, read_yaml, resolve_path, write_json, write_yaml

from .pilot_generation import _build_annotation_draft


FORMAL_STRATUM_QUOTAS = {
    "traffic_control_interaction": 8,
    "pedestrian_crossing_or_near_path": 8,
    "visible_non_conflicting_pedestrian": 7,
    "front_obstacle_or_lead_vehicle_constraint": 7,
    "parked_vehicle_or_occlusion_context": 6,
    "adjacent_lane_or_lane_change_interaction": 5,
    "normal_driving_negative": 6,
    "low_light_or_difficult_visibility": 3,
}

FORMAL_50_POLICY = "formal_50_sampling_policy"
FORMAL_50_POLICY_DOC = "docs/pre_work/research_plan/formal_50_sampling_policy.md"
FORMAL_TRAINVAL_POLICY = "formal_trainval_scaled_sampling_policy_v1"
FORMAL_TRAINVAL_POLICY_DOC = (
    "docs/pre_work/research_plan/formal_trainval_scaled_sampling_policy_v1.md"
)

PILOT_TO_FORMAL_STRATUM = {
    "traffic_light_interaction": "traffic_control_interaction",
    "pedestrian_interaction": "pedestrian_crossing_or_near_path",
    "frontal_obstacle_interaction": "front_obstacle_or_lead_vehicle_constraint",
    "adjacent_lane_interaction": "adjacent_lane_or_lane_change_interaction",
    "normal_driving": "normal_driving_negative",
    "mixed_interaction": "parked_vehicle_or_occlusion_context",
}


def generate_formal_annotation_subset(
    project_root: Path,
    experiment_config_path: Path,
    schema_path: Path,
    template_path: Path,
    output_dir: Path,
    target_count: int,
    seed: int,
    samples_per_scene: int,
    max_samples_per_scene: int,
    pilot_gold_dir: Path | None = None,
) -> Dict[str, object]:
    """Generate formal draft annotations using the formal sampling policy.

    The selector uses available structured metadata and optional pilot-gold
    scene hints. It intentionally produces drafts, not final labels: quota tags
    are sampling aids and must be checked during human review.
    """

    settings = load_global_settings(project_root)
    experiment_config = read_yaml(experiment_config_path)
    schema = read_yaml(schema_path)
    template = json.loads(template_path.read_text(encoding="utf-8-sig"))

    dataset_cfg = dict(experiment_config.get("dataset", {}))
    dataset_cfg["samples_per_scene"] = samples_per_scene
    graph_builder_cfg = dict(experiment_config.get("graph_builder", {}))
    intervention_cfg = dict(experiment_config.get("intervention_engine", {}))
    split_payload = read_json(resolve_path(project_root, str(dataset_cfg["split_file"])))

    scene_names_by_split = {
        split_name: list(split_payload["scene_names"].get(split_name, []))
        for split_name in dataset_cfg.get("splits", ["train", "val", "test"])
    }

    pilot_scene_hints = _load_pilot_scene_hints(pilot_gold_dir) if pilot_gold_dir else {}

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
        samples_per_scene=int(dataset_cfg.get("samples_per_scene", 0)),
        max_scenes_per_split=dataset_cfg.get("max_scenes_per_split"),
    ):
        graph_record = graph_builder.build(sample)
        graph_record.candidate_interventions = intervention_engine.generate(sample, graph_record)
        tags = _sampling_tags(sample, graph_record.variable_state, pilot_scene_hints)
        candidates.append(
            {
                "sample": sample,
                "graph_record": graph_record,
                "primary_sampling_stratum": _primary_stratum(tags),
                "secondary_sampling_tags": tags,
            }
        )

    selection = _select_formal_candidates(
        candidates=candidates,
        target_count=target_count,
        quotas=_scaled_quotas(target_count),
        seed=seed,
        max_samples_per_scene=max_samples_per_scene,
    )
    policy_name = _sampling_policy_name(target_count)
    policy_doc = _sampling_policy_doc(target_count)

    drafts_dir = output_dir / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)

    draft_records: List[Dict[str, object]] = []
    for item in selection["selected_candidates"]:
        draft = _build_annotation_draft(
            template=template,
            schema_id=str(schema["schema"]["id"]),
            sample=item["sample"],
            graph_record=item["graph_record"],
            draft_scene_type=_draft_scene_type(str(item["primary_sampling_stratum"])),
            scene_type_source="formal_sampling_policy_v1_structured_prefill",
        )
        draft["annotation_metadata"].update(
            {
                "annotator_id": "",
                "review_status": "draft_prefill",
                "adjudication_status": "not_started",
                "policy_version": "v1_front_triplet",
                "annotation_notes": "",
            }
        )
        draft["sampling_metadata"] = {
            "policy": policy_name,
            "policy_doc": policy_doc,
            "primary_sampling_stratum": item["primary_sampling_stratum"],
            "secondary_sampling_tags": item["secondary_sampling_tags"],
            "selection_seed": seed,
            "needs_human_stratum_confirmation": True,
        }

        draft_path = drafts_dir / f"{_formal_filename(draft['sample_id'])}.json"
        write_json(draft_path, draft)
        draft_records.append(
            {
                "sample_id": draft["sample_id"],
                "scene_name": draft["scene_name"],
                "split": draft["split"],
                "primary_sampling_stratum": item["primary_sampling_stratum"],
                "secondary_sampling_tags": item["secondary_sampling_tags"],
                "draft_path": str(draft_path),
            }
        )

    manifest = {
        "schema_id": schema["schema"]["id"],
        "experiment_config": str(experiment_config_path),
        "sampling_policy": policy_name,
        "sampling_policy_doc": policy_doc,
        "seed": seed,
        "target_count": target_count,
        "selected_sample_count": len(draft_records),
        "output_dir": str(output_dir),
        "drafts_dir": str(drafts_dir),
        "quotas": selection["quotas"],
        "available_counts_by_stratum": selection["available_counts_by_stratum"],
        "selected_counts_by_stratum": selection["selected_counts_by_stratum"],
        "shortfalls_by_stratum": selection["shortfalls_by_stratum"],
        "selected_counts_by_split": dict(Counter(record["split"] for record in draft_records)),
        "selected_counts_by_scene": dict(Counter(record["scene_name"] for record in draft_records)),
        "draft_records": draft_records,
        "notes": [
            "Formal drafts are sampled from structured metadata and optional pilot scene hints.",
            "Sampling strata are aids for quota coverage and must be confirmed by human annotators.",
            "If a stratum has a shortfall, the selector fills remaining capacity from diverse unused samples.",
        ],
    }

    write_json(output_dir / "manifest.json", manifest)
    write_yaml(output_dir / "selection_summary.yaml", manifest)
    return manifest


def _sampling_policy_name(target_count: int) -> str:
    if target_count == sum(FORMAL_STRATUM_QUOTAS.values()):
        return FORMAL_50_POLICY
    return FORMAL_TRAINVAL_POLICY


def _sampling_policy_doc(target_count: int) -> str:
    if target_count == sum(FORMAL_STRATUM_QUOTAS.values()):
        return FORMAL_50_POLICY_DOC
    return FORMAL_TRAINVAL_POLICY_DOC


def _load_pilot_scene_hints(pilot_gold_dir: Path) -> Dict[str, set[str]]:
    hints: Dict[str, set[str]] = defaultdict(set)
    if not pilot_gold_dir.exists():
        return hints
    for path in sorted(pilot_gold_dir.glob("*.json")):
        annotation = read_json(path)
        scene_name = str(annotation.get("scene_name", ""))
        if not scene_name:
            continue
        scene_type = str(annotation.get("scene_type", ""))
        if scene_type in PILOT_TO_FORMAL_STRATUM:
            hints[scene_name].add(PILOT_TO_FORMAL_STRATUM[scene_type])
        variables = annotation.get("gold_variables", {})
        if variables.get("pedestrian_presence") and variables.get("pedestrian_crossing_status") == "none":
            hints[scene_name].add("visible_non_conflicting_pedestrian")
        if variables.get("traffic_light_state") in {"red", "yellow", "green"}:
            hints[scene_name].add("traffic_control_interaction")
    return hints


def _sampling_tags(sample, variable_state: Dict[str, object], pilot_scene_hints: Dict[str, set[str]]) -> List[str]:
    tags = set(pilot_scene_hints.get(sample.scene_name, set()))
    summary = sample.object_summary
    derived = sample.derived_features

    closest_pedestrian = derived.get("closest_pedestrian_distance_m")
    closest_vehicle = derived.get("closest_vehicle_distance_m")
    closest_barrier = derived.get("closest_barrier_distance_m")
    vehicle_density = str(variable_state.get("vehicle_density", "low"))

    if str(variable_state.get("traffic_light_state", "unknown")) in {"red", "yellow", "green"}:
        tags.add("traffic_control_interaction")
    if summary.pedestrian_count > 0:
        if closest_pedestrian is not None and float(closest_pedestrian) <= 20.0:
            tags.add("pedestrian_crossing_or_near_path")
        else:
            tags.add("visible_non_conflicting_pedestrian")
    if bool(variable_state.get("front_obstacle_presence")) or (
        closest_vehicle is not None and float(closest_vehicle) <= 12.0
    ):
        tags.add("front_obstacle_or_lead_vehicle_constraint")
    if summary.vehicle_count >= 6 or vehicle_density in {"medium", "high"}:
        tags.add("parked_vehicle_or_occlusion_context")
    if bool(variable_state.get("adjacent_lane_blocked")):
        tags.add("adjacent_lane_or_lane_change_interaction")
    if summary.bicycle_count > 0:
        tags.add("two_wheeler_presence")
    if closest_barrier is not None and float(closest_barrier) <= 15.0:
        tags.add("front_obstacle_or_lead_vehicle_constraint")
    if _is_low_light_scene(sample):
        tags.add("low_light_or_difficult_visibility")

    action_factors = set(variable_state.get("primary_factors_prefill", []) or [])
    if not tags or (
        variable_state.get("ego_action") == "go"
        and not action_factors
        and summary.pedestrian_count == 0
        and summary.barrier_count == 0
        and vehicle_density == "low"
    ):
        tags.add("normal_driving_negative")

    return sorted(tags)


def _is_low_light_scene(sample) -> bool:
    # nuScenes mini does not expose lighting directly in the normalized schema.
    # Use known nighttime-ish scene hints only as weak sampling aids; annotators
    # must confirm visibility conditions during review.
    return sample.scene_name in {"scene-1094", "scene-1100"}


def _primary_stratum(tags: Iterable[str]) -> str:
    priority = [
        "traffic_control_interaction",
        "pedestrian_crossing_or_near_path",
        "visible_non_conflicting_pedestrian",
        "front_obstacle_or_lead_vehicle_constraint",
        "parked_vehicle_or_occlusion_context",
        "adjacent_lane_or_lane_change_interaction",
        "low_light_or_difficult_visibility",
        "normal_driving_negative",
    ]
    tag_set = set(tags)
    for stratum in priority:
        if stratum in tag_set:
            return stratum
    return "normal_driving_negative"


def _scaled_quotas(target_count: int) -> Dict[str, int]:
    if target_count == sum(FORMAL_STRATUM_QUOTAS.values()):
        return dict(FORMAL_STRATUM_QUOTAS)
    total = sum(FORMAL_STRATUM_QUOTAS.values())
    scaled = {
        key: int(value * target_count / total)
        for key, value in FORMAL_STRATUM_QUOTAS.items()
    }
    while sum(scaled.values()) < target_count:
        key = max(FORMAL_STRATUM_QUOTAS, key=lambda item: FORMAL_STRATUM_QUOTAS[item] - scaled[item])
        scaled[key] += 1
    return scaled


def _select_formal_candidates(
    candidates: List[Dict[str, object]],
    target_count: int,
    quotas: Dict[str, int],
    seed: int,
    max_samples_per_scene: int,
) -> Dict[str, object]:
    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)

    by_stratum: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for item in shuffled:
        for tag in item.get("secondary_sampling_tags", []):
            if tag in quotas:
                by_stratum[str(tag)].append(item)

    selected: List[Dict[str, object]] = []
    selected_ids = set()
    scene_counts: Counter[str] = Counter()

    for stratum, quota in quotas.items():
        for item in _diverse_order(by_stratum.get(stratum, [])):
            if len([x for x in selected if x["primary_sampling_stratum"] == stratum]) >= quota:
                break
            if _can_select(item, selected_ids, scene_counts, max_samples_per_scene):
                _select(_with_primary_stratum(item, stratum), selected, selected_ids, scene_counts)

    if len(selected) < target_count:
        for item in _diverse_order(shuffled):
            if len(selected) >= target_count:
                break
            if _can_select(item, selected_ids, scene_counts, max_samples_per_scene):
                _select(item, selected, selected_ids, scene_counts)

    if len(selected) < target_count:
        for item in shuffled:
            if len(selected) >= target_count:
                break
            if str(item["sample"].sample_id) not in selected_ids:
                _select(item, selected, selected_ids, scene_counts)

    available_counts = {key: len(by_stratum.get(key, [])) for key in quotas}
    selected_counts = dict(Counter(str(item["primary_sampling_stratum"]) for item in selected))
    shortfalls = {
        key: max(0, quotas[key] - selected_counts.get(key, 0))
        for key in quotas
    }
    return {
        "selected_candidates": selected[:target_count],
        "quotas": quotas,
        "available_counts_by_stratum": available_counts,
        "selected_counts_by_stratum": selected_counts,
        "shortfalls_by_stratum": shortfalls,
    }


def _diverse_order(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for item in items:
        grouped[item["sample"].scene_name].append(item)

    ordered: List[Dict[str, object]] = []
    while grouped:
        for scene_name in sorted(list(grouped)):
            bucket = grouped[scene_name]
            ordered.append(bucket.pop(0))
            if not bucket:
                del grouped[scene_name]
    return ordered


def _can_select(
    item: Dict[str, object],
    selected_ids: set[str],
    scene_counts: Counter[str],
    max_samples_per_scene: int,
) -> bool:
    sample = item["sample"]
    if str(sample.sample_id) in selected_ids:
        return False
    return max_samples_per_scene <= 0 or scene_counts[sample.scene_name] < max_samples_per_scene


def _select(
    item: Dict[str, object],
    selected: List[Dict[str, object]],
    selected_ids: set[str],
    scene_counts: Counter[str],
) -> None:
    sample = item["sample"]
    selected.append(item)
    selected_ids.add(str(sample.sample_id))
    scene_counts[sample.scene_name] += 1


def _with_primary_stratum(item: Dict[str, object], stratum: str) -> Dict[str, object]:
    updated = dict(item)
    updated["primary_sampling_stratum"] = stratum
    return updated


def _draft_scene_type(primary_sampling_stratum: str) -> str:
    mapping = {
        "traffic_control_interaction": "traffic_light_interaction",
        "pedestrian_crossing_or_near_path": "pedestrian_interaction",
        "visible_non_conflicting_pedestrian": "normal_driving",
        "front_obstacle_or_lead_vehicle_constraint": "frontal_obstacle_interaction",
        "parked_vehicle_or_occlusion_context": "normal_driving",
        "adjacent_lane_or_lane_change_interaction": "adjacent_lane_interaction",
        "normal_driving_negative": "normal_driving",
        "low_light_or_difficult_visibility": "normal_driving",
    }
    return mapping.get(primary_sampling_stratum, "mixed_interaction")


def _formal_filename(sample_id: str) -> str:
    return sample_id.replace(":", "_").replace("/", "_").replace("\\", "_")
