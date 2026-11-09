"""nuScenes adapter that emits a reusable normalized sample schema."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

from cardle.config.global_settings import GlobalSettings
from cardle.definitions.constants import (
    BARRIER_PREFIX,
    BICYCLE_PREFIX,
    DEFAULT_SENSOR_CHANNELS,
    MOTORCYCLE_PREFIX,
    PEDESTRIAN_PREFIX,
    VEHICLE_PREFIX,
)
from cardle.definitions.schemas import DatasetObjectSummary, NormalizedSample

from .base import BaseDatasetAdapter


class NuScenesAdapter(BaseDatasetAdapter):
    """Normalize nuScenes samples into a dataset-agnostic representation.

    The adapter keeps all nuScenes-specific table logic here so graph builders,
    intervention engines, and experiments do not need to know anything about
    raw nuScenes records.
    """

    def __init__(self, settings: GlobalSettings, config: Dict[str, object]) -> None:
        self.settings = settings
        self.config = config
        self.sensor_channels: Sequence[str] = tuple(
            config.get("sensor_channels", DEFAULT_SENSOR_CHANNELS)
        )
        self.nusc = NuScenes(
            version=settings.dataset.version,
            dataroot=str(settings.paths.nuscenes_root),
            verbose=bool(config.get("verbose", False)),
        )
        self.scene_by_name = {scene["name"]: scene for scene in self.nusc.scene}

    def iter_normalized_samples(
        self,
        scene_names_by_split: Dict[str, List[str]],
        samples_per_scene: int,
        max_scenes_per_split: Optional[int] = None,
    ) -> Iterator[NormalizedSample]:
        explicit_sample_ids = self._load_explicit_sample_ids()
        if explicit_sample_ids:
            split_by_scene = {
                scene_name: split_name
                for split_name, scene_names in scene_names_by_split.items()
                for scene_name in scene_names
            }
            for sample_id in explicit_sample_ids:
                if ":" not in sample_id:
                    raise ValueError(f"sample_ids must use scene-name:sample-token format: {sample_id}")
                scene_name, sample_token = sample_id.split(":", 1)
                yield self._build_normalized_sample(
                    split_name=split_by_scene.get(scene_name, "unknown"),
                    scene_name=scene_name,
                    sample_token=sample_token,
                )
            return

        for split_name, scene_names in scene_names_by_split.items():
            selected_scene_names = list(scene_names)
            if max_scenes_per_split is not None:
                selected_scene_names = selected_scene_names[:max_scenes_per_split]

            for scene_name in selected_scene_names:
                for sample_token in self._select_scene_sample_tokens(
                    scene_name=scene_name,
                    samples_per_scene=samples_per_scene,
                ):
                    yield self._build_normalized_sample(
                        split_name=split_name,
                        scene_name=scene_name,
                        sample_token=sample_token,
                    )

    def _load_explicit_sample_ids(self) -> List[str]:
        sample_ids = [str(item).strip() for item in self.config.get("sample_ids", []) if str(item).strip()]
        sample_ids_file = str(self.config.get("sample_ids_file", "") or "").strip()
        if sample_ids_file:
            path = Path(sample_ids_file)
            if not path.is_absolute():
                path = self.settings.paths.project_root / path
            with path.open("r", encoding="utf-8") as f:
                sample_ids.extend(line.strip() for line in f if line.strip())
        return list(dict.fromkeys(sample_ids))

    def _select_scene_sample_tokens(
        self,
        scene_name: str,
        samples_per_scene: int,
    ) -> List[str]:
        all_tokens = self._collect_scene_sample_tokens(scene_name)
        if samples_per_scene <= 0 or samples_per_scene >= len(all_tokens):
            return all_tokens
        if samples_per_scene == 1:
            return [all_tokens[0]]

        step = (len(all_tokens) - 1) / float(samples_per_scene - 1)
        indices = sorted({round(index * step) for index in range(samples_per_scene)})
        return [all_tokens[index] for index in indices]

    def _collect_scene_sample_tokens(self, scene_name: str) -> List[str]:
        scene = self.scene_by_name[scene_name]
        tokens: List[str] = []
        current_token = scene["first_sample_token"]

        while current_token:
            sample = self.nusc.get("sample", current_token)
            tokens.append(current_token)
            current_token = sample["next"] or ""

        return tokens

    def _build_normalized_sample(
        self,
        split_name: str,
        scene_name: str,
        sample_token: str,
    ) -> NormalizedSample:
        sample = self.nusc.get("sample", sample_token)
        scene = self.scene_by_name[scene_name]
        log_record = self.nusc.get("log", scene["log_token"])
        annotations = [self.nusc.get("sample_annotation", token) for token in sample["anns"]]
        ego_pose = self._resolve_ego_pose(sample)
        ego_translation = ego_pose.get("translation") if ego_pose else None
        ego_rotation = ego_pose.get("rotation") if ego_pose else None

        category_counts: Dict[str, int] = {}
        distances_by_prefix = {
            "pedestrian": [],
            "vehicle": [],
            "barrier": [],
        }
        vehicle_ego_positions: List[Dict[str, float]] = []

        for annotation in annotations:
            category_name = annotation["category_name"]
            category_counts[category_name] = category_counts.get(category_name, 0) + 1

            distance = self._distance_to_ego(annotation["translation"], ego_translation)
            if distance is None:
                continue

            if category_name.startswith(PEDESTRIAN_PREFIX):
                distances_by_prefix["pedestrian"].append(distance)
            elif category_name.startswith(VEHICLE_PREFIX):
                distances_by_prefix["vehicle"].append(distance)
                ego_xy = self._annotation_to_ego_xy(
                    annotation_translation=annotation["translation"],
                    ego_translation=ego_translation,
                    ego_rotation=ego_rotation,
                )
                if ego_xy is not None:
                    vehicle_ego_positions.append(
                        {
                            "x": ego_xy[0],
                            "y": ego_xy[1],
                            "distance": math.hypot(ego_xy[0], ego_xy[1]),
                        }
                    )
            elif category_name.startswith(BARRIER_PREFIX):
                distances_by_prefix["barrier"].append(distance)

        object_summary = DatasetObjectSummary(
            category_counts=category_counts,
            pedestrian_count=self._count_categories(category_counts, PEDESTRIAN_PREFIX),
            vehicle_count=self._count_categories(category_counts, VEHICLE_PREFIX),
            bicycle_count=self._count_categories(category_counts, BICYCLE_PREFIX)
            + self._count_categories(category_counts, MOTORCYCLE_PREFIX),
            barrier_count=self._count_categories(category_counts, BARRIER_PREFIX),
        )

        derived_features = {
            "sample_annotation_count": len(annotations),
            "has_two_wheeler": object_summary.bicycle_count > 0,
            "closest_pedestrian_distance_m": self._safe_min(
                distances_by_prefix["pedestrian"]
            ),
            "closest_vehicle_distance_m": self._safe_min(distances_by_prefix["vehicle"]),
            "closest_barrier_distance_m": self._safe_min(distances_by_prefix["barrier"]),
            "objects_within_20m": sum(
                1 for group in distances_by_prefix.values() for distance in group if distance <= 20.0
            ),
            **self._vehicle_spatial_features(vehicle_ego_positions),
            # Placeholder until map- or perception-backed traffic-light parsing is added.
            "traffic_light_state": "unknown",
        }

        return NormalizedSample(
            sample_id=f"{scene_name}:{sample_token}",
            dataset_name=self.settings.dataset.name,
            dataset_version=self.settings.dataset.version,
            split=split_name,
            scene_name=scene_name,
            sample_token=sample_token,
            timestamp=int(sample["timestamp"]),
            location=log_record.get("location", "unknown"),
            sensor_paths=self._resolve_sensor_paths(sample),
            object_summary=object_summary,
            derived_features=derived_features,
            raw_record_refs={
                "scene_token": scene["token"],
                "sample_token": sample_token,
                "log_token": scene["log_token"],
            },
        )

    def _resolve_sensor_paths(self, sample: Dict[str, object]) -> Dict[str, str]:
        sensor_paths: Dict[str, str] = {}
        for channel in self.sensor_channels:
            sample_data_token = sample["data"].get(channel)
            if not sample_data_token:
                continue
            sensor_paths[channel] = str(Path(self.nusc.get_sample_data_path(sample_data_token)))
        return sensor_paths

    def _resolve_ego_pose(self, sample: Dict[str, object]) -> Optional[Dict[str, object]]:
        sample_data_token = sample["data"].get("LIDAR_TOP")
        if sample_data_token is None:
            sample_data_token = next(iter(sample["data"].values()), None)
        if sample_data_token is None:
            return None

        sample_data = self.nusc.get("sample_data", sample_data_token)
        return self.nusc.get("ego_pose", sample_data["ego_pose_token"])

    @staticmethod
    def _distance_to_ego(
        annotation_translation: Sequence[float],
        ego_translation: Optional[Sequence[float]],
    ) -> Optional[float]:
        if ego_translation is None:
            return None
        return math.dist(annotation_translation[:3], ego_translation[:3])

    @staticmethod
    def _annotation_to_ego_xy(
        annotation_translation: Sequence[float],
        ego_translation: Optional[Sequence[float]],
        ego_rotation: Optional[Sequence[float]],
    ) -> Optional[Sequence[float]]:
        if ego_translation is None or ego_rotation is None:
            return None
        relative = [
            float(annotation_translation[index]) - float(ego_translation[index])
            for index in range(3)
        ]
        ego_frame = Quaternion(ego_rotation).inverse.rotate(relative)
        return ego_frame[:2]

    @staticmethod
    def _vehicle_spatial_features(vehicle_ego_positions: Sequence[Dict[str, float]]) -> Dict[str, object]:
        near_20 = [item for item in vehicle_ego_positions if item["distance"] <= 20.0]
        front_30 = [
            item
            for item in vehicle_ego_positions
            if 0.0 < item["x"] <= 30.0 and abs(item["y"]) <= 15.0
        ]
        corridor_30 = [
            item
            for item in vehicle_ego_positions
            if 0.0 < item["x"] <= 30.0 and abs(item["y"]) <= 4.0
        ]
        return {
            "near_vehicle_count_20m": len(near_20),
            "front_vehicle_count_30m": len(front_30),
            "ego_corridor_vehicle_count_30m": len(corridor_30),
            "closest_front_vehicle_distance_m": NuScenesAdapter._safe_min(
                [item["distance"] for item in front_30]
            ),
            "closest_corridor_vehicle_distance_m": NuScenesAdapter._safe_min(
                [item["distance"] for item in corridor_30]
            ),
        }

    @staticmethod
    def _count_categories(category_counts: Dict[str, int], prefix: str) -> int:
        return sum(
            count for category_name, count in category_counts.items() if category_name.startswith(prefix)
        )

    @staticmethod
    def _safe_min(values: Sequence[float]) -> Optional[float]:
        return min(values) if values else None
