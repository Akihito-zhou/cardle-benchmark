"""Centralized runtime settings used across experiments.

The goal of this module is to keep path definitions and research-wide defaults
in one place. Experiments can then import the same settings object instead of
redefining directory names, dataset roots, split paths, or checkpoint policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cardle.utils.io_utils import read_yaml, resolve_path


@dataclass(frozen=True)
class PathSettings:
    """Filesystem paths shared by all experiments."""

    project_root: Path
    nuscenes_root: Path
    split_resources_dir: Path
    evaluation_resources_dir: Path
    interim_data_dir: Path
    processed_data_dir: Path
    runs_dir: Path
    experiment_configs_dir: Path


@dataclass(frozen=True)
class RuntimeSettings:
    """Global runtime knobs used by experiments."""

    checkpoint_flush_interval: int = 1
    default_resume: bool = True
    default_samples_per_scene: int = 1


@dataclass(frozen=True)
class DatasetSettings:
    """Dataset-wide settings independent of a specific experiment."""

    name: str
    version: str


@dataclass(frozen=True)
class GlobalSettings:
    """Single object passed into adapters, builders, and experiments."""

    paths: PathSettings
    runtime: RuntimeSettings
    dataset: DatasetSettings


def load_global_settings(project_root: Path) -> GlobalSettings:
    """Load centralized settings from local path config."""

    config = read_yaml(project_root / "configs" / "local" / "project_paths.local.yaml")
    dataset_root = resolve_path(project_root, config["dataset"]["nuscenes_root"])
    dataset_version = config["dataset"]["nuscenes_version"]

    return GlobalSettings(
        paths=PathSettings(
            project_root=project_root,
            nuscenes_root=dataset_root,
            split_resources_dir=resolve_path(project_root, config["resources"]["splits_dir"]),
            evaluation_resources_dir=resolve_path(project_root, config["resources"]["evaluation_dir"]),
            interim_data_dir=resolve_path(project_root, config["data_products"]["interim_dir"]),
            processed_data_dir=resolve_path(project_root, config["data_products"]["processed_dir"]),
            runs_dir=resolve_path(project_root, config["artifacts"]["runs_dir"]),
            experiment_configs_dir=project_root / "configs" / "experiments",
        ),
        runtime=RuntimeSettings(),
        dataset=DatasetSettings(name="CARDLE-nuScenes", version=dataset_version),
    )
