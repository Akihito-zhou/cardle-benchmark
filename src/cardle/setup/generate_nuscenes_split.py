"""Shared logic for generating deterministic nuScenes split files."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

from nuscenes.nuscenes import NuScenes

from cardle.utils.io_utils import read_yaml, resolve_path, write_json


def _split_items(
    items: List[dict],
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> Dict[str, List[dict]]:
    ordered = sorted(items, key=lambda item: (item["name"], item["token"]))
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n_total = len(ordered)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test_start = n_train + n_val

    return {
        "train": ordered[:n_train],
        "val": ordered[n_train:n_test_start],
        "test": ordered[n_test_start:],
    }


def generate_nuscenes_split(
    project_root: Path,
    config_path: Path,
    output_path: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict:
    """Generate and persist a deterministic scene-level split definition."""

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.0.")

    config = read_yaml(config_path)
    dataset_cfg = config.get("dataset", {})
    resources_cfg = config.get("resources", {})

    dataroot = resolve_path(project_root, dataset_cfg["nuscenes_root"])
    version = dataset_cfg.get("nuscenes_version", "v1.0-mini")
    splits_dir = resolve_path(
        project_root,
        resources_cfg.get("splits_dir", "resources/splits"),
    )
    splits_dir.mkdir(parents=True, exist_ok=True)

    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=False)
    scene_records = [
        {
            "token": scene["token"],
            "name": scene["name"],
            "description": scene["description"],
            "log_token": scene["log_token"],
        }
        for scene in nusc.scene
    ]

    split = _split_items(
        scene_records,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    payload = {
        "dataset": "CARDLE-nuScenes",
        "dataset_version": version,
        "split_seed": seed,
        "split_ratio": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "scene_names": {key: [item["name"] for item in value] for key, value in split.items()},
        "scene_tokens": {key: [item["token"] for item in value] for key, value in split.items()},
        "counts": {key: len(value) for key, value in split.items()},
    }

    write_json(output_path, payload)
    return payload
