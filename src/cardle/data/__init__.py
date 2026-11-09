"""Dataset adapter registry."""

from __future__ import annotations

from typing import Dict

from cardle.config.global_settings import GlobalSettings

from .base import BaseDatasetAdapter


def build_dataset_adapter(
    adapter_name: str,
    settings: GlobalSettings,
    config: Dict[str, object],
) -> BaseDatasetAdapter:
    """Construct a dataset adapter from a short config name."""

    normalized = adapter_name.strip().lower()
    if normalized == "nuscenes":
        # Keep nuScenes and its plotting stack out of lightweight commands
        # such as `compute-metrics` and `--help`.
        from .nuscenes_adapter import NuScenesAdapter

        return NuScenesAdapter(settings=settings, config=config)
    raise ValueError(f"Unsupported dataset adapter: {adapter_name}")


__all__ = ["BaseDatasetAdapter", "build_dataset_adapter"]
