"""Shared helpers for experiment runners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict

from cardle.config.global_settings import GlobalSettings, load_global_settings
from cardle.utils.io_utils import read_yaml, write_yaml


class BaseExperimentRunner(ABC):
    """Base class that centralizes config and run-directory setup."""

    def __init__(self, project_root: Path, config_path: Path) -> None:
        self.project_root = project_root
        self.config_path = config_path
        self.global_settings: GlobalSettings = load_global_settings(project_root)
        self.config = read_yaml(config_path)

    @abstractmethod
    def run(self) -> Dict[str, object]:
        """Execute the full experiment and return a machine-readable summary."""

    @staticmethod
    def merge_config(base_config: Dict[str, object], override_config: Dict[str, object]) -> Dict[str, object]:
        """Shallow-merge two config blocks.

        This keeps the configuration readable in YAML while still allowing each
        experiment variant to override only the settings it actually changes.
        """

        merged = dict(base_config)
        merged.update(override_config)
        return merged

    def write_resolved_config(self, output_path: Path, payload: Dict[str, object]) -> None:
        write_yaml(output_path, payload)
