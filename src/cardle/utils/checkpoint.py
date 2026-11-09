"""Checkpoint helpers for resumable experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from cardle.utils.io_utils import read_json, write_json


@dataclass
class CheckpointManifest:
    """Serializable experiment progress state."""

    experiment_id: str
    completed_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "experiment_id": self.experiment_id,
            "completed_ids": self.completed_ids,
            "metadata": self.metadata,
        }


class JsonCheckpointStore:
    """JSON-backed checkpoint store with a small, explicit API."""

    def __init__(self, path: Path, experiment_id: str) -> None:
        self.path = path
        if path.exists():
            payload = read_json(path)
            self.manifest = CheckpointManifest(
                experiment_id=payload["experiment_id"],
                completed_ids=list(payload.get("completed_ids", [])),
                metadata=dict(payload.get("metadata", {})),
            )
        else:
            self.manifest = CheckpointManifest(experiment_id=experiment_id)
            self.flush()

    def is_completed(self, sample_id: str) -> bool:
        return sample_id in self.manifest.completed_ids

    def mark_completed(self, sample_id: str) -> None:
        if sample_id not in self.manifest.completed_ids:
            self.manifest.completed_ids.append(sample_id)

    def update_metadata(self, **kwargs: object) -> None:
        self.manifest.metadata.update(kwargs)

    def flush(self) -> None:
        write_json(self.path, self.manifest.to_dict())
