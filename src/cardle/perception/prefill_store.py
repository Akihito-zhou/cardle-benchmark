"""Lookup store for persisted visual-variable prefills."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from cardle.utils.io_utils import read_jsonl


class PerceptionPrefillStore:
    """Load VLM prefill records by sample id."""

    def __init__(self, records_by_sample_id: Dict[str, Dict[str, object]]) -> None:
        self.records_by_sample_id = records_by_sample_id

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        field: str = "normalized_prefill",
    ) -> "PerceptionPrefillStore":
        records_by_sample_id: Dict[str, Dict[str, object]] = {}
        for record in read_jsonl(path):
            sample_id = str(record["sample_id"])
            if sample_id in records_by_sample_id:
                raise ValueError(f"Duplicate perception prefill for sample_id={sample_id}")
            records_by_sample_id[sample_id] = {
                "sample_id": sample_id,
                "backend": record.get("backend", ""),
                "model_name": record.get("model_name", ""),
                "parse_error": record.get("parse_error", ""),
                "validation_warnings": record.get("validation_warnings", []),
                "prefill": record.get(field, {}) or {},
            }
        return cls(records_by_sample_id)

    def get_prefill(self, sample_id: str) -> Dict[str, object] | None:
        record = self.records_by_sample_id.get(sample_id)
        if record is None:
            return None
        return dict(record)


class EmptyPerceptionPrefillStore:
    """Null-object store used when perception prefill is disabled."""

    def get_prefill(self, sample_id: str) -> None:
        return None
