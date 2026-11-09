"""Record construction for visual-prefill outputs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict

from .normalization import NORMALIZATION_VERSION


def build_prefill_record(
    sample: Dict[str, object],
    backend: str,
    model_name: str,
    prompt: str,
    prediction: Dict[str, object],
    normalized_prefill: Dict[str, object],
    validation_warnings: list[str],
    prompt_template_path: str | Path | None = None,
) -> Dict[str, object]:
    """Build the persisted JSONL row for one visual-prefill prediction."""

    prompt_title = next((line.strip() for line in prompt.splitlines() if line.strip()), "")
    prompt_template_meta = _prompt_template_meta(prompt_template_path)
    return {
        "sample_id": sample["sample_id"],
        "scene_name": sample["scene_name"],
        "split": sample.get("split", ""),
        "backend": backend,
        "model_name": model_name,
        "sensor_paths": sample["sensor_paths"],
        "prompt_title": prompt_title,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        **prompt_template_meta,
        "prompt": prompt,
        "raw_output": prediction["raw_output"],
        "parsed_prefill": prediction["parsed_prefill"],
        "normalized_prefill": normalized_prefill,
        "normalization_version": NORMALIZATION_VERSION,
        "validation_warnings": validation_warnings,
        "parse_error": prediction.get("parse_error", ""),
    }


def _prompt_template_meta(prompt_template_path: str | Path | None) -> Dict[str, object]:
    if prompt_template_path is None:
        return {}
    path = Path(prompt_template_path)
    try:
        template_text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return {"prompt_template_path": str(path)}
    template_title = next(
        (line.strip() for line in template_text.splitlines() if line.strip()),
        "",
    )
    return {
        "prompt_template_path": str(path),
        "prompt_template_title": template_title,
        "prompt_template_sha256": hashlib.sha256(
            template_text.encode("utf-8")
        ).hexdigest(),
    }
