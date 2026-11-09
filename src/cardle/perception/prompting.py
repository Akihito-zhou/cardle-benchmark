"""Prompt construction for visual-variable prefill."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .schema import OUTPUT_TEMPLATE, PREFILL_SCHEMA


_REPO_ROOT = Path(__file__).resolve().parents[3]
_HUMAN_REVIEW_CALIBRATION_PATH = (
    _REPO_ROOT / "resources" / "prompts" / "cardle_human_review_calibration_v1.md"
)
ORIGINAL_VISUAL_PREFILL_PROMPT_PATH = (
    _REPO_ROOT / "resources" / "prompts" / "cardle_visual_prefill_prompt_v1.md"
)
DEFAULT_VISUAL_PREFILL_PROMPT_PATH = (
    _REPO_ROOT
    / "resources"
    / "prompts"
    / "cardle_visual_prefill_prompt_v2.md"
)
V3_VISUAL_PREFILL_PROMPT_PATH = (
    _REPO_ROOT
    / "resources"
    / "prompts"
    / "cardle_visual_prefill_prompt_v3.md"
)


def build_visual_prefill_prompt(
    sample: Dict[str, object],
    prompt_template_path: str | Path | None = None,
) -> str:
    """Build the fixed prompt used by visual prefill backends."""

    template_path = resolve_visual_prefill_prompt_template_path(prompt_template_path)
    structured_context = _build_structured_context(sample)
    human_review_calibration = _load_human_review_calibration()
    return (
        _load_prompt_template(template_path)
        .replace("{{HUMAN_REVIEW_CALIBRATION}}", human_review_calibration)
        .replace(
            "{{OUTPUT_TEMPLATE}}",
            json.dumps(
                _output_template_for_prompt(template_path),
                ensure_ascii=False,
                indent=2,
            ),
        )
        .replace(
            "{{STRUCTURED_CONTEXT}}",
            json.dumps(structured_context, ensure_ascii=False, indent=2),
        )
    )


def resolve_visual_prefill_prompt_template_path(
    prompt_template_path: str | Path | None,
) -> Path:
    """Resolve a named prompt template selector or explicit prompt path."""

    return _resolve_prompt_template_path(prompt_template_path)


def _resolve_prompt_template_path(prompt_template_path: str | Path | None) -> Path:
    if prompt_template_path in {None, ""}:
        return DEFAULT_VISUAL_PREFILL_PROMPT_PATH
    raw = str(prompt_template_path)
    if raw == "v1":
        return ORIGINAL_VISUAL_PREFILL_PROMPT_PATH
    if raw == "v2":
        return DEFAULT_VISUAL_PREFILL_PROMPT_PATH
    if raw == "v3":
        return V3_VISUAL_PREFILL_PROMPT_PATH
    if raw in {
        "original",
        "baseline",
        "default",
        "final",
        "yield_boundary",
        "yield_boundary_balanced",
    }:
        raise ValueError(
            f"Prompt alias '{raw}' is disabled. Use only 'v1', 'v2', or 'v3', "
            "or pass an explicit prompt file path for an archived reproduction."
        )
    path = Path(raw)
    if path.is_absolute():
        return path
    return _REPO_ROOT / path


def _output_template_for_prompt(template_path: Path) -> Dict[str, object]:
    output_template = dict(OUTPUT_TEMPLATE)
    if template_path.name in {
        "cardle_visual_prefill_prompt_v2.md",
        "cardle_visual_prefill_prompt_v3.md",
    }:
        output_template["ego_path_constraint_level"] = "clear"
    return output_template


def _load_human_review_calibration() -> str:
    """Load the human-review calibration prompt used by GPT API prefill."""

    try:
        return _load_prompt_template(_HUMAN_REVIEW_CALIBRATION_PATH)
    except FileNotFoundError:
        return (
            "No external human-review calibration file was found. Follow the built-in "
            "ego-path relevance rules in this prompt."
        )


def _load_prompt_template(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _build_structured_context(sample: Dict[str, object]) -> Dict[str, object]:
    """Build prompt context while filtering label-like or harmful metadata."""

    return {
        "sample_id": sample["sample_id"],
        "scene_name": sample["scene_name"],
        "split": sample.get("split", ""),
        "location": sample.get("location", ""),
        "structured_object_prior": {
            "object_summary": sample.get("object_summary", {}),
            "derived_features": _filter_derived_features(
                dict(sample.get("derived_features", {}) or {})
            ),
            "usage_policy": (
                "Auxiliary prior for object presence and vehicle_density only; "
                "traffic_light_state must be inferred from the images."
            ),
        },
        "schema": PREFILL_SCHEMA,
    }


def _filter_derived_features(derived_features: Dict[str, object]) -> Dict[str, object]:
    """Remove metadata that can overwrite visual traffic-signal judgement."""

    derived_features.pop("traffic_light_state", None)
    return derived_features
