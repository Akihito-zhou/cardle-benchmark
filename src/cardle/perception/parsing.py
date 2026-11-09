"""Parsing helpers for model-produced prefill text."""

from __future__ import annotations

import json
import re
from typing import Dict


def parse_json_object(text: str) -> tuple[Dict[str, object], str]:
    """Parse the first JSON object from model text."""

    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, ""
        return {}, "Top-level JSON value is not an object."
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if not match:
            return {}, "No JSON object found in model output."
        extracted = match.group(0)
        try:
            parsed = json.loads(extracted)
            if isinstance(parsed, dict):
                return parsed, ""
            return {}, "Extracted JSON value is not an object."
        except json.JSONDecodeError as exc:
            repaired = _repair_common_vlm_json_errors(extracted)
            if repaired != extracted:
                try:
                    parsed = json.loads(repaired)
                    if isinstance(parsed, dict):
                        return parsed, ""
                    return {}, "Repaired JSON value is not an object."
                except json.JSONDecodeError:
                    pass
            return {}, str(exc)


def _repair_common_vlm_json_errors(text: str) -> str:
    """Repair narrow JSON syntax slips seen in VLM prefill outputs."""

    repaired = text
    # Some VLM outputs omit commas between top-level sections.
    repaired = re.sub(
        r'(\]|\})\s*\n\s*('
        r'"confidence"|'
        r'"uncertainty_notes"|'
        r'"contextual_events_prefill"|'
        r'"evidence"'
        r")",
        r"\1,\n  \2",
        repaired,
    )
    # InternVL3.5-8B sometimes closes the final evidence camera array with "}"
    # instead of "]", yielding: "CAM_FRONT_RIGHT": [ ... \n    }\n  },\n  "confidence".
    repaired = re.sub(
        r"\n\s*\}\s*\n\s*\},\s*\n\s*\"confidence\"",
        '\n    ]\n  },\n  "confidence"',
        repaired,
    )
    return repaired
