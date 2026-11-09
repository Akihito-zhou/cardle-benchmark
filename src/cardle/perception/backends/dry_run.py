"""Dry-run visual-prefill backend."""

from __future__ import annotations

import json
from typing import Dict

from cardle.perception.schema import FRONT_TRIPLET


class DryRunPrefillBackend:
    """Backend that verifies IO and emits a schema-shaped placeholder."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def generate(self, sample: Dict[str, object], prompt: str) -> Dict[str, object]:
        prefill = {
            "scene_type": "normal_driving",
            "suggested_gold_action": "go",
            "gold_variables_prefill": {
                "pedestrian_presence": False,
                "pedestrian_crossing_status": "unclear",
                "traffic_light_state": "unknown",
                "traffic_sign_state": "none",
                "front_obstacle_presence": False,
                "adjacent_lane_blocked": False,
                "vehicle_density": "low",
                "two_wheeler_presence": False,
            },
            "primary_factors_prefill": ["no_active_hazard"],
            "contextual_factors_prefill": ["scene_location"],
            "intervention_candidates_prefill": [],
            "evidence": {channel: [] for channel in FRONT_TRIPLET},
            "confidence": {},
            "uncertainty_notes": [
                "dry_run backend; no model inference was performed"
            ],
        }
        return {"raw_output": json.dumps(prefill, ensure_ascii=False), "parsed_prefill": prefill}
