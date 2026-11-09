"""Shared schema constants for visual-variable prefill."""

from cardle.definitions.constants import FRONT_CAMERA_CHANNELS, PREFILL_VARIABLE_KEYS

FRONT_TRIPLET = FRONT_CAMERA_CHANNELS

PREFILL_SCHEMA = {
    "scene_type": [
        "normal_driving",
        "traffic_light_interaction",
        "traffic_sign_interaction",
        "pedestrian_interaction",
        "frontal_obstacle_interaction",
        "adjacent_lane_interaction",
        "mixed_interaction",
    ],
    "suggested_gold_action": ["go", "stop", "yield"],
    "gold_variables_prefill": {
        "pedestrian_presence": "boolean",
        "pedestrian_crossing_status": ["none", "waiting", "crossing", "unclear"],
        "traffic_light_state": ["red", "yellow", "green", "none", "unknown"],
        "traffic_sign_state": ["none", "stop", "slow", "construction", "other", "unknown"],
        "front_obstacle_presence": "boolean",
        "adjacent_lane_blocked": "boolean",
        "vehicle_density": ["low", "medium", "high"],
        "two_wheeler_presence": "boolean",
    },
    "primary_factors_prefill": [
        "no_active_hazard",
        "pedestrian_presence",
        "pedestrian_crossing_status",
        "traffic_light_state",
        "traffic_sign_state",
        "front_obstacle_presence",
        "adjacent_lane_blocked",
        "vehicle_density",
    ],
    "contextual_events_prefill": {
        "cross_traffic_presence": "boolean",
        "cross_traffic_conflict": "boolean",
        "parked_vehicle_presence": "boolean",
        "parked_vehicle_emergence_risk": ["none", "low", "medium", "high"],
        "occlusion_risk": ["none", "low", "medium", "high"],
        "active_intersection_cross_flow": "boolean",
    },
}

OUTPUT_TEMPLATE = {
    "scene_type": "normal_driving",
    "suggested_gold_action": "go",
    "gold_variables_prefill": {
        "pedestrian_presence": False,
        "pedestrian_crossing_status": "none",
        "traffic_light_state": "none",
        "traffic_sign_state": "none",
        "front_obstacle_presence": False,
        "adjacent_lane_blocked": False,
        "vehicle_density": "low",
        "two_wheeler_presence": False,
    },
    "primary_factors_prefill": ["no_active_hazard"],
    "contextual_factors_prefill": ["scene_location"],
    "contextual_events_prefill": {
        "cross_traffic_presence": False,
        "cross_traffic_conflict": False,
        "parked_vehicle_presence": False,
        "parked_vehicle_emergence_risk": "none",
        "occlusion_risk": "none",
        "active_intersection_cross_flow": False,
    },
    "intervention_candidates_prefill": [
        {
            "variable_name": "traffic_light_state",
            "target_value": "green",
            "action_effect": "must_change",
            "expected_cf_action": "go",
            "reason": "Only include this object when the intervention is causally meaningful.",
        }
    ],
    "evidence": {
        channel: ["short visual evidence"] for channel in FRONT_TRIPLET
    },
    "confidence": {
        "scene_type": 0.0,
        "suggested_gold_action": 0.0,
        "traffic_light_state": 0.0,
        "traffic_sign_state": 0.0,
        "pedestrian_crossing_status": 0.0,
        "vehicle_density": 0.0,
    },
    "uncertainty_notes": ["short uncertainty note"],
}

__all__ = [
    "FRONT_TRIPLET",
    "OUTPUT_TEMPLATE",
    "PREFILL_SCHEMA",
    "PREFILL_VARIABLE_KEYS",
]
