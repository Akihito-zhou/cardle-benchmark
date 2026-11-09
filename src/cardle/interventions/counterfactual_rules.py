"""Shared symbolic counterfactual rules for Exp02."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List

from cardle.definitions.constants import DECISION_NODE

HARD_ACTION_FACTORS = {
    "traffic_light_state",
    "traffic_sign_state",
    "pedestrian_crossing_status",
    "front_obstacle_presence",
    "adjacent_lane_blocked",
}

BOUNDARY_STOP_LEVELS = {"blocked", "mandatory_stop", "stop_required"}
BOUNDARY_YIELD_LEVELS = {"caution", "yield_caution", "negotiation"}
BOUNDARY_CLEAR_LEVELS = {"clear", "no_active_hazard"}


def apply_symbolic_intervention(
    variable_state: Dict[str, object],
    intervention: Dict[str, object],
) -> Dict[str, object]:
    """Apply a single symbolic intervention and recompute derived fields."""

    cf_state = deepcopy(variable_state)
    variable_name = str(intervention["variable_name"])
    cf_state[variable_name] = intervention.get("target_value")
    for key, value in dict(intervention.get("coupled_updates", {}) or {}).items():
        if key != DECISION_NODE:
            cf_state[str(key)] = value

    action_relevant_factors = set(
        str(item) for item in variable_state.get("primary_factors", []) or []
    )
    variable_name = str(intervention["variable_name"])
    if variable_name in HARD_ACTION_FACTORS:
        action_relevant_factors.add(variable_name)
    cf_state[DECISION_NODE] = suggest_action(
        cf_state,
        action_relevant_factors=action_relevant_factors,
    )
    cf_state["primary_factors"] = build_primary_factors(
        cf_state,
        action_relevant_factors=action_relevant_factors,
    )
    cf_state["contextual_factors"] = build_contextual_factors(cf_state)
    return cf_state


def suggest_action(
    variable_state: Dict[str, object],
    action_relevant_factors: set[str] | None = None,
) -> str:
    """Deterministic action rule shared by graph construction and Exp02."""

    if variable_is_action_relevant("traffic_light_state", action_relevant_factors) and variable_state.get("traffic_light_state") == "red":
        return "stop"
    if variable_is_action_relevant("traffic_light_state", action_relevant_factors) and variable_state.get("traffic_light_state") == "yellow":
        return "stop"
    if variable_is_action_relevant("traffic_sign_state", action_relevant_factors) and variable_state.get("traffic_sign_state") == "stop":
        return "stop"
    if variable_is_action_relevant("pedestrian_crossing_status", action_relevant_factors) and variable_state.get("pedestrian_crossing_status") == "crossing":
        return "stop"
    if variable_is_action_relevant("front_obstacle_presence", action_relevant_factors) and variable_state.get("front_obstacle_presence"):
        return "stop"
    if variable_is_action_relevant("adjacent_lane_blocked", action_relevant_factors) and variable_state.get("adjacent_lane_blocked"):
        return "yield"
    if (
        variable_state.get("vehicle_density") == "high"
        and (
            action_relevant_factors is None
            or "vehicle_density" in action_relevant_factors
        )
    ):
        return "yield"
    return "go"


def suggest_action_boundary_v2(
    variable_state: Dict[str, object],
    fallback_action: str = "go",
    action_relevant_factors: set[str] | None = None,
) -> str:
    """Boundary-aware graph action rule for go/yield/stop decisions.

    This rule separates full-stop requirements from caution/negotiation cases
    so front obstacles and crossing/waiting pedestrians are not automatically
    collapsed into `stop`.
    """

    constraint_level = infer_ego_path_constraint_level(variable_state)
    if constraint_level in BOUNDARY_STOP_LEVELS:
        return "stop"
    if constraint_level in BOUNDARY_YIELD_LEVELS:
        return "yield"
    if constraint_level in BOUNDARY_CLEAR_LEVELS:
        return "go"

    if fallback_action in {"go", "stop", "yield"}:
        return fallback_action
    return suggest_action(
        variable_state,
        action_relevant_factors=action_relevant_factors,
    )


def infer_ego_path_constraint_level(variable_state: Dict[str, object]) -> str:
    """Infer clear/caution/stop level from explicit boundary output or variables."""

    explicit = str(
        variable_state.get("ego_path_constraint_level")
        or variable_state.get("action_boundary")
        or ""
    ).strip().lower()
    if explicit in BOUNDARY_STOP_LEVELS | BOUNDARY_YIELD_LEVELS | BOUNDARY_CLEAR_LEVELS:
        return explicit

    traffic_light_state = str(variable_state.get("traffic_light_state", "none"))
    traffic_sign_state = str(variable_state.get("traffic_sign_state", "none"))
    crossing_status = str(variable_state.get("pedestrian_crossing_status", "none"))
    if traffic_light_state in {"red", "yellow"}:
        return "mandatory_stop"
    if traffic_sign_state == "stop":
        return "mandatory_stop"
    if crossing_status in {"waiting", "crossing", "unclear"}:
        return "caution"
    if bool(variable_state.get("front_obstacle_presence", False)):
        return "caution"
    if bool(variable_state.get("adjacent_lane_blocked", False)):
        return "caution"
    if traffic_sign_state in {"slow", "construction"}:
        return "caution"
    if str(variable_state.get("vehicle_density", "low")) == "high":
        return "caution"
    return "clear"


def build_primary_factors(
    variable_state: Dict[str, object],
    action_relevant_factors: set[str] | None = None,
) -> List[str]:
    """Return action-driving factors under the current symbolic rule set."""

    primary_factors: List[str] = []
    if variable_is_action_relevant("pedestrian_crossing_status", action_relevant_factors) and variable_state.get("pedestrian_crossing_status") == "crossing":
        primary_factors.append("pedestrian_crossing_status")
    if variable_is_action_relevant("traffic_light_state", action_relevant_factors) and variable_state.get("traffic_light_state") in {"red", "yellow"}:
        primary_factors.append("traffic_light_state")
    if variable_is_action_relevant("traffic_sign_state", action_relevant_factors) and variable_state.get("traffic_sign_state") == "stop":
        primary_factors.append("traffic_sign_state")
    if variable_is_action_relevant("front_obstacle_presence", action_relevant_factors) and variable_state.get("front_obstacle_presence"):
        primary_factors.append("front_obstacle_presence")
    if variable_is_action_relevant("adjacent_lane_blocked", action_relevant_factors) and variable_state.get("adjacent_lane_blocked"):
        primary_factors.append("adjacent_lane_blocked")
    if (
        variable_state.get("vehicle_density") == "high"
        and (
            action_relevant_factors is None
            or "vehicle_density" in action_relevant_factors
        )
    ):
        primary_factors.append("vehicle_density")
    if not primary_factors:
        primary_factors.append("no_active_hazard")
    return primary_factors


def build_primary_factors_boundary_v2(
    variable_state: Dict[str, object],
    action_relevant_factors: set[str] | None = None,
) -> List[str]:
    """Return primary factors under the opt-in boundary-v2 action semantics."""

    primary_factors: List[str] = []
    if variable_is_action_relevant("traffic_light_state", action_relevant_factors) and variable_state.get("traffic_light_state") in {"red", "yellow"}:
        primary_factors.append("traffic_light_state")
    if variable_is_action_relevant("traffic_sign_state", action_relevant_factors) and variable_state.get("traffic_sign_state") in {"stop", "slow", "construction"}:
        primary_factors.append("traffic_sign_state")
    if variable_is_action_relevant("pedestrian_crossing_status", action_relevant_factors) and variable_state.get("pedestrian_crossing_status") in {"waiting", "crossing", "unclear"}:
        primary_factors.append("pedestrian_crossing_status")
        if variable_state.get("pedestrian_presence"):
            primary_factors.insert(0, "pedestrian_presence")
    if variable_is_action_relevant("front_obstacle_presence", action_relevant_factors) and variable_state.get("front_obstacle_presence"):
        primary_factors.append("front_obstacle_presence")
    if variable_is_action_relevant("adjacent_lane_blocked", action_relevant_factors) and variable_state.get("adjacent_lane_blocked"):
        primary_factors.append("adjacent_lane_blocked")
    if (
        variable_state.get("vehicle_density") == "high"
        and (
            action_relevant_factors is None
            or "vehicle_density" in action_relevant_factors
        )
    ):
        primary_factors.append("vehicle_density")
    if not primary_factors:
        primary_factors.append("no_active_hazard")
    return list(dict.fromkeys(primary_factors))


def variable_is_action_relevant(
    variable_name: str,
    action_relevant_factors: set[str] | None,
) -> bool:
    return action_relevant_factors is None or variable_name in action_relevant_factors


def build_contextual_factors(variable_state: Dict[str, object]) -> List[str]:
    """Return non-primary factors that should be preserved in Exp02."""

    contextual_factors = []
    if "scene_location" in variable_state:
        contextual_factors.append("scene_location")
    if "vehicle_density" in variable_state:
        contextual_factors.append("vehicle_density")
    if variable_state.get("pedestrian_presence") and (
        variable_state.get("pedestrian_crossing_status") != "crossing"
    ):
        contextual_factors.append("pedestrian_presence")
    if variable_state.get("two_wheeler_presence"):
        contextual_factors.append("two_wheeler_presence")
    return contextual_factors


def observed_effect_class(factual_action: str, cf_action: str) -> str:
    """Classify whether an intervention changed the predicted action."""

    return "must_change" if factual_action != cf_action else "must_keep"


def normalize_expected_effect(value: object) -> str:
    """Normalize gold annotation effect names to Exp02 effect names."""

    effect = str(value or "").strip()
    if effect in {"must_change", "invalid"}:
        return effect
    if effect in {"no_change", "must_keep"}:
        return "must_keep"
    return "unknown"
