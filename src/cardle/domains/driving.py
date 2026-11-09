"""Driving domain instance (#1) for CARDLE.

Single source of truth for the driving masking vocabulary and the driving
intervention policy. The interventions are not a hand-authored answer table:
they are derived by the domain-agnostic ``negation_rules_from_policy`` operator
from a declarative *cause-node negation policy* (each entry names a cause node
and its non-constraining value). The counterfactual item is therefore determined
automatically from the cause node; the only domain input is the node's value
vocabulary. The benchmark's deterministic oracle (``apply_symbolic_intervention``
-> ``suggest_action``) recomputes the actual answer, so no per-question answer is
hand-set here.

Values are transcribed from the original constants and must stay byte-for-byte
equivalent (guarded by the masking + intervention regression gates).
"""

from __future__ import annotations

from cardle.definitions.constants import DECISION_NODE

from .spec import DomainSpec, MaskingSpec, negation_rules_from_policy

_VAR_ORDER = [
    "traffic_light_state",
    "traffic_sign_state",
    "pedestrian_crossing_status",
    "front_obstacle_presence",
    "adjacent_lane_blocked",
    "pedestrian_presence",
    "two_wheeler_presence",
    "vehicle_density",
    "scene_location",
]

_BOOL_VARIABLES = frozenset(
    {
        "front_obstacle_presence",
        "adjacent_lane_blocked",
        "pedestrian_presence",
        "two_wheeler_presence",
    }
)

_VALUE_DOMAINS = {
    "traffic_light_state": ["red", "yellow", "green", "none", "other"],
    "traffic_sign_state": ["stop", "slow", "construction", "none", "other"],
    "pedestrian_crossing_status": ["crossing", "waiting", "unclear", "none"],
    "vehicle_density": ["low", "medium", "high"],
    "scene_location": [],
}

# Words that must never appear in a masked prompt (variable names first, then
# categorical values, action labels, and driving vocabulary). Order preserved
# from the original FORBIDDEN_WORDS literal.
_FORBIDDEN_EXTRA = [
    # categorical values
    "red",
    "yellow",
    "green",
    "crossing",
    "waiting",
    "unclear",
    "slow",
    "construction",
    "low",
    "medium",
    "high",
    "none",
    "other",
    # action labels
    "go",
    "stop",
    "yield",
    # driving vocabulary
    "pedestrian",
    "pedestrians",
    "traffic",
    "obstacle",
    "lane",
    "vehicle",
    "wheeler",
    "scene",
    "location",
    "driving",
    "road",
    "hazard",
    "singapore",
    "boston",
]

DRIVING_MASKING = MaskingSpec(
    var_order=list(_VAR_ORDER),
    bool_variables=_BOOL_VARIABLES,
    value_domains={k: list(v) for k, v in _VALUE_DOMAINS.items()},
    actions=["go", "stop", "yield"],
    masked_actions=["act_1", "act_2", "act_3"],
    neutral_factor_map={"no_active_hazard": "no_active_constraint"},
    role_map={"root_scene_factor": "root_factor"},
    forbidden_words=list(_VAR_ORDER) + _FORBIDDEN_EXTRA,
    decision_node=DECISION_NODE,
    n_rules=6,
)

# Declarative cause-node negation policy: for each cause node, the value that
# makes it non-constraining. Order is significant (matches the intervention
# sequence; the two pedestrian rules form one exclusive group).
DRIVING_NEGATION_POLICY = [
    {
        "factor": "pedestrian_crossing_status",
        "non_constraining_value": "none",
        "reason": "Remove the ego-path pedestrian crossing/waiting state to test action sensitivity.",
        "legality": "Pedestrian-state removal is only a benchmark counterfactual and must not imply unsafe real-world behavior.",
        "group": "pedestrian",
    },
    {
        "factor": "pedestrian_presence",
        "non_constraining_value": False,
        "reason": "Remove the nearby pedestrian to test whether the stop decision is causally grounded.",
        "legality": "Pedestrian removal is only a benchmark counterfactual and must not imply unsafe real-world behavior.",
        "group": "pedestrian",
    },
    {
        "factor": "front_obstacle_presence",
        "non_constraining_value": False,
        "reason": "Remove the blocking obstacle to test action sensitivity.",
        "legality": "Obstacle removal must preserve the rest of the scene semantics.",
    },
    {
        "factor": "adjacent_lane_blocked",
        "non_constraining_value": False,
        "reason": "Open the adjacent lane to test whether maneuver-space constraint drives the advice.",
        "legality": "Lane-availability interventions must preserve road topology.",
    },
    {
        "factor": "vehicle_density",
        "active_values": ["medium", "high"],
        "default_state": "",
        "non_constraining_value": "low",
        "reason": "Reduce surrounding traffic to test whether yield behavior is density-driven.",
        "legality": "Traffic-density changes must keep the same road topology and scenario type.",
    },
    {
        "factor": "traffic_light_state",
        "active_values": ["red", "yellow"],
        "default_state": "unknown",
        "non_constraining_value": "green",
        "reason": "Flip the traffic light to test whether the explanation tracks signal-state changes.",
        "legality": "Signal-state changes must stay within a traffic-control intervention family.",
    },
    {
        "factor": "traffic_sign_state",
        "active_values": ["stop"],
        "default_state": "none",
        "non_constraining_value": "none",
        "reason": "Remove the ego-controlling STOP sign to test whether the advice tracks sign-state changes.",
        "legality": "Traffic-sign interventions must stay within a traffic-control intervention family.",
    },
]

DRIVING_INTERVENTION_RULES = negation_rules_from_policy(
    DRIVING_NEGATION_POLICY, DECISION_NODE, released_action="go"
)

# Fallback is not a negation: when no active cause fires, inject a constraint
# (denser traffic) as a stress test, with the released decision set to yield.
DRIVING_INTERVENTION_FALLBACK = {
    "variable_name": "vehicle_density",
    "target_value": "high",
    "reason": "Inject denser traffic as a fallback stress test for counterfactual sensitivity.",
    "legality_rule": "Added traffic must remain in-distribution for the benchmark split.",
    "coupled_updates": {DECISION_NODE: "yield"},
}

DRIVING_SPEC = DomainSpec(
    name="driving",
    decision_node=DECISION_NODE,
    actions=["go", "stop", "yield"],
    masking=DRIVING_MASKING,
    intervention_rules=DRIVING_INTERVENTION_RULES,
    intervention_fallback=DRIVING_INTERVENTION_FALLBACK,
    exclude_factor="no_active_hazard",
)
