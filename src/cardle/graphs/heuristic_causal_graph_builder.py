"""Heuristic causal graph construction for Experiment 01."""

from __future__ import annotations

from typing import Dict, List

from cardle.definitions.constants import CORE_CAUSAL_VARIABLES, DECISION_NODE, RISK_LEVELS
from cardle.definitions.schemas import (
    CausalGraphEdge,
    CausalGraphNode,
    CausalGraphRecord,
    NormalizedSample,
)
from cardle.interventions.counterfactual_rules import (
    build_contextual_factors,
    build_primary_factors,
    build_primary_factors_boundary_v2,
    infer_ego_path_constraint_level,
    suggest_action,
    suggest_action_boundary_v2,
)

from .base import BaseGraphBuilder
from .layered_schema import (
    ADVICE_LAYER,
    ADVICE_NODE_TYPE,
    COUNTERFACTUAL_LAYER,
    COUNTERFACTUAL_NODE_TYPE,
    EVIDENCE_LAYER,
    EVIDENCE_NODE_TYPE,
    INTERACTION_LAYER,
    INTERACTION_NODE_TYPE,
    REL_CONSTRAINS,
    REL_CONTEXTUALIZES,
    REL_INFERS,
    REL_INTERVENES_ON,
    REL_OBSERVES,
    REL_SUPPORTS_ADVICE,
    REL_VALIDATES_ADVICE,
    SCENE_VARIABLE_LAYER,
    SCENE_VARIABLE_NODE_TYPE,
)

PREFILL_ACTION_POLICY = "prefill"
GRAPH_ACTION_POLICIES = {"graph_derived", "graph_rule"}
BOUNDARY_ACTION_POLICIES = {"boundary_v2", "graph_boundary_v2"}


class HeuristicCausalGraphBuilder(BaseGraphBuilder):
    """Build a first-pass structured causal graph from normalized scene features.

    This builder is intentionally transparent and deterministic. The research
    goal is to externalize causal structure before any large frozen model is
    queried, so every heuristic used here is traceable and configurable.
    """

    def __init__(self, config: Dict[str, object]) -> None:
        self.config = config
        self.pedestrian_stop_distance_m = float(config.get("pedestrian_stop_distance_m", 15.0))
        self.obstacle_stop_distance_m = float(config.get("obstacle_stop_distance_m", 10.0))
        self.vehicle_medium_density_count = int(config.get("vehicle_medium_density_count", 4))
        self.vehicle_high_density_count = int(config.get("vehicle_high_density_count", 8))
        self.enable_layered_graph = bool(config.get("enable_layered_graph", False))
        self.action_policy = str(config.get("action_policy", PREFILL_ACTION_POLICY)).strip().lower()

    def build(
        self,
        sample: NormalizedSample,
        perception_prefill: Dict[str, object] | None = None,
    ) -> CausalGraphRecord:
        variable_state = self._build_variable_state(sample, perception_prefill)
        if self.enable_layered_graph:
            nodes = self._build_layered_nodes(variable_state)
            edges = self._build_layered_edges(variable_state)
        else:
            nodes = self._build_nodes(variable_state)
            edges = self._build_edges(variable_state)
        suggested_action = str(variable_state[DECISION_NODE])
        primary_factors = self._build_primary_factors(variable_state)
        contextual_factors = self._build_contextual_factors(variable_state)

        return CausalGraphRecord(
            sample_id=sample.sample_id,
            split=sample.split,
            scene_name=sample.scene_name,
            variable_state=variable_state,
            nodes=nodes,
            edges=edges,
            suggested_action=suggested_action,
            primary_factors=primary_factors,
            contextual_factors=contextual_factors,
            candidate_interventions=[],
        )

    def _build_variable_state(
        self,
        sample: NormalizedSample,
        perception_prefill: Dict[str, object] | None = None,
    ) -> Dict[str, object]:
        pedestrian_count = sample.object_summary.pedestrian_count
        vehicle_count = sample.object_summary.vehicle_count
        closest_pedestrian_distance = sample.derived_features.get("closest_pedestrian_distance_m")
        closest_barrier_distance = sample.derived_features.get("closest_barrier_distance_m")
        prefill_payload = dict((perception_prefill or {}).get("prefill", {}) or {})
        prefill_variables = dict(prefill_payload.get("gold_variables_prefill", {}) or {})
        prefill_primary_factors = [
            str(factor) for factor in prefill_payload.get("primary_factors_prefill", []) or []
        ]
        prefill_contextual_factors = [
            str(factor) for factor in prefill_payload.get("contextual_factors_prefill", []) or []
        ]
        prefill_suggested_action = str(prefill_payload.get("suggested_gold_action", "") or "")
        ego_path_constraint_level = str(
            prefill_payload.get("ego_path_constraint_level")
            or prefill_payload.get("action_boundary")
            or prefill_variables.get("ego_path_constraint_level", "")
            or prefill_variables.get("action_boundary", "")
            or ""
        )
        contextual_events = self._contextual_events_from_prefill(prefill_payload)

        pedestrian_presence = bool(
            prefill_variables.get(
                "pedestrian_presence",
                pedestrian_count > 0 and (
                    closest_pedestrian_distance is None
                    or closest_pedestrian_distance <= self.pedestrian_stop_distance_m
                ),
            )
        )
        pedestrian_crossing_status = str(
            prefill_variables.get("pedestrian_crossing_status", "unclear" if pedestrian_presence else "none")
        )
        vehicle_density = str(
            prefill_variables.get("vehicle_density", self._vehicle_density(vehicle_count))
        )
        traffic_light_state = str(
            prefill_variables.get(
                "traffic_light_state",
                sample.derived_features.get("traffic_light_state", "unknown"),
            )
        )
        traffic_sign_state = str(prefill_variables.get("traffic_sign_state", "none"))
        front_obstacle_presence = bool(
            prefill_variables.get(
                "front_obstacle_presence",
                sample.object_summary.barrier_count > 0 and (
                    closest_barrier_distance is None
                    or closest_barrier_distance <= self.obstacle_stop_distance_m
                ),
            )
        )
        adjacent_lane_blocked = bool(prefill_variables.get("adjacent_lane_blocked", False))
        two_wheeler_presence = bool(
            prefill_variables.get(
                "two_wheeler_presence",
                sample.derived_features.get("has_two_wheeler", False),
            )
        )

        structured_pedestrian_presence = pedestrian_count > 0 and (
            closest_pedestrian_distance is None
            or closest_pedestrian_distance <= self.pedestrian_stop_distance_m
        )
        perception_enabled = bool(prefill_payload)
        drivable_space_risk = self._drivable_space_risk(
            pedestrian_presence=pedestrian_presence and pedestrian_crossing_status == "crossing",
            front_obstacle_presence=front_obstacle_presence,
            vehicle_density=vehicle_density,
            two_wheeler_presence=two_wheeler_presence,
        )

        variable_state: Dict[str, object] = {
            "pedestrian_presence": pedestrian_presence,
            "pedestrian_crossing_status": pedestrian_crossing_status,
            "vehicle_density": vehicle_density,
            "traffic_light_state": traffic_light_state,
            "traffic_sign_state": traffic_sign_state,
            "front_obstacle_presence": front_obstacle_presence,
            "adjacent_lane_blocked": adjacent_lane_blocked,
            "scene_location": sample.location,
            "two_wheeler_presence": two_wheeler_presence,
            "drivable_space_risk": drivable_space_risk,
            "perception_prefill_enabled": perception_enabled,
            "perception_prefill_backend": str((perception_prefill or {}).get("backend", "")),
            "perception_prefill_model": str((perception_prefill or {}).get("model_name", "")),
            "perception_prefill_suggested_action": prefill_suggested_action,
            "perception_prefill_primary_factors": prefill_primary_factors,
            "perception_prefill_contextual_factors": prefill_contextual_factors,
            "ego_path_constraint_level": ego_path_constraint_level,
            "contextual_events": contextual_events,
            "structured_pedestrian_presence": structured_pedestrian_presence,
        }
        variable_state["ego_path_constraint_level"] = infer_ego_path_constraint_level(variable_state)
        variable_state[DECISION_NODE] = self._suggest_action(variable_state)
        if self.enable_layered_graph:
            variable_state["graph_schema"] = "layered_causal_graph_v1"
            variable_state["advice_target"] = variable_state[DECISION_NODE]
            variable_state["active_interaction_constraints"] = self._active_interaction_constraints(
                variable_state
            )
            variable_state["counterfactual_probe_targets"] = self._counterfactual_probe_targets(
                variable_state
            )
            variable_state["causal_propagation_trace"] = self._causal_propagation_trace(
                variable_state
            )
        return variable_state

    def _build_nodes(self, variable_state: Dict[str, object]) -> List[CausalGraphNode]:
        nodes: List[CausalGraphNode] = []
        for variable_name in CORE_CAUSAL_VARIABLES + (DECISION_NODE,):
            nodes.append(
                CausalGraphNode(
                    name=variable_name,
                    value=variable_state.get(variable_name),
                    provenance="heuristic_graph_builder",
                    notes=self._node_note(variable_name, variable_state.get(variable_name)),
                )
            )
        return nodes

    def _build_edges(self, variable_state: Dict[str, object]) -> List[CausalGraphEdge]:
        edges: List[CausalGraphEdge] = []
        primary_factors = set(self._build_primary_factors(variable_state))

        if "pedestrian_presence" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="pedestrian_presence",
                    target=DECISION_NODE,
                    relation="supports_stop",
                    rationale="Nearby pedestrians increase the need to stop.",
                )
            )
        if "pedestrian_crossing_status" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="pedestrian_crossing_status",
                    target=DECISION_NODE,
                    relation="supports_caution",
                    rationale="A crossing or waiting pedestrian is action-relevant to ego progress.",
                )
            )
        if "traffic_light_state" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="traffic_light_state",
                    target=DECISION_NODE,
                    relation="constrains_progress",
                    rationale="Traffic-light state directly constrains allowed motion.",
                )
            )
        if "traffic_sign_state" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="traffic_sign_state",
                    target=DECISION_NODE,
                    relation="constrains_progress",
                    rationale="An ego-controlling STOP sign directly constrains allowed motion.",
                )
            )
        if "adjacent_lane_blocked" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="adjacent_lane_blocked",
                    target=DECISION_NODE,
                    relation="supports_yield",
                    rationale="A blocked adjacent lane constrains maneuver options.",
                )
            )
        if "front_obstacle_presence" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="front_obstacle_presence",
                    target=DECISION_NODE,
                    relation="supports_caution",
                    rationale="A front-path obstacle should push the ego vehicle to yield or stop.",
                )
            )
        if "vehicle_density" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="vehicle_density",
                    target=DECISION_NODE,
                    relation="supports_yield",
                    rationale="Dense surrounding traffic adds negotiation pressure.",
                )
            )
        if "two_wheeler_presence" in primary_factors:
            edges.append(
                CausalGraphEdge(
                    source="two_wheeler_presence",
                    target=DECISION_NODE,
                    relation="supports_caution",
                    rationale="Two-wheeled road users should increase caution.",
                )
            )
        edges.append(
            CausalGraphEdge(
                source="scene_location",
                target=DECISION_NODE,
                relation="contextualizes_decision",
                rationale="The same scene factors may behave differently across map locations.",
            )
        )
        return edges

    def _build_layered_nodes(self, variable_state: Dict[str, object]) -> List[CausalGraphNode]:
        nodes: List[CausalGraphNode] = []
        evidence_nodes = self._evidence_nodes(variable_state)
        nodes.extend(evidence_nodes)

        for variable_name in CORE_CAUSAL_VARIABLES:
            nodes.append(
                CausalGraphNode(
                    name=variable_name,
                    value=variable_state.get(variable_name),
                    provenance="layered_causal_graph_builder",
                    notes=self._node_note(variable_name, variable_state.get(variable_name)),
                    layer=SCENE_VARIABLE_LAYER,
                    node_type=SCENE_VARIABLE_NODE_TYPE,
                )
            )

        for variable_name in (
            "pedestrian_crossing_status",
            "adjacent_lane_blocked",
        ):
            nodes.append(
                CausalGraphNode(
                    name=variable_name,
                    value=variable_state.get(variable_name),
                    provenance="layered_causal_graph_builder",
                    notes=self._node_note(variable_name, variable_state.get(variable_name)),
                    layer=SCENE_VARIABLE_LAYER,
                    node_type=SCENE_VARIABLE_NODE_TYPE,
                )
            )

        for event_name, event_value in variable_state.get("contextual_events", {}).items():
            nodes.append(
                CausalGraphNode(
                    name=f"context:{event_name}",
                    value=event_value,
                    provenance="layered_causal_graph_builder",
                    notes="Optional contextual event; excluded from core exp01 gold-variable metrics.",
                    layer=SCENE_VARIABLE_LAYER,
                    node_type="contextual_event",
                )
            )

        for constraint_name, constraint_value in self._interaction_constraints(variable_state).items():
            nodes.append(
                CausalGraphNode(
                    name=constraint_name,
                    value=constraint_value,
                    provenance="layered_causal_graph_builder",
                    notes=self._constraint_note(constraint_name, constraint_value),
                    layer=INTERACTION_LAYER,
                    node_type=INTERACTION_NODE_TYPE,
                )
            )

        nodes.append(
            CausalGraphNode(
                name=DECISION_NODE,
                value=variable_state.get(DECISION_NODE),
                provenance="layered_causal_graph_builder",
                notes="Final advice node derived after evidence, constraints, and counterfactual probes are available.",
                layer=ADVICE_LAYER,
                node_type=ADVICE_NODE_TYPE,
            )
        )
        for factor_name in self._counterfactual_probe_targets(variable_state):
            nodes.append(
                CausalGraphNode(
                    name=f"cf_probe:{factor_name}",
                    value=f"do({factor_name})",
                    provenance="layered_causal_graph_builder",
                    notes="Counterfactual probe target used by the intervention engine.",
                    layer=COUNTERFACTUAL_LAYER,
                    node_type=COUNTERFACTUAL_NODE_TYPE,
                )
            )
        return nodes

    def _build_layered_edges(self, variable_state: Dict[str, object]) -> List[CausalGraphEdge]:
        edges: List[CausalGraphEdge] = []

        for evidence_name, variable_name in self._evidence_to_variable_links(variable_state):
            edges.append(
                CausalGraphEdge(
                    source=evidence_name,
                    target=variable_name,
                    relation=REL_OBSERVES,
                    rationale="Front-triplet visual evidence grounds the scene variable.",
                    evidence={"layer_transition": f"{EVIDENCE_LAYER}->{SCENE_VARIABLE_LAYER}"},
                )
            )

        variable_to_constraints = {
            "traffic_light_state": ["right_of_way_constraint"],
            "traffic_sign_state": ["traffic_sign_constraint"],
            "pedestrian_crossing_status": ["crossing_conflict"],
            "front_obstacle_presence": ["front_blockage_constraint"],
            "adjacent_lane_blocked": ["maneuver_space_constraint"],
            "vehicle_density": ["traffic_pressure_constraint"],
            "scene_location": ["map_context_constraint"],
            "two_wheeler_presence": ["two_wheeler_caution_constraint"],
        }
        for event_name in variable_state.get("contextual_events", {}):
            variable_to_constraints[f"context:{event_name}"] = [f"context_constraint:{event_name}"]
        for variable_name, constraint_names in variable_to_constraints.items():
            for constraint_name in constraint_names:
                edges.append(
                    CausalGraphEdge(
                        source=variable_name,
                        target=constraint_name,
                        relation=REL_INFERS,
                        rationale="A scene variable is lifted into an interaction-level constraint.",
                        evidence={
                            "source_value": variable_state.get(variable_name),
                            "layer_transition": f"{SCENE_VARIABLE_LAYER}->{INTERACTION_LAYER}",
                        },
                    )
                )

        primary_factors = set(self._build_primary_factors(variable_state))
        active_constraints = set(self._active_interaction_constraints(variable_state))
        constraint_to_factor = {
            "right_of_way_constraint": "traffic_light_state",
            "traffic_sign_constraint": "traffic_sign_state",
            "crossing_conflict": "pedestrian_crossing_status",
            "front_blockage_constraint": "front_obstacle_presence",
            "maneuver_space_constraint": "adjacent_lane_blocked",
            "traffic_pressure_constraint": "vehicle_density",
            "two_wheeler_caution_constraint": "two_wheeler_presence",
        }
        interaction_constraints = self._interaction_constraints(variable_state)
        for constraint_name, constraint_value in interaction_constraints.items():
            is_context_constraint = (
                constraint_name == "map_context_constraint"
                or constraint_name.startswith("context_constraint:")
            )
            if (
                constraint_name not in active_constraints
                and constraint_to_factor.get(constraint_name) not in primary_factors
                and not is_context_constraint
            ):
                continue
            relation = REL_SUPPORTS_ADVICE
            if constraint_name in {
                "right_of_way_constraint",
                "crossing_conflict",
            }:
                relation = REL_CONSTRAINS
            if constraint_name == "traffic_sign_constraint" and constraint_value == "stop_required":
                relation = REL_CONSTRAINS
            if is_context_constraint:
                relation = REL_CONTEXTUALIZES
            edges.append(
                CausalGraphEdge(
                    source=constraint_name,
                    target=DECISION_NODE,
                    relation=relation,
                    rationale="Interaction constraints propagate into the final driving advice.",
                    evidence={
                        "advice_target": variable_state.get(DECISION_NODE),
                        "layer_transition": f"{INTERACTION_LAYER}->{ADVICE_LAYER}",
                    },
                )
            )

        for factor_name in self._counterfactual_probe_targets(variable_state):
            source_constraint = self._factor_to_constraint(factor_name)
            if source_constraint:
                edges.append(
                    CausalGraphEdge(
                        source=source_constraint,
                        target=f"cf_probe:{factor_name}",
                        relation=REL_INFERS,
                        rationale="An active interaction constraint selects a factor for counterfactual probing.",
                        evidence={"layer_transition": f"{INTERACTION_LAYER}->{COUNTERFACTUAL_LAYER}"},
                    )
                )
            edges.append(
                CausalGraphEdge(
                    source=f"cf_probe:{factor_name}",
                    target=factor_name,
                    relation=REL_INTERVENES_ON,
                    rationale="The counterfactual probe targets a primary causal factor.",
                    evidence={"layer_transition": f"{COUNTERFACTUAL_LAYER}->{SCENE_VARIABLE_LAYER}"},
                )
            )
            edges.append(
                CausalGraphEdge(
                    source=f"cf_probe:{factor_name}",
                    target=DECISION_NODE,
                    relation=REL_VALIDATES_ADVICE,
                    rationale=(
                        "The final advice is only considered causally grounded if changing this "
                        "probe target changes or preserves advice as expected."
                    ),
                    evidence={"layer_transition": f"{COUNTERFACTUAL_LAYER}->{ADVICE_LAYER}"},
                )
            )

        return edges

    def _evidence_nodes(self, variable_state: Dict[str, object]) -> List[CausalGraphNode]:
        evidence_specs = []
        if variable_state.get("perception_prefill_enabled"):
            if variable_state.get("traffic_light_state") not in {"", "none", "unknown"}:
                evidence_specs.append(
                    (
                        "evidence:traffic_light_signal",
                        self._traffic_light_evidence_claim(variable_state),
                        "Visual claim from the front-triplet cameras; L1 stores the normalized signal-state variable.",
                    )
                )
            if variable_state.get("traffic_sign_state") not in {"", "none", "unknown"}:
                evidence_specs.append(
                    (
                        "evidence:traffic_sign",
                        self._traffic_sign_evidence_claim(variable_state),
                        "Visual claim from the front-triplet cameras; L1 stores the normalized sign-state variable.",
                    )
                )
            if variable_state.get("pedestrian_presence"):
                evidence_specs.append(
                    (
                        "evidence:pedestrian_actor",
                        self._pedestrian_evidence_claim(variable_state),
                        "Visual claim from the front-triplet cameras; L1 stores presence and crossing-status variables.",
                    )
                )
            if variable_state.get("front_obstacle_presence"):
                evidence_specs.append(
                    (
                        "evidence:front_obstacle",
                        "front-path obstacle or blockage cue visible in front-triplet cameras",
                        "Visual claim from the front-triplet cameras; L1 stores the normalized obstacle-presence variable.",
                    )
                )
            evidence_specs.append(
                (
                    "evidence:front_triplet_density",
                    self._vehicle_density_evidence_claim(variable_state),
                    "Visual traffic-density claim from the front-triplet cameras; L1 stores the policy-normalized density variable.",
                )
            )
            if variable_state.get("adjacent_lane_blocked"):
                evidence_specs.append(
                    (
                        "evidence:adjacent_lane_context",
                        "neighboring-lane blockage cue visible in front-left or front-right camera",
                        "Visual claim from side-front cameras; L1 stores the normalized adjacent-lane variable.",
                    )
                )
        else:
            evidence_specs.append(
                (
                    "evidence:structured_scene_summary",
                    "nuScenes object statistics",
                    "Structured dataset counts provide the non-visual fallback evidence.",
                )
            )

        return [
            CausalGraphNode(
                name=name,
                value=value,
                provenance="perception_prefill" if variable_state.get("perception_prefill_enabled") else "dataset_adapter",
                notes=notes,
                layer=EVIDENCE_LAYER,
                node_type=EVIDENCE_NODE_TYPE,
            )
            for name, value, notes in evidence_specs
        ]

    @staticmethod
    def _traffic_light_evidence_claim(variable_state: Dict[str, object]) -> str:
        return (
            "traffic-light signal is visually present and appears "
            f"{variable_state.get('traffic_light_state')}"
        )

    @staticmethod
    def _traffic_sign_evidence_claim(variable_state: Dict[str, object]) -> str:
        return (
            "traffic sign is visually present and interpreted as "
            f"{variable_state.get('traffic_sign_state')}"
        )

    @staticmethod
    def _pedestrian_evidence_claim(variable_state: Dict[str, object]) -> str:
        crossing_status = str(variable_state.get("pedestrian_crossing_status", "unclear"))
        if crossing_status == "crossing":
            return "pedestrian-like actor visible with possible ego-path crossing cue"
        if crossing_status == "none":
            return "pedestrian-like actor visible without clear ego-path crossing cue"
        return "pedestrian-like actor visible but crossing relevance is unclear"

    @staticmethod
    def _vehicle_density_evidence_claim(variable_state: Dict[str, object]) -> str:
        return (
            "front-triplet cameras show a traffic-density cue interpreted as "
            f"{variable_state.get('vehicle_density')}"
        )

    @staticmethod
    def _evidence_to_variable_links(variable_state: Dict[str, object]) -> List[tuple[str, str]]:
        if not variable_state.get("perception_prefill_enabled"):
            return [
                ("evidence:structured_scene_summary", "pedestrian_presence"),
                ("evidence:structured_scene_summary", "vehicle_density"),
                ("evidence:structured_scene_summary", "front_obstacle_presence"),
            ]

        links = [("evidence:front_triplet_density", "vehicle_density")]
        if variable_state.get("traffic_light_state") not in {"", "none", "unknown"}:
            links.append(("evidence:traffic_light_signal", "traffic_light_state"))
        if variable_state.get("traffic_sign_state") not in {"", "none", "unknown"}:
            links.append(("evidence:traffic_sign", "traffic_sign_state"))
        if variable_state.get("pedestrian_presence"):
            links.append(("evidence:pedestrian_actor", "pedestrian_presence"))
            links.append(("evidence:pedestrian_actor", "pedestrian_crossing_status"))
        if variable_state.get("front_obstacle_presence"):
            links.append(("evidence:front_obstacle", "front_obstacle_presence"))
        if variable_state.get("adjacent_lane_blocked"):
            links.append(("evidence:adjacent_lane_context", "adjacent_lane_blocked"))
        return links

    @staticmethod
    def _interaction_constraints(variable_state: Dict[str, object]) -> Dict[str, object]:
        return {
            "right_of_way_constraint": (
                "active" if variable_state.get("traffic_light_state") in {"red", "yellow"} else "inactive"
            ),
            "traffic_sign_constraint": (
                HeuristicCausalGraphBuilder._traffic_sign_constraint_value(
                    str(variable_state.get("traffic_sign_state", "none"))
                )
            ),
            "crossing_conflict": (
                "active"
                if variable_state.get("pedestrian_crossing_status") in {"crossing", "waiting"}
                else "inactive"
            ),
            "front_blockage_constraint": (
                "active" if variable_state.get("front_obstacle_presence") else "inactive"
            ),
            "maneuver_space_constraint": (
                "active" if variable_state.get("adjacent_lane_blocked") else "inactive"
            ),
            "traffic_pressure_constraint": str(variable_state.get("vehicle_density", "unknown")),
            "two_wheeler_caution_constraint": (
                "active" if variable_state.get("two_wheeler_presence") else "inactive"
            ),
            "map_context_constraint": str(variable_state.get("scene_location", "")),
            **{
                f"context_constraint:{event_name}": event_value
                for event_name, event_value in variable_state.get("contextual_events", {}).items()
            },
        }

    def _active_interaction_constraints(self, variable_state: Dict[str, object]) -> List[str]:
        active: List[str] = []
        for constraint_name, value in self._interaction_constraints(variable_state).items():
            if value in {"active", "stop_required", "caution"} or (
                constraint_name == "traffic_pressure_constraint" and value == "high"
            ):
                active.append(constraint_name)
        return active

    def _counterfactual_probe_targets(self, variable_state: Dict[str, object]) -> List[str]:
        return [
            factor_name
            for factor_name in self._build_primary_factors(variable_state)
            if factor_name != "no_active_hazard"
        ]

    def _causal_propagation_trace(self, variable_state: Dict[str, object]) -> List[Dict[str, object]]:
        trace: List[Dict[str, object]] = []
        for evidence_name, variable_name in self._evidence_to_variable_links(variable_state):
            trace.append(
                {
                    "from_layer": EVIDENCE_LAYER,
                    "to_layer": SCENE_VARIABLE_LAYER,
                    "source": evidence_name,
                    "target": variable_name,
                    "value": variable_state.get(variable_name),
                }
            )
        for variable_name, constraint_name in (
            ("traffic_light_state", "right_of_way_constraint"),
            ("traffic_sign_state", "traffic_sign_constraint"),
            ("pedestrian_crossing_status", "crossing_conflict"),
            ("front_obstacle_presence", "front_blockage_constraint"),
            ("adjacent_lane_blocked", "maneuver_space_constraint"),
            ("vehicle_density", "traffic_pressure_constraint"),
        ):
            trace.append(
                {
                    "from_layer": SCENE_VARIABLE_LAYER,
                    "to_layer": INTERACTION_LAYER,
                    "source": variable_name,
                    "target": constraint_name,
                    "value": self._interaction_constraints(variable_state)[constraint_name],
                }
            )
        for factor_name in self._counterfactual_probe_targets(variable_state):
            source_constraint = self._factor_to_constraint(factor_name)
            if source_constraint:
                trace.append(
                    {
                        "from_layer": INTERACTION_LAYER,
                        "to_layer": COUNTERFACTUAL_LAYER,
                        "source": source_constraint,
                        "target": f"cf_probe:{factor_name}",
                        "value": f"do({factor_name})",
                    }
                )
            trace.append(
                {
                    "from_layer": COUNTERFACTUAL_LAYER,
                    "to_layer": ADVICE_LAYER,
                    "source": f"cf_probe:{factor_name}",
                    "target": DECISION_NODE,
                    "value": variable_state.get(DECISION_NODE),
                }
            )
        if not self._counterfactual_probe_targets(variable_state):
            trace.append(
                {
                    "from_layer": INTERACTION_LAYER,
                    "to_layer": ADVICE_LAYER,
                    "source": "no_active_hazard",
                    "target": DECISION_NODE,
                    "value": variable_state.get(DECISION_NODE),
                }
            )
        for constraint_name in self._active_interaction_constraints(variable_state):
            trace.append(
                {
                    "from_layer": INTERACTION_LAYER,
                    "to_layer": ADVICE_LAYER,
                    "source": constraint_name,
                    "target": DECISION_NODE,
                    "value": variable_state.get(DECISION_NODE),
                }
            )
        return trace

    @staticmethod
    def _factor_to_constraint(factor_name: str) -> str:
        return {
            "traffic_light_state": "right_of_way_constraint",
            "traffic_sign_state": "traffic_sign_constraint",
            "pedestrian_crossing_status": "crossing_conflict",
            "front_obstacle_presence": "front_blockage_constraint",
            "adjacent_lane_blocked": "maneuver_space_constraint",
            "vehicle_density": "traffic_pressure_constraint",
        }.get(factor_name, "")

    @staticmethod
    def _constraint_note(constraint_name: str, value: object) -> str:
        if constraint_name.startswith("context_constraint:"):
            return f"Optional contextual event propagated as planning context: {value}."
        if constraint_name == "right_of_way_constraint":
            return f"Traffic signal state creates a right-of-way constraint: {value}."
        if constraint_name == "traffic_sign_constraint":
            return f"Traffic sign state creates a legal-control constraint: {value}."
        if constraint_name == "crossing_conflict":
            return f"Pedestrian crossing status creates a path-conflict constraint: {value}."
        if constraint_name == "front_blockage_constraint":
            return f"Front obstacle state creates a blockage constraint: {value}."
        if constraint_name == "maneuver_space_constraint":
            return f"Adjacent-lane availability creates a maneuver-space constraint: {value}."
        if constraint_name == "traffic_pressure_constraint":
            return f"Vehicle density is propagated as traffic pressure: {value}."
        if constraint_name == "two_wheeler_caution_constraint":
            return f"Two-wheeler presence is propagated as caution context: {value}."
        return f"Map context propagated into advice as: {value}."

    @staticmethod
    def _traffic_sign_constraint_value(traffic_sign_state: str) -> str:
        if traffic_sign_state == "stop":
            return "stop_required"
        if traffic_sign_state in {"slow", "construction", "other"}:
            return "caution"
        return "inactive"

    @staticmethod
    def _contextual_events_from_prefill(prefill_payload: Dict[str, object]) -> Dict[str, object]:
        events = prefill_payload.get("contextual_events_prefill", {})
        if not isinstance(events, dict):
            return {}
        allowed_names = {
            "cross_traffic_presence",
            "cross_traffic_conflict",
            "parked_vehicle_presence",
            "parked_vehicle_emergence_risk",
            "occlusion_risk",
            "active_intersection_cross_flow",
        }
        return {
            str(name): value
            for name, value in events.items()
            if str(name) in allowed_names and value not in {False, "none", "", None}
        }

    @staticmethod
    def _build_primary_factors(variable_state: Dict[str, object]) -> List[str]:
        action_policy = str(
            variable_state.get("action_policy", PREFILL_ACTION_POLICY)
        ).strip().lower()
        if action_policy in BOUNDARY_ACTION_POLICIES:
            return build_primary_factors_boundary_v2(variable_state)
        if action_policy in GRAPH_ACTION_POLICIES:
            return build_primary_factors(variable_state)

        prefill_primary = [
            str(factor)
            for factor in variable_state.get("perception_prefill_primary_factors", []) or []
            if str(factor)
        ]
        if variable_state.get("perception_prefill_enabled") and prefill_primary:
            return prefill_primary
        return build_primary_factors(variable_state)

    @staticmethod
    def _build_contextual_factors(variable_state: Dict[str, object]) -> List[str]:
        contextual_factors = []
        if "scene_location" in variable_state:
            contextual_factors.append(f"scene_location:{variable_state['scene_location']}")
        contextual_factors.append(f"vehicle_density:{variable_state['vehicle_density']}")
        contextual_factors.append(f"drivable_space_risk:{variable_state['drivable_space_risk']}")
        if variable_state.get("pedestrian_presence") and (
            variable_state.get("pedestrian_crossing_status") != "crossing"
        ):
            contextual_factors.append("pedestrian_presence")
        if variable_state.get("two_wheeler_presence"):
            contextual_factors.append("two_wheeler_presence")
        if str(variable_state.get("traffic_sign_state", "none")) not in {"", "none"}:
            contextual_factors.append("traffic_sign_state")
        for factor in variable_state.get("perception_prefill_contextual_factors", []) or []:
            if str(factor):
                contextual_factors.append(str(factor))
        if variable_state.get("perception_prefill_enabled"):
            backend = str(variable_state.get("perception_prefill_backend", ""))
            contextual_factors.append(
                f"perception_prefill:{backend}" if backend else "perception_prefill"
            )
        return list(dict.fromkeys(contextual_factors))

    def _suggest_action(self, variable_state: Dict[str, object]) -> str:
        variable_state["action_policy"] = self.action_policy
        if self.action_policy in BOUNDARY_ACTION_POLICIES:
            return suggest_action_boundary_v2(variable_state, fallback_action="")
        if self.action_policy in GRAPH_ACTION_POLICIES:
            return suggest_action(variable_state)
        if self.action_policy != PREFILL_ACTION_POLICY:
            raise ValueError(f"Unknown action_policy={self.action_policy!r}")

        prefill_action = str(variable_state.get("perception_prefill_suggested_action", "") or "")
        if variable_state.get("perception_prefill_enabled") and prefill_action in {"go", "stop", "yield"}:
            return prefill_action
        return suggest_action(variable_state)

    def _vehicle_density(self, vehicle_count: int) -> str:
        if vehicle_count >= self.vehicle_high_density_count:
            return "high"
        if vehicle_count >= self.vehicle_medium_density_count:
            return "medium"
        return "low"

    @staticmethod
    def _drivable_space_risk(
        pedestrian_presence: bool,
        front_obstacle_presence: bool,
        vehicle_density: str,
        two_wheeler_presence: bool,
    ) -> str:
        if pedestrian_presence or front_obstacle_presence:
            return "high"
        if vehicle_density == "high" or two_wheeler_presence:
            return "medium"
        return RISK_LEVELS[0]

    @staticmethod
    def _node_note(variable_name: str, value: object) -> str:
        if variable_name == "scene_location":
            return "Map location is kept as context rather than a direct control variable."
        if variable_name == DECISION_NODE:
            return "Decision node derived from the current causal state."
        return f"Current inferred value: {value}"
