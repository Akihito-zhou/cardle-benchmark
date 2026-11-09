"""Typed schemas used as the stable interface between modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class DatasetObjectSummary:
    """Compact object statistics emitted by dataset adapters."""

    category_counts: Dict[str, int]
    pedestrian_count: int
    vehicle_count: int
    bicycle_count: int
    barrier_count: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class NormalizedSample:
    """Dataset-agnostic sample representation."""

    sample_id: str
    dataset_name: str
    dataset_version: str
    split: str
    scene_name: str
    sample_token: str
    timestamp: int
    location: str
    sensor_paths: Dict[str, str]
    object_summary: DatasetObjectSummary
    derived_features: Dict[str, object] = field(default_factory=dict)
    raw_record_refs: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["object_summary"] = self.object_summary.to_dict()
        return payload


@dataclass
class CausalGraphNode:
    """Single node in the structured causal graph/state."""

    name: str
    value: object
    provenance: str
    notes: str = ""
    layer: str = ""
    node_type: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class CausalGraphEdge:
    """Interpretable edge between causal variables."""

    source: str
    target: str
    relation: str
    rationale: str
    evidence: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class InterventionSpec:
    """Explicit symbolic intervention generated from the causal graph."""

    variable_name: str
    target_value: object
    reason: str
    legality_rule: str
    coupled_updates: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class CausalGraphRecord:
    """Graph record saved by the first experiment."""

    sample_id: str
    split: str
    scene_name: str
    variable_state: Dict[str, object]
    nodes: List[CausalGraphNode]
    edges: List[CausalGraphEdge]
    suggested_action: str
    primary_factors: List[str]
    contextual_factors: List[str]
    candidate_interventions: List[InterventionSpec]

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "split": self.split,
            "scene_name": self.scene_name,
            "variable_state": dict(self.variable_state),
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "suggested_action": self.suggested_action,
            "primary_factors": list(self.primary_factors),
            "contextual_factors": list(self.contextual_factors),
            "candidate_interventions": [
                intervention.to_dict() for intervention in self.candidate_interventions
            ],
        }


@dataclass
class ModelOutput:
    """Frozen-model output stored independently from graph logic."""

    prompt: str
    generated_text: str
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class VerifierOutput:
    """Verifier result emitted after graph-aware generation."""

    score: float
    checks: Dict[str, object]
    notes: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
