"""Graph ablation used for Experiment 01 A1."""

from __future__ import annotations

from typing import Dict, List

from cardle.definitions.schemas import CausalGraphRecord, NormalizedSample

from .base import BaseGraphBuilder


class NullGraphBuilder(BaseGraphBuilder):
    """Ablation builder that removes the explicit structured graph.

    The record still carries a direct action guess and coarse textual factors so
    downstream modules can run, but nodes and edges are intentionally omitted.
    """

    def __init__(self, config: Dict[str, object]) -> None:
        self.config = config
        self.vehicle_high_density_count = int(config.get("vehicle_high_density_count", 8))

    def build(
        self,
        sample: NormalizedSample,
        perception_prefill: Dict[str, object] | None = None,
    ) -> CausalGraphRecord:
        suggested_action = self._suggest_action(sample)
        primary_factors = self._primary_factors(sample, suggested_action)

        return CausalGraphRecord(
            sample_id=sample.sample_id,
            split=sample.split,
            scene_name=sample.scene_name,
            variable_state={},
            nodes=[],
            edges=[],
            suggested_action=suggested_action,
            primary_factors=primary_factors,
            contextual_factors=[f"scene_location:{sample.location}"],
            candidate_interventions=[],
        )

    def _suggest_action(self, sample: NormalizedSample) -> str:
        if sample.object_summary.pedestrian_count > 0:
            return "stop"
        if sample.object_summary.barrier_count > 0:
            return "stop"
        if sample.object_summary.bicycle_count > 0:
            return "yield"
        if sample.object_summary.vehicle_count >= self.vehicle_high_density_count:
            return "yield"
        return "go"

    @staticmethod
    def _primary_factors(sample: NormalizedSample, suggested_action: str) -> List[str]:
        if suggested_action == "stop" and sample.object_summary.pedestrian_count > 0:
            return ["pedestrian_count>0"]
        if suggested_action == "stop" and sample.object_summary.barrier_count > 0:
            return ["barrier_count>0"]
        if suggested_action == "yield":
            return ["traffic_actor_count_high"]
        return ["raw_scene_appears_clear"]
