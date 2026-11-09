"""Deterministic frozen-model placeholder used for early experiments."""

from __future__ import annotations

from typing import Dict, List

from cardle.definitions.schemas import (
    CausalGraphRecord,
    InterventionSpec,
    ModelOutput,
    NormalizedSample,
)

from .base import BaseFrozenModel


class TemplateFrozenExplanationModel(BaseFrozenModel):
    """A transparent placeholder for the future frozen VLM/API backend.

    This module exists to keep the model transport decoupled from prompt
    construction and experiment orchestration. The current implementation is
    deterministic so Experiment 01 can run locally without any external service.
    """

    def __init__(self, config: Dict[str, object]) -> None:
        self.config = config
        self.prompt_style = str(config.get("prompt_style", "factor_first")).strip().lower()
        self.include_counterfactual = bool(config.get("include_counterfactual", True))
        self.backend_name = str(config.get("backend_name", "template-local"))

    def generate(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
    ) -> ModelOutput:
        if self.prompt_style == "direct":
            prompt = self._build_direct_prompt(sample, graph_record)
            generated_text = self._build_direct_text(sample, graph_record)
        else:
            prompt = self._build_factor_first_prompt(sample, graph_record)
            generated_text = self._build_factor_first_text(graph_record)

        return ModelOutput(
            prompt=prompt,
            generated_text=generated_text,
            metadata={
                "backend": self.backend_name,
                "prompt_style": self.prompt_style,
                "counterfactual_enabled": self.include_counterfactual,
            },
        )

    def _build_factor_first_prompt(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
    ) -> str:
        lines = [
            "You are a frozen driving explanation model.",
            f"Scene sample: {sample.sample_id}",
            f"Recommended action: {graph_record.suggested_action}",
            "Primary causal factors: " + ", ".join(graph_record.primary_factors),
            "Contextual factors: " + ", ".join(graph_record.contextual_factors),
        ]
        if graph_record.variable_state:
            lines.append("Structured state:")
            for key, value in graph_record.variable_state.items():
                lines.append(f"- {key}: {value}")
        if self.include_counterfactual and graph_record.candidate_interventions:
            lines.append("Counterfactual interventions:")
            lines.extend(self._format_interventions(graph_record.candidate_interventions))
        return "\n".join(lines)

    def _build_direct_prompt(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
    ) -> str:
        lines = [
            "You are a frozen driving explanation model.",
            f"Scene sample: {sample.sample_id}",
            f"Pedestrians: {sample.object_summary.pedestrian_count}",
            f"Vehicles: {sample.object_summary.vehicle_count}",
            f"Bicycles or motorcycles: {sample.object_summary.bicycle_count}",
            f"Barriers: {sample.object_summary.barrier_count}",
            f"Recommended action: {graph_record.suggested_action}",
        ]
        if self.include_counterfactual and graph_record.candidate_interventions:
            lines.append("Counterfactual interventions:")
            lines.extend(self._format_interventions(graph_record.candidate_interventions))
        return "\n".join(lines)

    def _build_factor_first_text(self, graph_record: CausalGraphRecord) -> str:
        primary_clause = ", ".join(graph_record.primary_factors)
        text = (
            f"The ego vehicle should {graph_record.suggested_action} because the graph indicates "
            f"{primary_clause}. Context includes {', '.join(graph_record.contextual_factors)}."
        )
        if self.include_counterfactual and graph_record.candidate_interventions:
            first_intervention = graph_record.candidate_interventions[0]
            text += (
                f" Counterfactually, if {first_intervention.variable_name} were "
                f"{first_intervention.target_value}, the decision could shift toward "
                f"{first_intervention.coupled_updates.get('ego_action', 'a different action')}."
            )
        return text

    def _build_direct_text(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
    ) -> str:
        text = (
            f"The ego vehicle should {graph_record.suggested_action} based on the raw scene summary: "
            f"{sample.object_summary.pedestrian_count} pedestrians, "
            f"{sample.object_summary.vehicle_count} vehicles, "
            f"{sample.object_summary.bicycle_count} bicycles or motorcycles, and "
            f"{sample.object_summary.barrier_count} barriers."
        )
        if self.include_counterfactual and graph_record.candidate_interventions:
            first_intervention = graph_record.candidate_interventions[0]
            text += (
                f" If {first_intervention.variable_name} changed to "
                f"{first_intervention.target_value}, the action might change as well."
            )
        return text

    @staticmethod
    def _format_interventions(interventions: List[InterventionSpec]) -> List[str]:
        return [
            (
                f"- set {intervention.variable_name} -> {intervention.target_value}; "
                f"reason={intervention.reason}; legality={intervention.legality_rule}"
            )
            for intervention in interventions
        ]
