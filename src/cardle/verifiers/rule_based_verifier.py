"""A simple verifier for early causal-faithfulness checks."""

from __future__ import annotations

from typing import Dict

from cardle.definitions.schemas import CausalGraphRecord, ModelOutput, NormalizedSample, VerifierOutput

from .base import BaseVerifier


class RuleBasedCausalVerifier(BaseVerifier):
    """Verify basic alignment between graph state and generated explanation.

    This verifier is intentionally lightweight. The research plan treats it as a
    practical add-on rather than the primary contribution, so it should remain
    swappable and easy to replace later.
    """

    def __init__(self, config: Dict[str, object]) -> None:
        self.config = config

    def verify(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
        model_output: ModelOutput,
    ) -> VerifierOutput:
        generated_text = model_output.generated_text.lower()
        checks = {
            "mentions_action": graph_record.suggested_action in generated_text,
            "mentions_primary_factor": self._mentions_primary_factor(graph_record, generated_text),
            "mentions_counterfactual": self._mentions_counterfactual(
                graph_record, generated_text
            ),
        }
        score = sum(1.0 for passed in checks.values() if passed) / float(len(checks))

        return VerifierOutput(
            score=score,
            checks=checks,
            notes=f"scene={sample.scene_name}; prompt_style={model_output.metadata.get('prompt_style')}",
        )

    @staticmethod
    def _mentions_primary_factor(graph_record: CausalGraphRecord, generated_text: str) -> bool:
        if "no_active_hazard" in graph_record.primary_factors:
            return "clear" in generated_text or "hazard" in generated_text

        for factor in graph_record.primary_factors:
            if factor.lower() in generated_text:
                return True
            if factor == "pedestrian_count>0" and "pedestrian" in generated_text:
                return True
            if factor == "barrier_count>0" and "barrier" in generated_text:
                return True
            if factor == "traffic_actor_count_high" and "traffic" in generated_text:
                return True
        return False

    @staticmethod
    def _mentions_counterfactual(
        graph_record: CausalGraphRecord,
        generated_text: str,
    ) -> bool:
        if not graph_record.candidate_interventions:
            return True
        return "if " in generated_text or "counterfactual" in generated_text
