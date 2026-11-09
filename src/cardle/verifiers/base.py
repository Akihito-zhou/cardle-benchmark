"""Base interface for causal verifiers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from cardle.definitions.schemas import CausalGraphRecord, ModelOutput, NormalizedSample, VerifierOutput


class BaseVerifier(ABC):
    """Check whether generated explanations stay aligned with the causal state."""

    @abstractmethod
    def verify(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
        model_output: ModelOutput,
    ) -> VerifierOutput:
        """Return a structured verifier output for one sample."""

