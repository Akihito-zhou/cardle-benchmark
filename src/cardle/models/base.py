"""Base interface for frozen explanation models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from cardle.definitions.schemas import CausalGraphRecord, ModelOutput, NormalizedSample


class BaseFrozenModel(ABC):
    """Wrap a frozen model behind a stable interface.

    The implementation may later call a local VLM, an API model, or a templated
    baseline, but experiments should not change when that backend changes.
    """

    @abstractmethod
    def generate(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
    ) -> ModelOutput:
        """Generate a factual/counterfactual explanation for one sample."""

