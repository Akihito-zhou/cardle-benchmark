"""Base interface for symbolic intervention generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from cardle.definitions.schemas import CausalGraphRecord, InterventionSpec, NormalizedSample


class BaseInterventionEngine(ABC):
    """Generate explicit counterfactual interventions from a sample and its graph."""

    @abstractmethod
    def generate(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
    ) -> List[InterventionSpec]:
        """Return candidate interventions for one sample."""

