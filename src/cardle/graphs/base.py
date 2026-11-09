"""Base interface for causal graph builders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from cardle.definitions.schemas import CausalGraphRecord, NormalizedSample


class BaseGraphBuilder(ABC):
    """Transform normalized samples into causal states or graph records."""

    @abstractmethod
    def build(
        self,
        sample: NormalizedSample,
        perception_prefill: Dict[str, object] | None = None,
    ) -> CausalGraphRecord:
        """Build a graph-like record from one normalized sample."""
