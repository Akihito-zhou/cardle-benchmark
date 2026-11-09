"""Base interfaces for dataset adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterator, List, Optional

from cardle.definitions.schemas import NormalizedSample


class BaseDatasetAdapter(ABC):
    """Dataset adapters normalize raw datasets into one shared sample schema.

    Every future dataset should implement this interface so experiments can stay
    unchanged while only the adapter swaps out.
    """

    @abstractmethod
    def iter_normalized_samples(
        self,
        scene_names_by_split: Dict[str, List[str]],
        samples_per_scene: int,
        max_scenes_per_split: Optional[int] = None,
    ) -> Iterator[NormalizedSample]:
        """Yield dataset-agnostic samples for the requested split/scene layout."""

