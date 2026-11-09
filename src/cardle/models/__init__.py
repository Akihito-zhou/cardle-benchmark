"""Frozen model registry."""

from __future__ import annotations

from typing import Dict

from .base import BaseFrozenModel
from .template_frozen_model import TemplateFrozenExplanationModel


def build_frozen_model(config: Dict[str, object]) -> BaseFrozenModel:
    """Construct a frozen-model wrapper from config."""

    model_type = str(config.get("type", "template_frozen_explanation_model")).strip().lower()
    if model_type == "template_frozen_explanation_model":
        return TemplateFrozenExplanationModel(config=config)
    raise ValueError(f"Unsupported frozen model type: {model_type}")


__all__ = [
    "BaseFrozenModel",
    "TemplateFrozenExplanationModel",
    "build_frozen_model",
]
