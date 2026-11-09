"""Experiment runner registry with lazy imports."""

from .base import BaseExperimentRunner

__all__ = [
    "BaseExperimentRunner",
    "Exp01GraphConstructionRunner",
    "Exp02CounterfactualInterventionRunner",
    "Exp03AdviceGenerationRunner",
]


def __getattr__(name: str):
    if name == "Exp01GraphConstructionRunner":
        from .exp01_graph_construction import Exp01GraphConstructionRunner

        return Exp01GraphConstructionRunner
    if name == "Exp02CounterfactualInterventionRunner":
        from .exp02_counterfactual_intervention import Exp02CounterfactualInterventionRunner

        return Exp02CounterfactualInterventionRunner
    if name == "Exp03AdviceGenerationRunner":
        from .exp03_advice_generation import Exp03AdviceGenerationRunner

        return Exp03AdviceGenerationRunner
    raise AttributeError(name)
