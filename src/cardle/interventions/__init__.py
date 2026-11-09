"""Intervention engine registry."""

from __future__ import annotations

from typing import Dict

from .base import BaseInterventionEngine
from .symbolic_rule_engine import SymbolicRuleInterventionEngine


def build_intervention_engine(config: Dict[str, object]) -> BaseInterventionEngine:
    """Construct a symbolic intervention engine from config."""

    engine_type = str(config.get("type", "symbolic_rule_engine")).strip().lower()
    if engine_type == "symbolic_rule_engine":
        return SymbolicRuleInterventionEngine(config=config)
    raise ValueError(f"Unsupported intervention engine type: {engine_type}")


__all__ = [
    "BaseInterventionEngine",
    "SymbolicRuleInterventionEngine",
    "build_intervention_engine",
]
