"""Graph builder registry."""

from __future__ import annotations

from typing import Dict

from .base import BaseGraphBuilder
from .heuristic_causal_graph_builder import HeuristicCausalGraphBuilder
from .null_graph_builder import NullGraphBuilder


def build_graph_builder(config: Dict[str, object]) -> BaseGraphBuilder:
    """Construct a graph builder from a config block."""

    builder_type = str(config.get("type", "heuristic_causal_graph")).strip().lower()
    if builder_type == "heuristic_causal_graph":
        return HeuristicCausalGraphBuilder(config=config)
    if builder_type == "null_graph":
        return NullGraphBuilder(config=config)
    raise ValueError(f"Unsupported graph builder type: {builder_type}")


__all__ = [
    "BaseGraphBuilder",
    "HeuristicCausalGraphBuilder",
    "NullGraphBuilder",
    "build_graph_builder",
]
