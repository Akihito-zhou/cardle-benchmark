"""CARDLE domain instance registry.

Each domain bundles its configurable slots in a ``DomainSpec``; the
domain-agnostic cores read from it. Driving is instance #1.
"""

from __future__ import annotations

from typing import Dict

from .clutrr import CLUTRR_SPEC
from .driving import DRIVING_SPEC
from .metaqa import METAQA_SPEC
from .proofwriter import PROOFWRITER_SPEC
from .spec import DomainSpec, KGMaskingSpec, MaskingSpec, RuleBaseMaskingSpec

_REGISTRY: Dict[str, DomainSpec] = {
    DRIVING_SPEC.name: DRIVING_SPEC,
    METAQA_SPEC.name: METAQA_SPEC,
    PROOFWRITER_SPEC.name: PROOFWRITER_SPEC,
    CLUTRR_SPEC.name: CLUTRR_SPEC,
}


def register_domain(spec: DomainSpec) -> None:
    """Register a domain instance so cores can look it up by name."""
    _REGISTRY[spec.name] = spec


def get_domain(name: str) -> DomainSpec:
    """Return the registered ``DomainSpec`` for ``name``."""
    try:
        return _REGISTRY[name]
    except KeyError as error:
        raise KeyError(
            f"Unknown domain '{name}'. Registered: {sorted(_REGISTRY)}"
        ) from error


__all__ = [
    "DomainSpec",
    "MaskingSpec",
    "KGMaskingSpec",
    "RuleBaseMaskingSpec",
    "DRIVING_SPEC",
    "METAQA_SPEC",
    "PROOFWRITER_SPEC",
    "CLUTRR_SPEC",
    "register_domain",
    "get_domain",
]
