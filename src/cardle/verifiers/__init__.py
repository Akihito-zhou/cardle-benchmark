"""Verifier registry."""

from __future__ import annotations

from typing import Dict

from .base import BaseVerifier
from .rule_based_verifier import RuleBasedCausalVerifier


def build_verifier(config: Dict[str, object]) -> BaseVerifier:
    """Construct a verifier from a config block."""

    verifier_type = str(config.get("type", "rule_based_verifier")).strip().lower()
    if verifier_type == "rule_based_verifier":
        return RuleBasedCausalVerifier(config=config)
    raise ValueError(f"Unsupported verifier type: {verifier_type}")


__all__ = ["BaseVerifier", "RuleBasedCausalVerifier", "build_verifier"]
