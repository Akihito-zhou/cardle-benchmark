"""Domain instance specifications for CARDLE.

A ``DomainSpec`` bundles every domain-specific *slot* (the configurable parts of
the protocol, per the portability design) so that the domain-agnostic cores
(intervention engine, masking primitives, floor diagnostic, ...) read their
configuration from one coherent place instead of scattered module constants.

Driving is instance #1 (``cardle.domains.driving.DRIVING_SPEC``); a second domain
(e.g. KG-QA) registers its own spec and reuses the same cores. This is the code
realization of the "instance specification vs. domain-agnostic core" separation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union


@dataclass
class MaskingSpec:
    """Data-only masking vocabulary for one domain (the masking *slot*).

    Drives the domain-agnostic masking primitives (per-record token maps and the
    atomic field maskers). It deliberately holds *vocabulary*, not task layout:
    prompt templates and rule-world rendering are domain Layer-2 and stay with
    the per-domain builder.
    """

    var_order: List[str]
    bool_variables: frozenset
    value_domains: Dict[str, List[str]]
    actions: List[str]
    masked_actions: List[str]
    neutral_factor_map: Dict[str, str]
    role_map: Dict[str, str]
    forbidden_words: List[str]
    decision_node: str
    n_rules: int  # size of the per-record rule_order permutation (driving rule-world = 6)


def negation_rules_from_policy(
    policy: List[Dict[str, object]],
    decision_node: str,
    released_action: str = "go",
) -> List[Dict[str, object]]:
    """Build an intervention rule table from a declarative cause-node policy.

    Domain-agnostic operator. Each policy entry names a cause node and its
    *non-constraining* value; the counterfactual is "set the active cause node to
    its non-constraining value", i.e. negate the cause. The released decision is
    applied uniformly as ``coupled_updates`` (provenance only — the benchmark's
    deterministic oracle recomputes the actual answer), so the per-question answer
    is never hand-authored here. The domain supplies only the node's value
    vocabulary (which value is non-constraining), not per-question knowledge.

    Entry keys: ``factor`` (required), ``non_constraining_value`` (required),
    ``reason``, ``legality``, ``active_values`` (-> ``trigger_state_in``),
    ``default_state``, ``group``.
    """
    rules: List[Dict[str, object]] = []
    for entry in policy:
        rule: Dict[str, object] = {
            "variable_name": entry["factor"],
            "target_value": entry["non_constraining_value"],
            "reason": entry.get("reason", ""),
            "legality_rule": entry.get("legality", ""),
            "coupled_updates": {decision_node: released_action},
        }
        if "active_values" in entry:
            rule["trigger_state_in"] = entry["active_values"]
        if "default_state" in entry:
            rule["default_state"] = entry["default_state"]
        if "group" in entry:
            rule["group"] = entry["group"]
        rules.append(rule)
    return rules


@dataclass
class KGMaskingSpec:
    """Data-only masking vocabulary for a knowledge-graph domain.

    KG records mask two namespaces — entities and relations — to abstract tokens
    via the shared token-assignment kernel. Unlike :class:`MaskingSpec`, the
    entity vocabulary is per-record (subgraph nodes), so only the closed relation
    vocabulary is static. Entity-level leak checking is per-record in the builder.
    """

    relation_names: List[str]
    entity_prefix: str = "e"
    relation_prefix: str = "r"
    decision_field: str = "answer_entity"


@dataclass
class RuleBaseMaskingSpec:
    """Data-only masking vocabulary for a logical rule-base domain (ProofWriter).

    A rule-base record masks three namespaces — individuals (entities), relations,
    and attributes — to abstract tokens via the shared token-assignment kernel.
    Like :class:`KGMaskingSpec` the vocabulary is per-record (the theory's own
    symbols), so only the prefixes are static. Free variables in rules
    (``someone``/``something``) are not masked; they render as a variable marker.
    """

    entity_prefix: str = "e"
    relation_prefix: str = "r"
    attribute_prefix: str = "a"
    variable_tokens: tuple = ("someone", "something")
    decision_field: str = "answer_statement"


@dataclass
class DomainSpec:
    """Every domain-specific slot for one CARDLE instance."""

    name: str
    decision_node: str
    actions: List[str]
    masking: Union[MaskingSpec, KGMaskingSpec, "RuleBaseMaskingSpec"]
    intervention_rules: List[Dict[str, object]]
    intervention_fallback: Optional[Dict[str, object]]
    exclude_factor: str = "no_active_hazard"

    def intervention_engine_config(self) -> Dict[str, object]:
        """Config dict consumable by ``build_intervention_engine``."""
        return {
            "type": "symbolic_rule_engine",
            "rules": self.intervention_rules,
            "fallback": self.intervention_fallback,
            "exclude_factor": self.exclude_factor,
        }
