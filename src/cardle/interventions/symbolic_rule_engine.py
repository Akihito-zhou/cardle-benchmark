"""Symbolic intervention rules for counterfactual testing.

The engine is *configurable*: intervention logic is expressed as a declarative
rule table rather than hard-coded branches, so a new domain (e.g. KG-QA) only
supplies its own ``rules``/``fallback`` via config and reuses this engine. The
driving rule table below is the default, kept byte-for-byte equivalent to the
previous hard-coded behaviour (see
``tests/regression/test_intervention_regression.py``).

A rule is a dict with keys:
    variable_name     : the variable the intervention edits (required)
    target_value      : the counterfactual value to set (required)
    reason            : human-readable rationale (optional)
    legality_rule     : benchmark legality note (optional)
    coupled_updates   : downstream node updates, e.g. {DECISION_NODE: "go"} (optional)
    trigger_factor    : factor that must be in primary_factors to fire
                        (optional; defaults to variable_name)
    trigger_state_in  : if present, variable_state[trigger_factor] must be in this
                        set for the rule to fire (optional)
    default_state     : value used when trigger_factor is absent from variable_state
                        (optional; only matters with trigger_state_in)
    group             : mutually-exclusive group; within a group only the first
                        matching rule (in table order) fires (optional)
"""

from __future__ import annotations

from typing import Dict, List, Optional

from cardle.definitions.schemas import CausalGraphRecord, InterventionSpec, NormalizedSample

from .base import BaseInterventionEngine


def _default_driving_rules():
    """Backward-compat default for driving configs that omit ``rules``.

    Lazy import keeps the engine domain-agnostic (no driving data baked in) and
    avoids a domains<->interventions import cycle. The driving instance is the
    single source of truth (``cardle.domains.driving``).
    """
    from cardle.domains.driving import (
        DRIVING_INTERVENTION_FALLBACK,
        DRIVING_INTERVENTION_RULES,
    )

    return DRIVING_INTERVENTION_RULES, DRIVING_INTERVENTION_FALLBACK


def _rule_matches(
    rule: Dict[str, object],
    primary_factors: set,
    variable_state: Dict[str, object],
) -> bool:
    factor = str(rule.get("trigger_factor", rule["variable_name"]))
    if factor not in primary_factors:
        return False
    state_in = rule.get("trigger_state_in")
    if state_in is not None:
        current = str(variable_state.get(factor, rule.get("default_state", "")))
        if current not in {str(s) for s in state_in}:
            return False
    return True


def _to_spec(rule: Dict[str, object]) -> InterventionSpec:
    return InterventionSpec(
        variable_name=str(rule["variable_name"]),
        target_value=rule["target_value"],
        reason=str(rule.get("reason", "")),
        legality_rule=str(rule.get("legality_rule", "")),
        coupled_updates=dict(rule.get("coupled_updates", {})),
    )


class SymbolicRuleInterventionEngine(BaseInterventionEngine):
    """Emit explicit counterfactual edits instead of free-form prompting.

    This is central to the research plan: the intervention is defined as a
    symbolic scene edit first, and only then passed to a frozen model. The rule
    table is supplied via config (``rules``/``fallback``), e.g. from a
    ``DomainSpec``; when absent, the driving defaults are used (lazily, from
    ``cardle.domains.driving``), reproducing the original behaviour exactly.
    """

    def __init__(self, config: Dict[str, object]) -> None:
        self.config = config
        self.max_interventions_per_sample = int(config.get("max_interventions_per_sample", 3))
        self.exclude_factor = str(config.get("exclude_factor", "no_active_hazard"))
        # A config that omits "rules"/"fallback" (e.g. the driving YAML) gets the
        # driving defaults. An explicit "rules": [] (e.g. a KG instance whose
        # interventions are built elsewhere) is respected as "no rules".
        has_rules = "rules" in config
        has_fallback = "fallback" in config
        default_rules: Optional[List[Dict[str, object]]] = None
        default_fallback: Optional[Dict[str, object]] = None
        if not has_rules or not has_fallback:
            default_rules, default_fallback = _default_driving_rules()
        self.rules: List[Dict[str, object]] = (
            list(config.get("rules") or []) if has_rules else list(default_rules or [])
        )
        self.fallback: Optional[Dict[str, object]] = (
            config.get("fallback") if has_fallback else default_fallback
        )

    def generate(
        self,
        sample: NormalizedSample,
        graph_record: CausalGraphRecord,
    ) -> List[InterventionSpec]:
        variable_state = graph_record.variable_state
        primary_factors = {
            str(factor)
            for factor in graph_record.primary_factors
            if str(factor) and str(factor) != self.exclude_factor
        }

        interventions: List[InterventionSpec] = []
        fired_groups: set = set()
        for rule in self.rules:
            group = rule.get("group")
            if group is not None and group in fired_groups:
                continue
            if not _rule_matches(rule, primary_factors, variable_state):
                continue
            interventions.append(_to_spec(rule))
            if group is not None:
                fired_groups.add(group)

        if not interventions and self.fallback is not None:
            interventions.append(_to_spec(self.fallback))

        return interventions[: self.max_interventions_per_sample]
