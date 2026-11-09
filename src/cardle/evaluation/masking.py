"""Domain-agnostic masking primitives (Layer-1), driven by a ``MaskingSpec``.

These are the genuinely portable pieces of the masking transform: per-record
seeded token maps and the atomic field maskers. The per-domain Layer-2 (prompt
templates, rule-world rendering, output schema) stays with each domain's builder
and composes these primitives.

Transcribed verbatim from the original functions in
``tools/build_exp02_masked_track_subset.py``; the masking regression gate
(``tests/regression/test_masking_regression.py``) holds the driving behaviour
fixed.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Dict, List

from cardle.domains.spec import MaskingSpec


# --- Reusable token-assignment kernel (shared by every domain's masking) ---

def seeded_rng(record_id: object) -> random.Random:
    """Deterministic RNG seeded by a record ID (stable across runs/domains)."""
    seed = int(hashlib.md5(str(record_id).encode("utf-8")).hexdigest(), 16)
    return random.Random(seed)


def assign_tokens(names, rng: random.Random, prefix: str) -> Dict[str, str]:
    """Map each name to ``f'{prefix}{i}'`` by a shuffled 1-based index.

    Deterministic given ``rng`` (one ``rng.shuffle`` call). This is the atomic
    namespace-masking primitive: driving uses it for variables (``v``) and values
    (``val_``); KG-QA uses it for entities (``e``) and relations (``r``).
    """
    names = list(names)
    indices = list(range(1, len(names) + 1))
    rng.shuffle(indices)
    return {name: f"{prefix}{index}" for name, index in zip(names, indices)}


def substitute(name: object, token_map: Dict[str, str]) -> str:
    """Replace ``name`` by its token, or pass it through unchanged."""
    return str(token_map.get(str(name), str(name)))


class Masker:
    """Per-domain masking primitives bound to one ``MaskingSpec``."""

    def __init__(self, spec: MaskingSpec) -> None:
        self.spec = spec

    def record_maps(self, record: Dict[str, object]) -> Dict[str, object]:
        """Deterministic per-record token maps seeded by the record ID."""
        spec = self.spec
        rng = seeded_rng(record["record_id"])

        variable_map = assign_tokens(spec.var_order, rng, "v")

        masked_actions = list(spec.masked_actions)
        rng.shuffle(masked_actions)
        action_map = dict(zip(spec.actions, masked_actions))

        value_maps: Dict[str, Dict[str, str]] = {}
        state = dict(record.get("source_state", {}) or {})
        intervention = dict(record.get("intervention", {}) or {})
        for variable in spec.var_order:
            if variable in spec.bool_variables:
                continue
            domain = list(spec.value_domains.get(variable, []))
            observed_values = [state.get(variable)]
            if str(intervention.get("variable_name", "")) == variable:
                observed_values.extend(
                    [intervention.get("source_value"), intervention.get("target_value")]
                )
            for value in observed_values:
                if value is None or isinstance(value, bool):
                    continue
                if str(value) not in domain:
                    domain.append(str(value))
            value_maps[variable] = assign_tokens(domain, rng, "val_")
        return {
            "variable_map": variable_map,
            "value_maps": value_maps,
            "action_map": action_map,
            "rule_order": rng.sample(range(spec.n_rules), spec.n_rules),
        }

    def mask_variable(self, name: object, maps: Dict[str, object]) -> str:
        return str(maps["variable_map"].get(str(name), str(name)))

    def mask_action(self, action: object, maps: Dict[str, object]) -> str:
        return str(maps["action_map"].get(str(action), str(action)))

    def mask_value(self, variable: object, value: object, maps: Dict[str, object]) -> object:
        if isinstance(value, bool) or value is None:
            return value
        variable_values = maps["value_maps"].get(str(variable), {})
        return variable_values.get(str(value), str(value))

    def mask_factor_list(self, items: object, maps: Dict[str, object]) -> List[str]:
        decision_node = self.spec.decision_node
        neutral = self.spec.neutral_factor_map
        masked = []
        for item in items or []:
            name = str(item)
            if name == decision_node:
                masked.append(name)
            elif name in maps["variable_map"]:
                masked.append(self.mask_variable(name, maps))
            else:
                masked.append(neutral.get(name, name))
        return masked

    def mask_node(self, name: str, maps: Dict[str, object]) -> str:
        if name == self.spec.decision_node:
            return name
        return str(
            maps["variable_map"].get(name, self.spec.neutral_factor_map.get(name, name))
        )

    def mask_edge(self, edge: object, maps: Dict[str, object]) -> str:
        source, _, target = str(edge).partition("->")
        return f"{self.mask_node(source, maps)}->{self.mask_node(target, maps)}"

    def mask_state(self, state: Dict[str, object], maps: Dict[str, object]) -> Dict[str, object]:
        decision_node = self.spec.decision_node
        masked: Dict[str, object] = {}
        for key, value in state.items():
            if key == decision_node:
                masked[key] = self.mask_action(value, maps)
            elif key in ("primary_factors", "contextual_factors"):
                masked[key] = self.mask_factor_list(value, maps)
            elif key in maps["variable_map"]:
                masked[self.mask_variable(key, maps)] = self.mask_value(key, value, maps)
            else:
                masked[key] = value
        return masked

    def leak_errors(self, prompt: object) -> List[str]:
        """Return forbidden vocabulary words that leaked into a masked prompt."""
        text = str(prompt)
        found = []
        for word in self.spec.forbidden_words:
            if re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE):
                found.append(word)
        return found
