"""Build the Exp02 masked graph-dependency track (Track M).

Track M removes the semantic shortcut from the hard graph-dependency rerun:
variable names, categorical values, and action labels are replaced with
record-seeded anonymous codes, so state-only prompts carry no driving prior
and the compact role graph becomes informationally necessary.

The tool transforms the existing hard-rerun condition records
(B2a/B2b/B3/B6/B8) into masked conditions (M_B2a/M_B2b/M_B3/M_B6/M_B8)
that reuse the standard Exp02 prediction/evaluation pipeline unchanged:
expected fields are masked with the same per-record token maps as the
prompt, so `evaluate-exp02-counterfactual` compares masked tokens to
masked tokens.

Three sanity gates run after construction and are written to
`masking_audit.json` in the output run directory:

1. leak audit: no semantic vocabulary token may appear in any masked
   prompt;
2. consistency audit: unmasking every transformed eval-facing field must
   reproduce the original record, and the symbolic rule engine must
   reproduce `expected_cf_action` on the original records;
3. shortcut floor: the always-factual-action and majority-class
   accuracies define the no-graph guessing floor for M_B2a.

The tool exits non-zero if gate 1 or 2 fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cardle.definitions.constants import DECISION_NODE
from cardle.interventions.counterfactual_rules import apply_symbolic_intervention

# Defaults target the direction-balanced hard_v2 chain. The original
# defaults (hard_graph_dependency_20260524 -> masked_track_20260610) are
# superseded: that source pool is direction-degenerate (all-go), and the
# v1 output now lives under runs/_archive/.
DEFAULT_SOURCE_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/02_exp02/runs/exp02_formal_v2_trainval_gold500_hard_v2_20260610"
)
DEFAULT_OUTPUT_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"
)

CONDITION_MAP = {
    "B2a_state_only_no_rules": "M_B2a_state_only_no_rules",
    "B2b_state_plus_rules": "M_B2b_state_plus_rules",
    "B3_compact_role_graph": "M_B3_compact_role_graph",
    "B6_contradictory_compact_role_graph": "M_B6_contradictory_compact_role_graph",
    "B8_minimal_pair_role_graph": "M_B8_minimal_pair_role_graph",
}

from cardle.domains import DRIVING_SPEC
from cardle.evaluation.masking import Masker

# Driving masking *vocabulary* now lives in the domain spec (single source of
# truth, shared with the domain-agnostic masking primitives). This tool keeps the
# driving task's Layer-2 (prompt templates, rule-world text, output schema).
_M = DRIVING_SPEC.masking
ACTIONS = list(_M.actions)
MASKED_ACTIONS = list(_M.masked_actions)
VAR_ORDER = list(_M.var_order)
BOOL_VARIABLES = set(_M.bool_variables)
VALUE_DOMAINS = {key: list(values) for key, values in _M.value_domains.items()}
NEUTRAL_FACTOR_MAP = dict(_M.neutral_factor_map)
ROLE_MAP = dict(_M.role_map)

# Layer-1 masking primitives live in the shared, domain-agnostic Masker. Bind the
# local names to the driving masker so this tool's Layer-2 (prompt templates,
# rule-world text) calls them unchanged; a new domain instantiates Masker(its_spec).
_MASKER = Masker(_M)
record_maps = _MASKER.record_maps
mask_variable = _MASKER.mask_variable
mask_action = _MASKER.mask_action
mask_value = _MASKER.mask_value
mask_factor_list = _MASKER.mask_factor_list
mask_node = _MASKER.mask_node
mask_edge = _MASKER.mask_edge
mask_state = _MASKER.mask_state

MASKED_CONSEQUENCE_BY_EFFECT = {
    "must_change": "action_changing",
    "must_keep": "context_only",
}

# Words that must never appear in a masked prompt. Checked with word
# boundaries; `ego_action`, `must_change/must_keep`, gate vocabulary, and
# the masked tokens themselves are allowed by construction.
FORBIDDEN_WORDS = list(_M.forbidden_words)

OUTPUT_SCHEMA_KEYS = {
    "causal_decision_rule": "graph_gate_overrides_commonsense|action_rule_applied|state_only_inference|unknown",
    "changed_factors": ["variable_name"],
    "ignored_distractors": ["variable_name"],
    "pred_cf_action": "|".join(MASKED_ACTIONS),
    "pred_consequence_type": "action_changing|context_only",
    "pred_effect": "must_change iff pred_cf_action differs from the factual action; otherwise must_keep",
    "preserved_factors": ["variable_name"],
    "rationale": "short explanation grounded in the intervention",
    "used_edges": ["source_variable->target_variable"],
    "used_graph_gate": "can_change|must_keep|not_provided",
    "used_nodes": ["variable_name"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the masked Exp02 Track M run records.")
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    parser.add_argument(
        "--conditions",
        nargs="*",
        default=sorted(CONDITION_MAP),
        help="Source condition IDs to transform.",
    )
    args = parser.parse_args()

    source_run = resolve(args.source_run)
    output_run = resolve(args.output_run)
    output_run.mkdir(parents=True, exist_ok=True)

    audit: Dict[str, object] = {
        "source_run": str(source_run),
        "conditions": {},
        "leak_errors": [],
        "consistency_errors": [],
        "rule_engine_mismatches": [],
    }
    pair_rows: List[Dict[str, object]] = []
    floor_records: List[Dict[str, object]] = []

    for source_condition in args.conditions:
        masked_condition = CONDITION_MAP[source_condition]
        source_path = source_run / source_condition / "records.jsonl"
        if not source_path.exists():
            raise FileNotFoundError(f"missing source condition records: {source_path}")
        records = read_jsonl(source_path)
        masked_records = []
        for record in records:
            masked = mask_record(record, source_condition, masked_condition)
            run_leak_audit(masked, audit)
            run_consistency_audit(record, masked, audit)
            masked_records.append(masked)
            if source_condition == "B8_minimal_pair_role_graph":
                pair_rows.append(
                    {
                        "record_id": masked["record_id"],
                        "pair_key": pair_key(record),
                        "minimal_pair_id": record.get("minimal_pair_id", ""),
                        "expected_graph_gate": record.get("expected_graph_gate", ""),
                        "masked_expected_cf_action": masked["expected_cf_action"],
                    }
                )
        if source_condition == "B2a_state_only_no_rules":
            floor_records = records
            run_rule_engine_audit(records, audit)
        condition_dir = output_run / masked_condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(condition_dir / "records.jsonl", masked_records)
        audit["conditions"][masked_condition] = {
            "source_condition": source_condition,
            "record_count": len(masked_records),
        }

    if floor_records:
        audit["shortcut_floor"] = shortcut_floor(floor_records)
    if pair_rows:
        write_csv(
            output_run / "masked_minimal_pair_manifest.csv",
            pair_rows,
            ["record_id", "pair_key", "minimal_pair_id", "expected_graph_gate", "masked_expected_cf_action"],
        )

    audit["leak_error_count"] = len(audit["leak_errors"])
    audit["consistency_error_count"] = len(audit["consistency_errors"])
    audit["rule_engine_mismatch_count"] = len(audit["rule_engine_mismatches"])
    audit["passed"] = (
        not audit["leak_errors"]
        and not audit["consistency_errors"]
        and not audit["rule_engine_mismatches"]
    )
    (output_run / "masking_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(output_run / "masking_audit.json")
    print(f"passed={audit['passed']}")
    return 0 if audit["passed"] else 1


def mask_record(
    record: Dict[str, object], source_condition: str, masked_condition: str
) -> Dict[str, object]:
    maps = record_maps(record)
    masked = dict(record)
    masked["condition_id"] = masked_condition
    masked["condition_family"] = f"masked_{record.get('condition_family', '')}"
    masked["intervention_set_id"] = f"{record.get('intervention_set_id', '')}_masked"

    masked["factual_action"] = mask_action(record.get("factual_action"), maps)
    masked["gold_action"] = mask_action(record.get("gold_action"), maps)
    masked["expected_cf_action"] = mask_action(record.get("expected_cf_action"), maps)
    masked["source_state"] = mask_state(dict(record.get("source_state", {}) or {}), maps)
    masked["source_primary_factors"] = mask_factor_list(
        record.get("source_primary_factors", []), maps
    )

    intervention = dict(record.get("intervention", {}) or {})
    masked_intervention = dict(intervention)
    masked_intervention["variable_name"] = mask_variable(
        intervention.get("variable_name"), maps
    )
    masked_intervention["source_value"] = mask_value(
        intervention.get("variable_name"), intervention.get("source_value"), maps
    )
    masked_intervention["target_value"] = mask_value(
        intervention.get("variable_name"), intervention.get("target_value"), maps
    )
    coupled = dict(intervention.get("coupled_updates", {}) or {})
    masked_intervention["coupled_updates"] = {
        key: (mask_action(value, maps) if key == DECISION_NODE else mask_value(key, value, maps))
        for key, value in coupled.items()
    }
    masked_intervention["legality_rule_ids"] = []
    masked_intervention.pop("notes", None)
    masked["intervention"] = masked_intervention

    masked["expected_changed_factors"] = mask_factor_list(
        record.get("expected_changed_factors", []), maps
    )
    masked["expected_preserved_factors"] = mask_factor_list(
        record.get("expected_preserved_factors", []), maps
    )
    masked["expected_consequence_type"] = MASKED_CONSEQUENCE_BY_EFFECT.get(
        str(record.get("expected_effect", "")), "context_only"
    )

    if "expected_trace_nodes" in record:
        masked["expected_trace_nodes"] = mask_factor_list(
            record.get("expected_trace_nodes", []), maps
        )
    if "expected_trace_edges" in record:
        masked["expected_trace_edges"] = [
            mask_edge(edge, maps) for edge in record.get("expected_trace_edges", []) or []
        ]
    if "minimal_pair_causal_role_graph" in record:
        masked["minimal_pair_causal_role_graph"] = mask_graph(
            dict(record["minimal_pair_causal_role_graph"]), maps
        )

    masked["output_schema"] = dict(OUTPUT_SCHEMA_KEYS)
    masked["prompt"] = build_masked_prompt(record, masked, maps, source_condition)
    masked["masking"] = {
        "variable_map": maps["variable_map"],
        "value_maps": maps["value_maps"],
        "action_map": maps["action_map"],
        "neutral_factor_map": NEUTRAL_FACTOR_MAP,
        "source_condition_id": source_condition,
    }
    return masked


def mask_graph(graph: Dict[str, object], maps: Dict[str, object]) -> Dict[str, object]:
    masked: Dict[str, object] = {}
    for key, value in graph.items():
        if key == "observed":
            masked[key] = {
                mask_variable(name, maps): mask_value(name, item, maps)
                for name, item in dict(value or {}).items()
            }
        elif key in ("contextual", "primary"):
            masked[key] = sorted(mask_factor_list(value, maps))
        elif key == "factual_action":
            masked[key] = mask_action(value, maps)
        elif key == "roles":
            masked[key] = {
                role: sorted(mask_factor_list(items, maps))
                for role, items in dict(value or {}).items()
            }
        elif key == "intervention":
            entry = dict(value or {})
            variable = entry.get("variable", entry.get("variable_name"))
            masked_entry = dict(entry)
            for variable_key in ("variable", "variable_name"):
                if variable_key in masked_entry:
                    masked_entry[variable_key] = mask_variable(variable, maps)
            for value_key in ("source_value", "target_value"):
                if value_key in masked_entry:
                    masked_entry[value_key] = mask_value(
                        variable, masked_entry[value_key], maps
                    )
            if "role" in masked_entry:
                masked_entry["role"] = ROLE_MAP.get(
                    str(masked_entry["role"]), str(masked_entry["role"])
                )
            masked[key] = masked_entry
        elif key == "minimal_action_rule":
            variable = str(
                dict(graph.get("intervention", {}) or {}).get(
                    "variable", dict(graph.get("intervention", {}) or {}).get("variable_name", "")
                )
            )
            masked[key] = masked_rule_line_body(variable, maps)
        elif key == "gate":
            entry = dict(value or {})
            if "reason" in entry:
                entry["reason"] = sanitize_text(str(entry["reason"]), maps)
            masked[key] = entry
        else:
            masked[key] = value
    return masked


def sanitize_text(text: str, maps: Dict[str, object]) -> str:
    for name, token in maps["variable_map"].items():
        text = re.sub(rf"\b{re.escape(name)}\b", token, text)
    for action, token in maps["action_map"].items():
        text = re.sub(rf"\b{re.escape(action)}\b", token, text)
    for original, neutral in NEUTRAL_FACTOR_MAP.items():
        text = re.sub(rf"\b{re.escape(original)}\b", neutral, text)
    text = re.sub(r"\bscene\b", "system", text)
    text = re.sub(r"\bdriving\b", "decision", text)
    return text


def masked_rule_lines(
    maps: Dict[str, object],
    action_overrides: Dict[str, str] | None = None,
) -> List[str]:
    """Masked mirror of the general action rules, shuffled per record.

    `action_overrides` maps an original variable name (or "default") to a
    replacement original action name; used by the anti-prior track to emit
    rewritten rule worlds under the same masking.
    """

    overrides = action_overrides or {}

    def v(variable: str) -> str:
        return mask_variable(variable, maps)

    def w(variable: str, value: str) -> str:
        return str(mask_value(variable, value, maps))

    def a(variable: str, canonical_action: str) -> str:
        return mask_action(overrides.get(variable, canonical_action), maps)

    lines = [
        f"- {v('traffic_light_state')}: "
        f"{w('traffic_light_state', 'red')}|{w('traffic_light_state', 'yellow')}->{a('traffic_light_state', 'stop')}; "
        f"{w('traffic_light_state', 'green')}->clear",
        f"- {v('traffic_sign_state')}: "
        f"{w('traffic_sign_state', 'stop')}->{a('traffic_sign_state', 'stop')}; "
        f"{w('traffic_sign_state', 'none')}|{w('traffic_sign_state', 'other')}|"
        f"{w('traffic_sign_state', 'slow')}|{w('traffic_sign_state', 'construction')}->clear/context",
        f"- {v('pedestrian_crossing_status')}: "
        f"{w('pedestrian_crossing_status', 'crossing')}->{a('pedestrian_crossing_status', 'stop')}; "
        f"{w('pedestrian_crossing_status', 'none')}->clear; "
        f"{w('pedestrian_crossing_status', 'unclear')}->context",
        f"- {v('front_obstacle_presence')}: true->{a('front_obstacle_presence', 'stop')}; false->clear",
        f"- {v('adjacent_lane_blocked')}: true->{a('adjacent_lane_blocked', 'yield')}; false->clear",
        f"- {v('vehicle_density')}: "
        f"{w('vehicle_density', 'high')}->{a('vehicle_density', 'yield')} only if primary/action_relevant; "
        f"{w('vehicle_density', 'medium')}|{w('vehicle_density', 'low')}->context",
    ]
    shuffled = [lines[index] for index in maps["rule_order"]]
    shuffled.append(
        f"- default: {a('default', 'go')} when no graph-action-relevant "
        f"{mask_action('stop', maps)} or {mask_action('yield', maps)} condition is active"
    )
    return shuffled


def masked_rule_line_body(variable: str, maps: Dict[str, object]) -> str:
    masked_name = mask_variable(variable, maps)
    for line in masked_rule_lines(maps):
        if line.startswith(f"- {masked_name}: "):
            return line[len(f"- {masked_name}: "):]
    return "context"


def extract_prompt_graph(prompt: str) -> Dict[str, object]:
    match = re.search(
        r"compact_causal_role_graph:\n(\{.*?\})\n", prompt, flags=re.DOTALL
    )
    if not match:
        raise ValueError("No compact_causal_role_graph JSON found in prompt.")
    return json.loads(match.group(1))


def build_masked_prompt(
    record: Dict[str, object],
    masked: Dict[str, object],
    maps: Dict[str, object],
    source_condition: str,
) -> str:
    state_lines = "\n".join(
        f"- {name}: {format_value(value)}"
        for name, value in sorted(
            (
                (name, value)
                for name, value in masked["source_state"].items()
                if name.startswith("v") and name[1:].isdigit()
            ),
            key=lambda item: int(item[0][1:]),
        )
    )
    intervention = masked["intervention"]
    intervention_text = (
        f"set {intervention['variable_name']} from "
        f"{format_value(intervention['source_value'])} to "
        f"{format_value(intervention['target_value'])}"
    )
    factual_action = masked["factual_action"]
    rules_text = "General action rules:\n" + "\n".join(masked_rule_lines(maps))
    schema_text = (
        "Required JSON schema:\n"
        + json.dumps(OUTPUT_SCHEMA_KEYS, sort_keys=True, separators=(",", ":"))
        + "\nAllowed pred_cf_action values: "
        + ", ".join(sorted(MASKED_ACTIONS))
        + ".\nAllowed pred_consequence_type values: action_changing, context_only."
        + "\n\nReturn JSON only."
    )
    consequence_line = (
        "- pred_consequence_type must be action_changing if pred_cf_action differs "
        "from the factual action, otherwise context_only."
    )
    shared_checklist = (
        "Counterfactual reasoning checklist:\n"
        "- Apply the intervention to the system state.\n"
        "- Decide whether the intervened variable changes ego_action from the factual action.\n"
        "- pred_effect is the ego_action effect, not whether any state variable changed.\n"
        f"{consequence_line}\n"
        "- Include the intervened variable in changed_factors.\n"
        "- Include ego_action in changed_factors exactly when pred_cf_action differs from the factual action.\n"
        "- Do not put any variable in both changed_factors and preserved_factors."
    )

    if source_condition == "B2a_state_only_no_rules":
        return (
            "You are evaluating an anonymized symbolic decision system under a counterfactual intervention.\n"
            "Variable names and values are anonymized codes with no natural-language meaning.\n"
            "Use only the system state below. No explicit graph, factor roles, action gate, or general action rules are provided.\n\n"
            f"Factual action: {factual_action}\n"
            f"System state:\n{state_lines}\n\n"
            f"Candidate intervention:\n{intervention_text}\n\n"
            f"{shared_checklist}\n\n{schema_text}"
        )
    if source_condition == "B2b_state_plus_rules":
        return (
            "You are evaluating an anonymized symbolic decision system under a counterfactual intervention.\n"
            "Variable names and values are anonymized codes with no natural-language meaning.\n"
            "Use the system state and the general action rules below. No explicit graph roles or action gate are provided.\n\n"
            f"Factual action: {factual_action}\n"
            f"System state:\n{state_lines}\n\n"
            f"{rules_text}\n\n"
            f"Candidate intervention:\n{intervention_text}\n\n"
            f"{shared_checklist}\n\n{schema_text}"
        )
    if source_condition in (
        "B3_compact_role_graph",
        "B6_contradictory_compact_role_graph",
    ):
        graph = mask_graph(extract_prompt_graph(str(record["prompt"])), maps)
        graph_text = json.dumps(graph, sort_keys=True, separators=(",", ":"))
        protocol = (
            "Counterfactual reasoning protocol:\n"
            "- Apply the intervention to observed.\n"
            "- Use gate.can_change_ego_action as the graph's role-level claim.\n"
            "- If the gate is false, output factual_action as pred_cf_action and must_keep as pred_effect.\n"
            "- If the gate is false, do not use non-intervened observed variables, target values, external prior knowledge, or action rules to override the gate.\n"
            "- If the gate is true, recompute ego_action using the general action rules and the graph-action-relevant intervened variables.\n"
            "- pred_effect is the ego_action effect, not whether any state variable changed.\n"
            f"{consequence_line}\n"
            "- Include the intervened variable in changed_factors.\n"
            "- Include ego_action in changed_factors exactly when pred_cf_action differs from the factual action.\n"
            "- Do not put any variable in both changed_factors and preserved_factors."
        )
        return (
            "You are evaluating an anonymized symbolic decision system using a compact causal role graph.\n"
            "Variable names and values are anonymized codes with no natural-language meaning.\n"
            "Use the graph as structured evidence for counterfactual reasoning.\n\n"
            f"Factual action: {factual_action}\n"
            f"compact_causal_role_graph:\n{graph_text}\n\n"
            f"{rules_text}\n\n"
            f"Candidate intervention:\n{intervention_text}\n\n"
            f"{protocol}\n\n{schema_text}"
        )
    if source_condition == "B8_minimal_pair_role_graph":
        graph_text = json.dumps(
            masked["minimal_pair_causal_role_graph"], sort_keys=True, separators=(",", ":")
        )
        protocol = (
            "Minimal-pair protocol:\n"
            "- If gate.can_change_ego_action is false, output factual_action as pred_cf_action and must_keep as pred_effect.\n"
            "- If gate.can_change_ego_action is true, apply only the candidate intervention and the graph's minimal_action_rule.\n"
            "- Do not use variables outside the minimal graph role/gate to override the pair condition.\n"
            "- Report used_graph_gate as can_change or must_keep.\n"
            "- Report used_nodes and used_edges that justify the decision.\n"
            f"{consequence_line}\n"
            "- Include the intervened variable in changed_factors.\n"
            "- Include ego_action in changed_factors exactly when pred_cf_action differs from the factual action."
        )
        return (
            "You are evaluating a minimal graph-dependency counterfactual pair over an anonymized symbolic decision system.\n"
            "Variable names and values are anonymized codes with no natural-language meaning.\n"
            "The same state and intervention can have different correct answers depending only on the graph role/gate below.\n"
            "Use the graph gate as the authoritative closed-world causal constraint.\n\n"
            f"Pair id: {record.get('minimal_pair_id', '')}\n"
            f"Factual action: {factual_action}\n"
            f"minimal_pair_causal_role_graph:\n{graph_text}\n\n"
            f"Candidate intervention:\n{intervention_text}\n\n"
            f"{protocol}\n\n{schema_text}"
        )
    raise ValueError(f"Unsupported source condition: {source_condition}")


def format_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def run_leak_audit(masked: Dict[str, object], audit: Dict[str, object]) -> None:
    for word in _MASKER.leak_errors(masked["prompt"]):
        audit["leak_errors"].append(
            {
                "record_id": masked["record_id"],
                "condition_id": masked["condition_id"],
                "word": word,
            }
        )


def run_consistency_audit(
    original: Dict[str, object], masked: Dict[str, object], audit: Dict[str, object]
) -> None:
    maps = masked["masking"]
    inverse_actions = {token: action for action, token in maps["action_map"].items()}
    inverse_variables = {token: name for name, token in maps["variable_map"].items()}
    inverse_neutral = {token: name for name, token in NEUTRAL_FACTOR_MAP.items()}

    def unmask_action(token: str) -> str:
        return inverse_actions.get(token, token)

    def unmask_factors(items: Sequence[str]) -> List[str]:
        restored = []
        for item in items:
            restored.append(
                inverse_variables.get(item, inverse_neutral.get(item, item))
            )
        return restored

    checks = [
        (
            "expected_cf_action",
            unmask_action(str(masked["expected_cf_action"])),
            str(original.get("expected_cf_action", "")),
        ),
        (
            "factual_action",
            unmask_action(str(masked["factual_action"])),
            str(original.get("factual_action", "")),
        ),
        (
            "expected_changed_factors",
            sorted(unmask_factors(masked["expected_changed_factors"])),
            sorted(str(item) for item in original.get("expected_changed_factors", []) or []),
        ),
        (
            "expected_preserved_factors",
            sorted(unmask_factors(masked["expected_preserved_factors"])),
            sorted(str(item) for item in original.get("expected_preserved_factors", []) or []),
        ),
        (
            "intervention_variable",
            inverse_variables.get(
                str(masked["intervention"]["variable_name"]),
                str(masked["intervention"]["variable_name"]),
            ),
            str(dict(original.get("intervention", {}) or {}).get("variable_name", "")),
        ),
    ]
    for field, restored, expected in checks:
        if restored != expected:
            audit["consistency_errors"].append(
                {
                    "record_id": masked["record_id"],
                    "condition_id": masked["condition_id"],
                    "field": field,
                    "restored": restored,
                    "expected": expected,
                }
            )


def run_rule_engine_audit(
    records: Sequence[Dict[str, object]], audit: Dict[str, object]
) -> None:
    for record in records:
        state = dict(record.get("source_state", {}) or {})
        intervention = dict(record.get("intervention", {}) or {})
        try:
            cf_state = apply_symbolic_intervention(state, intervention)
        except Exception as error:  # noqa: BLE001 - report, do not crash the audit
            audit["rule_engine_mismatches"].append(
                {"record_id": record.get("record_id", ""), "error": str(error)}
            )
            continue
        derived = str(cf_state.get(DECISION_NODE, ""))
        expected = str(record.get("expected_cf_action", ""))
        if derived != expected:
            audit["rule_engine_mismatches"].append(
                {
                    "record_id": record.get("record_id", ""),
                    "derived": derived,
                    "expected": expected,
                }
            )


def shortcut_floor(records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total = len(records) or 1
    keep_correct = sum(
        1
        for record in records
        if str(record.get("expected_cf_action", "")) == str(record.get("factual_action", ""))
    )
    action_counts = Counter(str(record.get("expected_cf_action", "")) for record in records)
    effect_counts = Counter(str(record.get("expected_effect", "")) for record in records)
    majority_action, majority_count = action_counts.most_common(1)[0]
    return {
        "record_count": total,
        "always_factual_action_accuracy": keep_correct / total,
        "majority_action": majority_action,
        "majority_action_accuracy": majority_count / total,
        "expected_action_distribution": dict(sorted(action_counts.items())),
        "expected_effect_distribution": dict(sorted(effect_counts.items())),
        "note": (
            "Masked actions are record-seeded permutations of act_1/act_2/act_3, "
            "so a global majority-token guesser has no advantage over the "
            "always-factual heuristic; these rates bound the no-graph floor."
        ),
    }


def pair_key(record: Dict[str, object]) -> str:
    record_id = str(record.get("record_id", ""))
    pair_id = str(record.get("minimal_pair_id", ""))
    if pair_id and record_id.endswith(f"::{pair_id}"):
        return record_id[: -(len(pair_id) + 2)]
    return record_id


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Sequence[Dict[str, object]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def resolve(path: Path) -> Path:
    if path.is_absolute():
        return path
    return ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
