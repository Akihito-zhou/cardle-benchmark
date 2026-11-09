"""Build the edge-encoded topology diagnostic for masked Exp02.

Exp2's program reads roles and the gate, not edges, so the main test cannot
show use of graph connectivity. In this
diagnostic the role information is carried *only* by directed paths:

- every variable `vK` has an edge to its own anonymous node; that node has
  an edge to `ego_action` if `vK` is action-relevant after the change, and
  to an anonymous dead-end node otherwise;
- no role list, gate flag, or primary list is given; node tokens and edge
  order are randomized per record (seeded by the record id);
- the protocol makes the path the gate: the changed variable can change
  `ego_action` only if it has a directed path to `ego_action`, and the
  recomputation uses only variables with such a path.

`M_B3E` encodes the correct package's `roles.action_relevant_after`, `M_B6E`
the changed package's. The two prompts differ in exactly one edge (the
changed variable's node points to `ego_action` in one and to the dead end in
the other), and their targets are the M-B3 and M-B6 targets.

Audits (written to `build_audit.json`, any failure aborts): the path set
matches the source gate on every record; M_B3E and M_B6E differ by one
redirected edge; state and rules equal the rules-only prompt; no masking
leak; the answer contract differs from the graph contract only in its gate
clause.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cardle.domains import DRIVING_SPEC
from cardle.evaluation.masking import Masker

SOURCE_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/02_exp02/runs/"
    "exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"
)
DEFAULT_OUTPUT_RUN = (
    ROOT / "artifacts/results/formal_v2_trainval/current/05_component_controls/exp02_edge_encoded_roles"
)
CONDITION_MAP = {
    "M_B3_compact_role_graph": "M_B3E_edge_encoded_role_graph",
    "M_B6_contradictory_compact_role_graph": "M_B6E_edge_encoded_changed_graph",
}
RULES_ONLY_CONDITION = "M_B2b_state_plus_rules"
FAMILY = "masked_edge_encoded_role_graph_conditioned_vlm_counterfactual_prompt"
HEADER = (
    "You are evaluating an anonymized symbolic decision system using a causal edge graph.\n"
    "Variable names, values, and graph node names are anonymized codes with no natural-language meaning.\n"
    "Only the directed paths in the graph carry information. Use the graph as structured evidence for counterfactual reasoning.\n\n"
)
PROTOCOL_HEAD = (
    "Counterfactual reasoning protocol:\n"
    "- Apply the intervention to the system state.\n"
    "- A variable is action-relevant only if edge_graph contains a directed path from it to ego_action.\n"
    "- If the intervened variable has no such path, output factual_action as pred_cf_action and must_keep as pred_effect.\n"
    "- If the intervened variable has no such path, do not use non-intervened state variables, target values, external prior knowledge, or action rules to override this.\n"
    "- If the intervened variable has such a path, recompute ego_action using the general action rules and only the variables that have a path to ego_action.\n"
)

_MASKER = Masker(DRIVING_SPEC.masking)


def graph_of(prompt: str) -> Dict[str, object]:
    return json.loads(re.search(r"compact_causal_role_graph:\n(\{.*?\})\n", prompt, re.S).group(1))


def block(prompt: str, start: str, end: str) -> str:
    return prompt[prompt.index(start): prompt.index(end)]


def node_names(record_id: str, variables: List[str]) -> Tuple[Dict[str, str], str]:
    tokens = [f"n_{i}" for i in range(1, len(variables) + 2)]
    random.Random(f"{record_id}::edge_nodes").shuffle(tokens)
    return dict(zip(variables, tokens)), tokens[-1]


def edges_for(record_id: str, variables: List[str], relevant: set) -> List[str]:
    nodes, dead_end = node_names(record_id, variables)
    edges = []
    for var in variables:
        edges.append(f"{var} -> {nodes[var]}")
        edges.append(f"{nodes[var]} -> {'ego_action' if var in relevant else dead_end}")
    random.Random(f"{record_id}::edge_order").shuffle(edges)
    return edges


def build_prompt(source: Dict[str, object], rules_only: Dict[str, object]) -> Tuple[str, List[str]]:
    prompt = str(source["prompt"])
    graph = graph_of(prompt)
    variables = sorted(graph["observed"], key=lambda name: int(name[1:]))
    relevant = set(graph["roles"]["action_relevant_after"])
    if graph["gate"]["can_change_ego_action"] != (graph["intervention"]["variable"] in relevant):
        raise ValueError("gate does not match the path set")
    edges = edges_for(str(source["record_id"]), variables, relevant)
    base = str(rules_only["prompt"])
    factual_and_state = block(base, "Factual action:", "General action rules:")
    rules_and_change = block(base, "General action rules:", "Counterfactual reasoning checklist:")
    tail = prompt[prompt.index("- pred_effect is the ego_action effect"):]
    body = (
        HEADER
        + factual_and_state
        + "edge_graph:\n" + "\n".join(f"- {e}" for e in edges) + "\n\n"
        + rules_and_change
        + PROTOCOL_HEAD
        + tail
    )
    return body, edges


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    args = parser.parse_args()

    from cardle.cli.run_exp02_prompt_predictions import build_exp02_prompt

    rules_only = {r["record_id"]: r for r in read_jsonl(args.source_run / RULES_ONLY_CONDITION / "records.jsonl")}
    audit: Dict[str, object] = {"source_run": str(args.source_run), "conditions": {}}
    errors: List[str] = []
    edge_sets: Dict[str, Dict[str, set]] = {}
    for source_condition, condition in CONDITION_MAP.items():
        out_rows = []
        for row in read_jsonl(args.source_run / source_condition / "records.jsonl"):
            rid = str(row["record_id"])
            prompt, edges = build_prompt(row, rules_only[rid])
            edge_sets.setdefault(rid, {})[condition] = set(edges)
            for word in _MASKER.leak_errors(prompt):
                errors.append(f"{condition} {rid}: leak {word}")
            new_row = dict(row)
            new_row["prompt"] = prompt
            new_row["condition_id"] = condition
            new_row["condition_family"] = FAMILY
            new_row["edge_control_source_condition"] = source_condition
            if "\nedge_graph:\n" not in prompt or "compact_causal_role_graph" in prompt:
                errors.append(f"{condition} {rid}: package block malformed")
            contract = build_exp02_prompt(prompt, new_row)[len(prompt.rstrip()):]
            if "If the prompt contains edge_graph" not in contract:
                errors.append(f"{condition} {rid}: edge contract missing")
            out_rows.append(new_row)
        out = args.output_run / condition / "records.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for row in out_rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        audit["conditions"][condition] = {
            "source_condition": source_condition,
            "records": len(out_rows),
            "example_prompt": out_rows[0]["prompt"],
        }
    for rid, sets in edge_sets.items():
        a, b = sets["M_B3E_edge_encoded_role_graph"], sets["M_B6E_edge_encoded_changed_graph"]
        if len(a - b) != 1 or len(b - a) != 1:
            errors.append(f"{rid}: correct and changed graphs differ in {len(a ^ b)} edges, expected 2")
    audit["errors"] = errors
    (args.output_run / "build_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"errors": errors[:10], "error_count": len(errors)}, indent=2))
    print({k: v["records"] for k, v in audit["conditions"].items()})
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
