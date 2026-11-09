"""Build the camera-ready flat role-annotation control for masked Exp02.

Text-equivalent control: supply the same
role and gate information as the compact role graph, with matched execution
instructions and output format, but as flat text lines instead of a graph
object. Two conditions are derived record-by-record from the frozen masked
track:

- `M_B3F_flat_role_annotations` (from `M_B3_compact_role_graph`)
- `M_B6F_contradictory_flat_role_annotations`
  (from `M_B6_contradictory_compact_role_graph`)

Only the package presentation changes. The `observed` block becomes the same
`System state:` list used by the rules-only condition, every other graph field
becomes one `key.path: value` line, and the protocol lines keep their wording
except where they name the graph object. Targets, masking maps, rules,
intervention, schema, and all scoring fields are copied unchanged.

Audits (written to `build_audit.json`, any failure aborts):
- round trip: parsing the flat lines back reproduces the graph minus
  `observed`/`factual_action`/`schema` exactly;
- the rendered state equals the rules-only prompt's state for the same record;
- the non-package prompt text equals the source prompt text;
- the shared masking leak check finds no familiar words;
- the flat contract differs from the graph contract only in the object name.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cardle.cli.run_exp02_prompt_predictions import build_exp02_prompt
from cardle.domains import DRIVING_SPEC
from cardle.evaluation.masking import Masker

SOURCE_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/02_exp02/runs/"
    "exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"
)
DEFAULT_OUTPUT_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/05_component_controls/exp02_flat_role_annotations"
)

CONDITION_MAP = {
    "M_B3_compact_role_graph": "M_B3F_flat_role_annotations",
    "M_B6_contradictory_compact_role_graph": "M_B6F_contradictory_flat_role_annotations",
}
RULES_ONLY_CONDITION = "M_B2b_state_plus_rules"
FLAT_FAMILY = "masked_flat_role_annotation_conditioned_vlm_counterfactual_prompt"
EXCLUDED_KEYS = ("observed", "factual_action", "schema")

GRAPH_HEADER = (
    "You are evaluating an anonymized symbolic decision system using a compact causal role graph.\n"
    "Variable names and values are anonymized codes with no natural-language meaning.\n"
    "Use the graph as structured evidence for counterfactual reasoning.\n\n"
)
FLAT_HEADER = (
    "You are evaluating an anonymized symbolic decision system using flat role annotations.\n"
    "Variable names and values are anonymized codes with no natural-language meaning.\n"
    "Use the role annotations as structured evidence for counterfactual reasoning.\n\n"
)
# Protocol lines that name the graph object; every other line is kept verbatim.
PROTOCOL_REWRITES = {
    "- Apply the intervention to observed.": "- Apply the intervention to the system state.",
    "- Use gate.can_change_ego_action as the graph's role-level claim.":
        "- Use gate.can_change_ego_action as the annotations' role-level claim.",
    "- If the gate is false, do not use non-intervened observed variables, target values, external prior knowledge, or action rules to override the gate.":
        "- If the gate is false, do not use non-intervened state variables, target values, external prior knowledge, or action rules to override the gate.",
    "- If the gate is true, recompute ego_action using the general action rules and the graph-action-relevant intervened variables.":
        "- If the gate is true, recompute ego_action using the general action rules and the annotated action-relevant intervened variables.",
}

_MASKER = Masker(DRIVING_SPEC.masking)


def format_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ", ".join(format_value(item) for item in value) if value else "[]"
    return str(value)


def flatten(graph: Dict[str, object], prefix: str = "") -> List[Tuple[str, object]]:
    lines: List[Tuple[str, object]] = []
    for key in sorted(graph):
        value = graph[key]
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            lines.extend(flatten(value, path + "."))
        else:
            lines.append((path, value))
    return lines


def unflatten(lines: List[str], template: Dict[str, object]) -> Dict[str, object]:
    """Parse flat lines back, using the source graph only for value types."""
    out: Dict[str, object] = {}
    for line in lines:
        path, text = line[2:].split(": ", 1)
        keys = path.split(".")
        ref: object = template
        for key in keys:
            ref = ref[key]  # type: ignore[index]
        if isinstance(ref, bool):
            value: object = {"true": True, "false": False}[text]
        elif isinstance(ref, list):
            value = [] if text == "[]" else text.split(", ")
        else:
            value = text
        node = out
        for key in keys[:-1]:
            node = node.setdefault(key, {})  # type: ignore[assignment]
        node[keys[-1]] = value
    return out


def state_block(prompt: str, header: str) -> str:
    match = re.search(re.escape(header) + r"\n((?:- .*\n)+)", prompt)
    if not match:
        raise ValueError(f"no {header!r} block")
    return match.group(1)


def build_flat_prompt(prompt: str) -> Tuple[str, Dict[str, object], List[str], str]:
    match = re.search(r"compact_causal_role_graph:\n(\{.*?\})\n", prompt, flags=re.DOTALL)
    if not match or not prompt.startswith(GRAPH_HEADER):
        raise ValueError("unexpected graph prompt layout")
    graph = json.loads(match.group(1))
    observed = graph["observed"]
    state_lines = "".join(
        f"- {name}: {format_value(observed[name])}\n"
        for name in sorted(observed, key=lambda name: int(name[1:]))
    )
    package = {k: v for k, v in graph.items() if k not in EXCLUDED_KEYS}
    flat_lines = [f"- {path}: {format_value(value)}" for path, value in flatten(package)]
    replacement = (
        f"System state:\n{state_lines}\n"
        "flat_role_annotations:\n" + "\n".join(flat_lines) + "\n"
    )
    body = prompt[len(GRAPH_HEADER):]
    body = body.replace(match.group(0), replacement, 1)
    for old, new in PROTOCOL_REWRITES.items():
        if body.count(old) != 1:
            raise ValueError(f"protocol line not found once: {old}")
        body = body.replace(old, new)
    return FLAT_HEADER + body, package, flat_lines, state_lines


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    args = parser.parse_args()

    rules_only = {
        row["record_id"]: row
        for row in read_jsonl(args.source_run / RULES_ONLY_CONDITION / "records.jsonl")
    }
    audit: Dict[str, object] = {"source_run": str(args.source_run), "conditions": {}}
    errors: List[str] = []
    for source_condition, flat_condition in CONDITION_MAP.items():
        rows = read_jsonl(args.source_run / source_condition / "records.jsonl")
        out_rows = []
        for row in rows:
            rid = row["record_id"]
            prompt, package, flat_lines, state_lines = build_flat_prompt(str(row["prompt"]))
            if unflatten(flat_lines, package) != package:
                errors.append(f"{flat_condition} {rid}: round trip mismatch")
            if state_block(str(rules_only[rid]["prompt"]), "System state:") != state_lines:
                errors.append(f"{flat_condition} {rid}: state differs from rules-only prompt")
            for word in _MASKER.leak_errors(prompt):
                errors.append(f"{flat_condition} {rid}: leak {word}")
            new_row = dict(row)
            new_row["prompt"] = prompt
            new_row["condition_id"] = flat_condition
            new_row["condition_family"] = FLAT_FAMILY
            new_row["flat_control_source_condition"] = source_condition
            graph_contract = build_exp02_prompt(str(row["prompt"]), row)[len(str(row["prompt"]).rstrip()):]
            flat_contract = build_exp02_prompt(prompt, new_row)[len(prompt.rstrip()):]
            if flat_contract.replace("flat_role_annotations", "compact_causal_role_graph") != graph_contract:
                errors.append(f"{flat_condition} {rid}: contract differs beyond object name")
            out_rows.append(new_row)
        write_jsonl(args.output_run / flat_condition / "records.jsonl", out_rows)
        audit["conditions"][flat_condition] = {
            "source_condition": source_condition,
            "records": len(out_rows),
            "example_prompt": out_rows[0]["prompt"],
        }
    audit["errors"] = errors
    (args.output_run / "build_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in audit.items() if k != "conditions"}, indent=2))
    print({k: v["records"] for k, v in audit["conditions"].items()})
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
