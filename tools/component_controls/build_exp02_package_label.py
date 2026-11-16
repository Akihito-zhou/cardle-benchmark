"""Build the package-label control for masked Exp02.

The changed package (M-B6) differs from the correct package (M-B3) in more
than the role and gate values: its graph also carries the key
`control_type: "contradictory_action_gate"`, and its `gate.reason` reads
"contradictory negative control flips the original graph gate", whereas the
correct package gives a reason that restates the gate ("intervention variable
is action-relevant" / "... is contextual-only"). The changed package therefore
announces that it is a flipped control.

This control crosses the two factors on the same records:

- `M_B6N_neutral_changed_compact_role_graph`: the M-B6 role and gate values
  with the label removed: no `control_type`, and `gate.reason` restates the
  (changed) gate with the correct package's wording.
- `M_B3L_labelled_compact_role_graph`: the M-B3 role and gate values with the
  label added: `control_type` and the M-B6 reason text.

Everything else (header, state, rules, intervention, protocol, schema, roles,
gate flag, targets) is copied from the source record.

Audits (written to `build_audit.json`, any failure aborts): the prompt differs
from its source only on the graph line; the graph differs only in
`control_type` and `gate.reason`; the neutral graph has the key set and reason
vocabulary of the correct package and the reason agrees with the gate flag as
it does in every M-B3 record; no label text remains in M_B6N and the label is
present in M_B3L; the masking leak check finds no familiar words beyond those
already in the source prompt.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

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
    ROOT / "artifacts/results/formal_v2_trainval/current/05_component_controls/exp02_package_label"
)
B3 = "M_B3_compact_role_graph"
B6 = "M_B6_contradictory_compact_role_graph"
NEUTRAL = "M_B6N_neutral_changed_compact_role_graph"
LABELLED = "M_B3L_labelled_compact_role_graph"
LABEL_KEY = "control_type"
LABEL_VALUE = "contradictory_action_gate"
LABEL_REASON = "contradictory negative control flips the original graph gate"
NEUTRAL_REASON = {
    True: "intervention variable is action-relevant",
    False: "intervention variable is contextual-only",
}
LABEL_WORDS = re.compile(r"contradictory|negative control|flips the original", re.I)
GRAPH_LINE = re.compile(r"^\{.*\"schema\":\"compact_causal_role_graph_v2\".*\}$")

_MASKER = Masker(DRIVING_SPEC.masking)


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(graph: Dict[str, object]) -> str:
    return json.dumps(graph, sort_keys=True, separators=(",", ":"))


def split_prompt(prompt: str) -> tuple[List[str], int, Dict[str, object]]:
    lines = prompt.split("\n")
    hits = [i for i, line in enumerate(lines) if GRAPH_LINE.match(line)]
    if len(hits) != 1:
        raise ValueError(f"expected one graph line, found {len(hits)}")
    graph = json.loads(lines[hits[0]])
    if dump(graph) != lines[hits[0]]:
        raise ValueError("graph line does not re-serialize identically")
    return lines, hits[0], graph


def flatten(value: object, prefix: str = "") -> Dict[str, object]:
    if isinstance(value, dict):
        out: Dict[str, object] = {}
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): value}


def relabel(graph: Dict[str, object], labelled: bool) -> Dict[str, object]:
    new = json.loads(json.dumps(graph))
    gate = bool(new["gate"]["can_change_ego_action"])
    if labelled:
        new[LABEL_KEY] = LABEL_VALUE
        new["gate"]["reason"] = LABEL_REASON
    else:
        new.pop(LABEL_KEY, None)
        new["gate"]["reason"] = NEUTRAL_REASON[gate]
    return new


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    args = parser.parse_args()

    errors: List[str] = []
    correct_rows = read_jsonl(args.source_run / B3 / "records.jsonl")
    changed_rows = read_jsonl(args.source_run / B6 / "records.jsonl")

    # Reference facts about the correct package, checked on every record.
    correct_keys = set()
    for row in correct_rows:
        _, _, graph = split_prompt(str(row["prompt"]))
        correct_keys.add(tuple(sorted(flatten(graph))))
        gate = bool(graph["gate"]["can_change_ego_action"])
        if graph["gate"]["reason"] != NEUTRAL_REASON[gate]:
            errors.append(f"{B3} {row['record_id']}: reason does not restate the gate")
        if LABEL_KEY in graph or LABEL_WORDS.search(str(row["prompt"])):
            errors.append(f"{B3} {row['record_id']}: correct package already carries a label")
    for row in changed_rows:
        _, _, graph = split_prompt(str(row["prompt"]))
        if graph.get(LABEL_KEY) != LABEL_VALUE or graph["gate"]["reason"] != LABEL_REASON:
            errors.append(f"{B6} {row['record_id']}: changed package label differs from the expected text")

    audit: Dict[str, object] = {"source_run": str(args.source_run), "conditions": {}}
    plan = [(NEUTRAL, B6, changed_rows, False), (LABELLED, B3, correct_rows, True)]
    for condition, source_condition, rows, labelled in plan:
        out_rows = []
        for row in rows:
            rid = row["record_id"]
            prompt = str(row["prompt"])
            lines, index, graph = split_prompt(prompt)
            new_graph = relabel(graph, labelled)
            new_lines = list(lines)
            new_lines[index] = dump(new_graph)
            new_prompt = "\n".join(new_lines)

            changed_lines = [i for i, (a, b) in enumerate(zip(lines, new_lines)) if a != b]
            if changed_lines != [index]:
                errors.append(f"{condition} {rid}: prompt changed outside the graph line")
            old_flat, new_flat = flatten(graph), flatten(new_graph)
            differing = {k for k in set(old_flat) | set(new_flat) if old_flat.get(k, "<absent>") != new_flat.get(k, "<absent>")}
            if differing != {LABEL_KEY, "gate.reason"}:
                errors.append(f"{condition} {rid}: graph differs in {sorted(differing)}")
            has_label = bool(LABEL_WORDS.search(new_prompt))
            if labelled != has_label:
                errors.append(f"{condition} {rid}: label presence is {has_label}")
            if not labelled and tuple(sorted(new_flat)) not in correct_keys:
                errors.append(f"{condition} {rid}: key set not found among correct packages")
            for word in set(_MASKER.leak_errors(new_prompt)) - set(_MASKER.leak_errors(prompt)):
                errors.append(f"{condition} {rid}: leak {word}")

            new_row = dict(row)
            new_row["prompt"] = new_prompt
            new_row["condition_id"] = condition
            new_row["condition_family"] = str(row["condition_family"]) + ("_labelled" if labelled else "_neutral_label")
            new_row["package_label_control_source_condition"] = source_condition
            new_row["package_label_present"] = labelled
            out_rows.append(new_row)

        out = args.output_run / condition / "records.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for row in out_rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        audit["conditions"][condition] = {
            "source_condition": source_condition,
            "records": len(out_rows),
            "label_present": labelled,
            "example_prompt": out_rows[0]["prompt"],
        }

    audit["correct_package_key_sets"] = len(correct_keys)
    audit["errors"] = errors
    args.output_run.mkdir(parents=True, exist_ok=True)
    (args.output_run / "build_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"errors": errors[:10], "error_count": len(errors)}, indent=2))
    print({k: v["records"] for k, v in audit["conditions"].items()})
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
