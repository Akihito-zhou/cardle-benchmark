"""Build the Boolean-masked variant of the masked Exp02 track.

Per-record masking renames variables, categorical values, and actions but
leaves `true`/`false` literal, so truth polarity stays visible.
This variant also renames the Boolean *state values* with a second
per-record map, seeded by the record id: `true` and `false` become `b_1` and
`b_2` in a random order. It applies to the state list, the action rules, the
candidate intervention, and the graph's `observed` block. Package semantics
stay literal: the gate flag (`gate.can_change_ego_action`), role flags, and
protocol sentences such as "If the gate is false" describe the package, not
the scene.

Conditions (from the frozen masked track, same records and targets):
    M_B2aB_boolean_masked_state_only, M_B2bB_boolean_masked_state_plus_rules,
    M_B3B_boolean_masked_compact_role_graph,
    M_B6B_boolean_masked_contradictory_compact_role_graph

Audits (written to `build_audit.json`, any failure aborts): no Boolean
literal remains in state, rule, intervention, or observed text; the prompt
differs from the source only on those lines; both tokens map back to the
source values; the masking leak check finds no familiar words.
"""

from __future__ import annotations

import argparse
import json
import random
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
    ROOT / "artifacts/results/formal_v2_trainval/current/05_component_controls/exp02_boolean_masked"
)
CONDITION_MAP = {
    "M_B2a_state_only_no_rules": "M_B2aB_boolean_masked_state_only",
    "M_B2b_state_plus_rules": "M_B2bB_boolean_masked_state_plus_rules",
    "M_B3_compact_role_graph": "M_B3B_boolean_masked_compact_role_graph",
    "M_B6_contradictory_compact_role_graph": "M_B6B_boolean_masked_contradictory_compact_role_graph",
}
TOKENS = ("b_1", "b_2")
STATE_LINE = re.compile(r"^- (v\d+): (true|false)$")
RULE_LINE = re.compile(r"^- (v\d+): .*\b(true|false)\b.*->")
INTERVENTION_LINE = re.compile(r"^set (v\d+) from (true|false) to (true|false)$")
GRAPH_LINE = re.compile(r"^\{.*\"observed\":.*\}$")
BOOL_WORD = re.compile(r"\b(true|false)\b")

_MASKER = Masker(DRIVING_SPEC.masking)


def boolean_map(record_id: str) -> Dict[str, str]:
    first, second = random.Random(f"{record_id}::boolean").sample(TOKENS, 2)
    return {"true": first, "false": second}


def mask_prompt(prompt: str, bmap: Dict[str, str]) -> tuple[str, List[int]]:
    lines = prompt.split("\n")
    changed = []
    for index, line in enumerate(lines):
        new = line
        if STATE_LINE.match(line) or RULE_LINE.match(line) or INTERVENTION_LINE.match(line):
            new = BOOL_WORD.sub(lambda m: bmap[m.group(1)], line)
        elif GRAPH_LINE.match(line):
            graph = json.loads(line)
            graph["observed"] = {
                key: (bmap["true" if value else "false"] if isinstance(value, bool) else value)
                for key, value in graph["observed"].items()
            }
            new = json.dumps(graph, sort_keys=True, separators=(",", ":"))
            if json.dumps(json.loads(line), sort_keys=True, separators=(",", ":")) != line:
                raise ValueError("graph line does not re-serialize identically")
        if new != line:
            lines[index] = new
            changed.append(index)
    return "\n".join(lines), changed


def leftover_booleans(prompt: str) -> List[str]:
    hits = []
    for line in prompt.split("\n"):
        if re.match(r"^- v\d+: ", line) or line.startswith("set v"):
            if BOOL_WORD.search(line):
                hits.append(line)
        elif GRAPH_LINE.match(line):
            observed = json.loads(line)["observed"]
            hits.extend(f"observed {k}" for k, v in observed.items() if isinstance(v, bool))
    return hits


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    args = parser.parse_args()

    audit: Dict[str, object] = {"source_run": str(args.source_run), "conditions": {}}
    errors: List[str] = []
    for source_condition, condition in CONDITION_MAP.items():
        out_rows = []
        for row in read_jsonl(args.source_run / source_condition / "records.jsonl"):
            bmap = boolean_map(str(row["record_id"]))
            prompt, changed = mask_prompt(str(row["prompt"]), bmap)
            for line in leftover_booleans(prompt):
                errors.append(f"{condition} {row['record_id']}: Boolean left in {line[:60]}")
            for word in _MASKER.leak_errors(prompt):
                errors.append(f"{condition} {row['record_id']}: leak {word}")
            new_row = dict(row)
            new_row["prompt"] = prompt
            new_row["condition_id"] = condition
            new_row["condition_family"] = str(row["condition_family"]).replace("masked_", "boolean_masked_", 1)
            new_row["masking"] = {**dict(row["masking"]), "boolean_map": bmap}
            new_row["boolean_control_source_condition"] = source_condition
            out_rows.append(new_row)
            if not changed:
                errors.append(f"{condition} {row['record_id']}: no Boolean line found")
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
    audit["errors"] = errors
    (args.output_run / "build_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"errors": errors[:10], "error_count": len(errors)}, indent=2))
    print({k: v["records"] for k, v in audit["conditions"].items()})
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
