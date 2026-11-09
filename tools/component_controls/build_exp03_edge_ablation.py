"""Build the camera-ready Exp03 edge-ablation control.

C2 supplies the current action, factor roles, and graph edges together, so
higher action agreement could come from copying the supplied action rather
than from the edges. `C2N_graph_without_edges_advice` is C2 with only the
`edges` list removed from `advice_graph`; the instructions, action contract,
factor lists, observed state, what-if change, and every scoring field stay
identical, so C2 versus C2N isolates what the edges add.

Audits (written to `build_audit.json`, any failure aborts): re-serializing the
unmodified C2 graph reproduces the prompt line byte-for-byte; the C2N prompt
differs from C2 only on that line; every C2 graph has a non-empty edge list.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
SOURCE_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/03_exp03/runs/"
    "exp03_formal_v2_trainval_gold500_revised_full_v3_1_20260606"
)
DEFAULT_OUTPUT_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/05_component_controls/exp03_edge_ablation"
)
SOURCE_CONDITION = "C2_graph_conditioned_advice"
CONTROL_CONDITION = "C2N_graph_without_edges_advice"
GRAPH_LINE = re.compile(r"^advice_graph:\n(\{.*\})$", flags=re.MULTILINE)


def dump(graph: Dict[str, object]) -> str:
    return json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    args = parser.parse_args()

    source = args.source_run / SOURCE_CONDITION / "records.jsonl"
    rows = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
    errors: List[str] = []
    out_rows = []
    for row in rows:
        prompt = str(row["prompt"])
        match = GRAPH_LINE.search(prompt)
        if not match:
            errors.append(f"{row['record_id']}: no advice_graph line")
            continue
        graph = json.loads(match.group(1))
        if dump(graph) != match.group(1):
            errors.append(f"{row['record_id']}: graph does not re-serialize identically")
        if not graph.get("edges"):
            errors.append(f"{row['record_id']}: empty edge list")
        graph.pop("edges", None)
        new_prompt = prompt[: match.start(1)] + dump(graph) + prompt[match.end(1):]
        old_lines, new_lines = prompt.split("\n"), new_prompt.split("\n")
        changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
        if len(old_lines) != len(new_lines) or len(changed) != 1:
            errors.append(f"{row['record_id']}: prompt changed outside the graph line")
        new_row = dict(row)
        new_row["prompt"] = new_prompt
        new_row["condition_id"] = CONTROL_CONDITION
        new_row["edge_control_source_condition"] = SOURCE_CONDITION
        out_rows.append(new_row)

    out_path = args.output_run / CONTROL_CONDITION / "records.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    audit = {
        "source": str(source),
        "records": len(out_rows),
        "errors": errors,
        "example_prompt": out_rows[0]["prompt"] if out_rows else "",
    }
    (args.output_run / "build_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"records": len(out_rows), "errors": errors[:10]}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
