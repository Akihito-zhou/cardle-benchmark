"""Aggregate masked Track M model evaluations into paper-facing tables.

Inputs: `eval_{label}_raw_prediction.json` files under the masked track run
directory's condition folders (produced by `evaluate-exp02-counterfactual`
with `--prediction-field raw_prediction`).

Outputs (under `current/02_exp02/tables/` by default):

- `exp02_masked_track_summary.csv`: per model/condition raw metrics with
  Wilson confidence intervals and must_change / must_keep splits.
- `exp02_masked_track_deltas.csv`: paired graph-necessity gap
  (M_B3 - M_B2a), role/gate increment (M_B3 - M_B2b), and contradiction
  drop (M_B6 - M_B3) per model, with paired bootstrap CIs and exact
  McNemar tests over common records.
- `exp02_masked_track_pair_consistency.csv`: M_B8 minimal-pair metrics;
  the primary number is the pair-consistent rate (both branch records
  answered correctly), which single-record accuracy overstates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RUN = (
    ROOT
    / "artifacts/results/formal_v2_trainval/current/02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"
)
DEFAULT_TABLES = ROOT / "artifacts/results/formal_v2_trainval/current/02_exp02/tables"

CONDITIONS = [
    "M_B2a_state_only_no_rules",
    "M_B2b_state_plus_rules",
    "M_B3_compact_role_graph",
    "M_B6_contradictory_compact_role_graph",
    "M_B8_minimal_pair_role_graph",
]

DELTA_SPECS = [
    ("graph_necessity_gap", "M_B3_compact_role_graph", "M_B2a_state_only_no_rules"),
    ("role_gate_increment", "M_B3_compact_role_graph", "M_B2b_state_plus_rules"),
    ("contradiction_drop", "M_B6_contradictory_compact_role_graph", "M_B3_compact_role_graph"),
]

PAIR_MARKER = "::minimal_pair_"

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20260610


def main() -> int:
    parser = argparse.ArgumentParser(description="Build masked Track M tables.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument(
        "--prefix", default="exp02_masked_track", help="Output table filename prefix."
    )
    parser.add_argument(
        "--condition-prefix",
        default="M_",
        help='Condition directory prefix; use "" for the unmasked hard_v2 run.',
    )
    args = parser.parse_args()

    if args.condition_prefix != "M_":
        rename = lambda name: args.condition_prefix + name.removeprefix("M_")
        CONDITIONS[:] = [rename(c) for c in CONDITIONS]
        DELTA_SPECS[:] = [
            (label, rename(cond), rename(base)) for label, cond, base in DELTA_SPECS
        ]

    run_dir = resolve(args.run_dir)
    tables_dir = resolve(args.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    evals = load_evals(run_dir)
    if not evals:
        raise SystemExit(f"no eval_*_raw_prediction.json files found under {run_dir}")

    summary_rows = build_summary_rows(evals, run_dir)
    delta_rows = build_delta_rows(evals)
    pair_rows = build_pair_rows(evals)

    write_csv(
        tables_dir / f"{args.prefix}_summary.csv",
        summary_rows,
        [
            "model",
            "condition",
            "record_count",
            "present_count",
            "parse_error_count",
            "action_accuracy",
            "action_accuracy_wilson_low",
            "action_accuracy_wilson_high",
            "effect_accuracy",
            "must_change_action_accuracy",
            "must_keep_action_accuracy",
            "causal_trace_accuracy",
            "used_graph_gate_accuracy",
            "eval_path",
        ],
    )
    write_csv(
        tables_dir / f"{args.prefix}_deltas.csv",
        delta_rows,
        [
            "model",
            "delta_name",
            "condition",
            "baseline",
            "n_common",
            "condition_accuracy",
            "baseline_accuracy",
            "delta",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "mcnemar_condition_only",
            "mcnemar_baseline_only",
            "mcnemar_exact_p",
        ],
    )
    write_csv(
        tables_dir / f"{args.prefix}_pair_consistency.csv",
        pair_rows,
        [
            "model",
            "pair_count",
            "single_record_accuracy",
            "pair_consistent_rate",
            "pair_consistent_wilson_low",
            "pair_consistent_wilson_high",
            "both_wrong_rate",
            "contextual_branch_accuracy",
            "action_relevant_branch_accuracy",
        ],
    )
    for name in ("summary", "deltas", "pair_consistency"):
        print(tables_dir / f"{args.prefix}_{name}.csv")
    return 0


def load_evals(run_dir: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    evals: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for condition in CONDITIONS:
        for path in sorted((run_dir / condition).glob("eval_*_raw_prediction.json")):
            model = path.name.removeprefix("eval_").removesuffix("_raw_prediction.json")
            data = json.loads(path.read_text(encoding="utf-8"))
            data["_path"] = str(path)
            evals[(model, condition)] = data
    return evals


def build_summary_rows(
    evals: Dict[Tuple[str, str], Dict[str, Any]], run_dir: Path
) -> List[Dict[str, Any]]:
    rows = []
    for (model, condition), data in sorted(evals.items()):
        eval_rows = list(data.get("rows", []))
        present = [r for r in eval_rows if int(r.get("prediction_present", 0)) == 1]
        n_present = len(present)
        correct = sum(int(r.get("action_correct", 0)) for r in present)
        accuracy = correct / n_present if n_present else 0.0
        low, high = wilson_interval(correct, n_present)
        rows.append(
            {
                "model": model,
                "condition": condition,
                "record_count": len(eval_rows),
                "present_count": n_present,
                "parse_error_count": data.get("parse_error_count", ""),
                "action_accuracy": fmt(accuracy),
                "action_accuracy_wilson_low": fmt(low),
                "action_accuracy_wilson_high": fmt(high),
                "effect_accuracy": fmt(rate(present, "effect_correct")),
                "must_change_action_accuracy": fmt(
                    rate(
                        [r for r in present if r.get("expected_effect") == "must_change"],
                        "action_correct",
                    )
                ),
                "must_keep_action_accuracy": fmt(
                    rate(
                        [r for r in present if r.get("expected_effect") == "must_keep"],
                        "action_correct",
                    )
                ),
                "causal_trace_accuracy": fmt(rate(present, "causal_trace_correct")),
                "used_graph_gate_accuracy": fmt(rate(present, "used_graph_gate_correct")),
                "eval_path": str(Path(data["_path"]).relative_to(ROOT)),
            }
        )
    return rows


def build_delta_rows(
    evals: Dict[Tuple[str, str], Dict[str, Any]]
) -> List[Dict[str, Any]]:
    models = sorted({model for model, _ in evals})
    rows = []
    for model in models:
        for delta_name, condition, baseline in DELTA_SPECS:
            condition_rows = rows_by_id(evals.get((model, condition)))
            baseline_rows = rows_by_id(evals.get((model, baseline)))
            common = [
                record_id
                for record_id in sorted(set(condition_rows) & set(baseline_rows))
                if int(condition_rows[record_id].get("prediction_present", 0)) == 1
                and int(baseline_rows[record_id].get("prediction_present", 0)) == 1
            ]
            if not common:
                continue
            condition_values = [
                int(condition_rows[r].get("action_correct", 0)) for r in common
            ]
            baseline_values = [
                int(baseline_rows[r].get("action_correct", 0)) for r in common
            ]
            n = len(common)
            condition_accuracy = sum(condition_values) / n
            baseline_accuracy = sum(baseline_values) / n
            ci_low, ci_high = paired_bootstrap_ci(condition_values, baseline_values)
            only_condition = sum(
                1 for c, b in zip(condition_values, baseline_values) if c == 1 and b == 0
            )
            only_baseline = sum(
                1 for c, b in zip(condition_values, baseline_values) if c == 0 and b == 1
            )
            rows.append(
                {
                    "model": model,
                    "delta_name": delta_name,
                    "condition": condition,
                    "baseline": baseline,
                    "n_common": n,
                    "condition_accuracy": fmt(condition_accuracy),
                    "baseline_accuracy": fmt(baseline_accuracy),
                    "delta": fmt(condition_accuracy - baseline_accuracy),
                    "bootstrap_ci_low": fmt(ci_low),
                    "bootstrap_ci_high": fmt(ci_high),
                    "mcnemar_condition_only": only_condition,
                    "mcnemar_baseline_only": only_baseline,
                    "mcnemar_exact_p": fmt(mcnemar_exact_p(only_condition, only_baseline)),
                }
            )
    return rows


def build_pair_rows(
    evals: Dict[Tuple[str, str], Dict[str, Any]]
) -> List[Dict[str, Any]]:
    rows = []
    for (model, condition), data in sorted(evals.items()):
        if not condition.endswith("B8_minimal_pair_role_graph"):
            continue
        pairs: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for row in data.get("rows", []):
            record_id = str(row.get("record_id", ""))
            if PAIR_MARKER not in record_id:
                continue
            base, _, pair_id = record_id.rpartition(PAIR_MARKER)
            pairs.setdefault(base, {})[pair_id] = row
        complete = {
            base: members
            for base, members in pairs.items()
            if {"contextual_only", "action_relevant"} <= set(members)
            and all(
                int(member.get("prediction_present", 0)) == 1
                for member in members.values()
            )
        }
        if not complete:
            continue
        n_pairs = len(complete)
        both = sum(
            1
            for members in complete.values()
            if int(members["contextual_only"].get("action_correct", 0)) == 1
            and int(members["action_relevant"].get("action_correct", 0)) == 1
        )
        neither = sum(
            1
            for members in complete.values()
            if int(members["contextual_only"].get("action_correct", 0)) == 0
            and int(members["action_relevant"].get("action_correct", 0)) == 0
        )
        singles = [
            int(member.get("action_correct", 0))
            for members in complete.values()
            for member in members.values()
        ]
        low, high = wilson_interval(both, n_pairs)
        rows.append(
            {
                "model": model,
                "pair_count": n_pairs,
                "single_record_accuracy": fmt(sum(singles) / len(singles)),
                "pair_consistent_rate": fmt(both / n_pairs),
                "pair_consistent_wilson_low": fmt(low),
                "pair_consistent_wilson_high": fmt(high),
                "both_wrong_rate": fmt(neither / n_pairs),
                "contextual_branch_accuracy": fmt(
                    sum(
                        int(members["contextual_only"].get("action_correct", 0))
                        for members in complete.values()
                    )
                    / n_pairs
                ),
                "action_relevant_branch_accuracy": fmt(
                    sum(
                        int(members["action_relevant"].get("action_correct", 0))
                        for members in complete.values()
                    )
                    / n_pairs
                ),
            }
        )
    return rows


def rows_by_id(data: Dict[str, Any] | None) -> Dict[str, Dict[str, Any]]:
    if not data:
        return {}
    return {str(row.get("record_id", "")): row for row in data.get("rows", [])}


def rate(rows: Sequence[Dict[str, Any]], field: str) -> float:
    if not rows:
        return 0.0
    return sum(int(row.get(field, 0)) for row in rows) / len(rows)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def paired_bootstrap_ci(
    condition_values: Sequence[int],
    baseline_values: Sequence[int],
    samples: int = BOOTSTRAP_SAMPLES,
) -> Tuple[float, float]:
    n = len(condition_values)
    rng = random.Random(BOOTSTRAP_SEED)
    deltas = []
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        c = sum(condition_values[i] for i in indices)
        b = sum(baseline_values[i] for i in indices)
        deltas.append((c - b) / n)
    deltas.sort()
    low_index = int(0.025 * (samples - 1))
    high_index = int(0.975 * (samples - 1))
    return deltas[low_index], deltas[high_index]


def mcnemar_exact_p(only_condition: int, only_baseline: int) -> float:
    """Two-sided exact binomial McNemar test."""

    n = only_condition + only_baseline
    if n == 0:
        return 1.0
    k = min(only_condition, only_baseline)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def fmt(value: float) -> str:
    return f"{value:.4f}"


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> None:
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
