"""CLI command for deterministic CARDLE metric computation."""

from __future__ import annotations

import json
from pathlib import Path

from cardle.evaluation.compute_metrics import run_metric_evaluation


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "compute-metrics",
        help="Compute deterministic CARDLE metrics for JSON/JSONL predictions.",
    )
    parser.add_argument("--input", required=True, help="Path to JSON/JSONL input.")
    parser.add_argument("--output", required=True, help="Path to summary JSON output.")
    parser.add_argument(
        "--diagnostics",
        default="",
        help="Optional path to JSONL diagnostics output.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    diagnostics_path = Path(args.diagnostics) if args.diagnostics else None
    result = run_metric_evaluation(
        input_path=Path(args.input),
        output_path=Path(args.output),
        diagnostics_path=diagnostics_path,
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0
