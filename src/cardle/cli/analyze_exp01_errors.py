"""CLI command for Experiment 01 pilot error analysis."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.evaluation.exp01_error_analysis import analyze_exp01_errors
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "analyze-exp01-errors",
        help="Analyze exp01 graph-construction errors against frozen gold labels.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--records",
        default=(
            "artifacts/runs/exp01_qwen3vl2b/A0_structured_graph/"
            "records.jsonl"
        ),
        help="Exp01 variant records JSONL path.",
    )
    parser.add_argument(
        "--gold-dir",
        default="resources/annotations/pilot_gold_v1/final",
        help="Frozen gold annotation directory.",
    )
    parser.add_argument(
        "--output-json",
        default=(
            "artifacts/runs/exp01_qwen3vl2b/A0_structured_graph/"
            "error_analysis.json"
        ),
        help="Output JSON analysis path.",
    )
    parser.add_argument(
        "--output-md",
        default=(
            "artifacts/runs/exp01_qwen3vl2b/A0_structured_graph/"
            "error_analysis.md"
        ),
        help="Output Markdown analysis path. Use an empty string to skip.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    output_md = resolve_path(project_root, args.output_md) if args.output_md else None
    analysis = analyze_exp01_errors(
        records_path=resolve_path(project_root, args.records),
        gold_dir=resolve_path(project_root, args.gold_dir),
        output_json=resolve_path(project_root, args.output_json),
        output_markdown=output_md,
    )
    print(json.dumps({k: analysis[k] for k in _SUMMARY_KEYS}, ensure_ascii=False, indent=2))
    return 0


_SUMMARY_KEYS = [
    "matched_gold_records",
    "error_tag_counts",
    "variable_mismatch_counts",
    "primary_missing_counts",
    "primary_spurious_counts",
    "recommendations",
]
