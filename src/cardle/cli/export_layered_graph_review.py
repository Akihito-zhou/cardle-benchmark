"""CLI command for exporting layered causal graph review reports."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.evaluation.layered_graph_review import export_layered_graph_review
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "export-layered-graph-review",
        help="Export a human-review report for layered causal graph records.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--records",
        default=(
            "artifacts/runs/exp01_qwen3vl2b/A0_perception_prefill/"
            "records.jsonl"
        ),
        help="Exp01 layered graph records JSONL path.",
    )
    parser.add_argument(
        "--gold-dir",
        default="resources/annotations/pilot_gold_v1/final",
        help="Frozen gold annotation directory.",
    )
    parser.add_argument(
        "--output-json",
        default=(
            "artifacts/runs/exp01_qwen3vl2b/A0_perception_prefill/"
            "layered_graph_review.json"
        ),
        help="Output JSON review path.",
    )
    parser.add_argument(
        "--output-md",
        default=(
            "artifacts/runs/exp01_qwen3vl2b/A0_perception_prefill/"
            "layered_graph_review.md"
        ),
        help="Output Markdown review path. Use an empty string to skip.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    output_md = resolve_path(project_root, args.output_md) if args.output_md else None
    review = export_layered_graph_review(
        records_path=resolve_path(project_root, args.records),
        gold_dir=resolve_path(project_root, args.gold_dir),
        output_json=resolve_path(project_root, args.output_json),
        output_markdown=output_md,
    )
    summary = {
        "reviewed_gold_records": review["reviewed_gold_records"],
        "review_flag_counts": review["review_flag_counts"],
        "node_layer_counts": review["node_layer_counts"],
        "edge_transition_counts": review["edge_transition_counts"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
