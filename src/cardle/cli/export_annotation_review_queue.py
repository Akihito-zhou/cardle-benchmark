"""CLI command for exporting draft annotations as a human review queue."""

from __future__ import annotations

import json

from cardle.annotations.review_export import export_annotation_review_queue
from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "export-annotation-review-queue",
        help="Export draft annotation JSON files to CSV/JSONL for human review.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--drafts-dir",
        default="resources/annotations/formal_v2_trainval/drafts",
        help="Directory containing draft annotation JSON files.",
    )
    parser.add_argument(
        "--output-csv",
        default="artifacts/annotation_review/formal_v2_trainval/review_queue.csv",
        help="Flat CSV review queue output path.",
    )
    parser.add_argument(
        "--output-jsonl",
        default="artifacts/annotation_review/formal_v2_trainval/review_queue.jsonl",
        help="JSONL review queue output path. Use an empty string to skip.",
    )
    parser.add_argument(
        "--summary",
        default="artifacts/annotation_review/formal_v2_trainval/review_summary.json",
        help="Review progress summary JSON path. Use an empty string to skip.",
    )
    parser.add_argument(
        "--schema",
        default="resources/schemas/cardle_gold_causal_factor_schema_v1.yaml",
        help="Gold annotation schema used for freeze-readiness prechecks.",
    )
    parser.add_argument("--expected-policy-version", default="v1_front_triplet")
    parser.add_argument("--expected-annotator-id", default="00")
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    summary = export_annotation_review_queue(
        drafts_dir=resolve_path(project_root, args.drafts_dir),
        output_csv=resolve_path(project_root, args.output_csv),
        output_jsonl=resolve_path(project_root, args.output_jsonl) if args.output_jsonl else None,
        summary_path=resolve_path(project_root, args.summary) if args.summary else None,
        schema_path=resolve_path(project_root, args.schema) if args.schema else None,
        project_root=project_root,
        expected_policy_version=args.expected_policy_version,
        expected_annotator_id=args.expected_annotator_id,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
