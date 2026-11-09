"""CLI command for generating VLM-assisted candidate annotation files."""

from __future__ import annotations

import json

from cardle.annotations.assisted_review import generate_assisted_review_candidates
from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "generate-assisted-review-candidates",
        help="Generate auto-reviewed candidate annotations from draft prefills.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--drafts-dir",
        default="resources/annotations/formal_v2_trainval/drafts",
        help="Directory containing draft annotation JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default="resources/annotations/formal_v2_trainval/auto_reviewed_candidates",
        help="Directory for candidate annotation JSON files.",
    )
    parser.add_argument(
        "--vlm-predictions",
        default=(
            "artifacts/perception/vlm_prefill/formal_v2_trainval/"
            "openai_gpt54_mini_annotation_prefill_1500.predictions.jsonl"
        ),
        help="Optional VLM prefill predictions JSONL used for conflict detection.",
    )
    parser.add_argument(
        "--report-csv",
        default="artifacts/annotation_review/formal_v2_trainval/assisted_review_report.csv",
        help="CSV report for generated candidates.",
    )
    parser.add_argument(
        "--review-plan-csv",
        default="artifacts/annotation_review/formal_v2_trainval/human_review_plan.csv",
        help="CSV plan for the stratified human-confirmed gold subset.",
    )
    parser.add_argument(
        "--summary",
        default="artifacts/annotation_review/formal_v2_trainval/assisted_review_summary.json",
        help="Summary JSON path.",
    )
    parser.add_argument(
        "--target-human-gold-count",
        type=int,
        default=1500,
        help="Target size for the human-confirmed gold subset review plan.",
    )
    parser.add_argument("--auto-pass-audit-rate", type=float, default=0.10)
    parser.add_argument("--minor-conflict-review-rate", type=float, default=0.35)
    parser.add_argument("--pending-vlm-review-rate", type=float, default=0.0)
    parser.add_argument("--selection-seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    summary = generate_assisted_review_candidates(
        drafts_dir=resolve_path(project_root, args.drafts_dir),
        output_dir=resolve_path(project_root, args.output_dir),
        report_csv=resolve_path(project_root, args.report_csv),
        summary_path=resolve_path(project_root, args.summary),
        review_plan_csv=resolve_path(project_root, args.review_plan_csv)
        if args.review_plan_csv
        else None,
        vlm_predictions_path=(
            resolve_path(project_root, args.vlm_predictions) if args.vlm_predictions else None
        ),
        target_human_gold_count=args.target_human_gold_count,
        auto_pass_audit_rate=args.auto_pass_audit_rate,
        minor_conflict_review_rate=args.minor_conflict_review_rate,
        pending_vlm_review_rate=args.pending_vlm_review_rate,
        selection_seed=args.selection_seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
