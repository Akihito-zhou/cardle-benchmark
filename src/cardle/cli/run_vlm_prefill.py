"""CLI command for front-triplet VLM visual-variable prefill."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.perception import run_vlm_prefill
from cardle.perception.backends import BACKEND_CHOICES, BACKEND_SPECS
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-vlm-prefill",
        help="Run front-triplet VLM prefill for visual causal variables.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--annotations-dir",
        default="resources/annotations/pilot_gold_v1/final",
        help="Annotation directory used to obtain pilot sample image paths.",
    )
    parser.add_argument(
        "--records",
        default="",
        help="Optional exp records JSONL path used to obtain image paths.",
    )
    parser.add_argument(
        "--review-export",
        default="",
        help="Optional human-review export JSONL used to filter samples before offset/limit.",
    )
    parser.add_argument(
        "--review-subset",
        choices=("todo", "gold", "all"),
        default="todo",
        help="Subset to select from --review-export.",
    )
    parser.add_argument(
        "--sample-ids-file",
        default="",
        help="Optional newline-delimited sample_id file used to filter samples before offset/limit.",
    )
    parser.add_argument(
        "--output",
        default=(
            "artifacts/perception/vlm_prefill/"
            "pilot_gold_v1_dry_run_io_check_latest.predictions.jsonl"
        ),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default="dry_run",
        help="Prefill backend. Use dry_run to verify IO before model inference.",
    )
    parser.add_argument(
        "--model-name",
        default="",
        help=(
            "Optional Hugging Face model id. If omitted, the selected backend default "
            "is used: "
            + ", ".join(
                f"{name}={spec.default_model_name}"
                for name, spec in BACKEND_SPECS.items()
            )
        ),
    )
    parser.add_argument("--offset", type=int, default=0, help="Optional sample offset.")
    parser.add_argument("--limit", type=int, default=0, help="Optional sample limit.")
    parser.add_argument("--max-new-tokens", type=int, default=1200)
    parser.add_argument(
        "--prompt-template",
        default="",
        help=(
            "Prompt template selector or path. Omit for v2. Valid named "
            "templates are v1, v2, and v3."
        ),
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    annotations_dir = (
        resolve_path(project_root, args.annotations_dir)
        if args.annotations_dir
        else None
    )
    records_path = resolve_path(project_root, args.records) if args.records else None
    review_export_path = (
        resolve_path(project_root, args.review_export)
        if args.review_export
        else None
    )
    sample_ids_file = (
        resolve_path(project_root, args.sample_ids_file)
        if args.sample_ids_file
        else None
    )
    records = run_vlm_prefill(
        project_root=project_root,
        annotations_dir=annotations_dir,
        records_path=records_path,
        review_export_path=review_export_path,
        review_subset=args.review_subset,
        sample_ids_file=sample_ids_file,
        output_path=resolve_path(project_root, args.output),
        backend=args.backend,
        model_name=args.model_name,
        offset=args.offset,
        limit=args.limit or None,
        max_new_tokens=args.max_new_tokens,
        prompt_template_path=args.prompt_template or None,
    )
    print(
        json.dumps(
            {
                "output": str(resolve_path(project_root, args.output)),
                "backend": args.backend,
                "model_name": records[0]["model_name"] if records else args.model_name,
                "record_count": len(records),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0
