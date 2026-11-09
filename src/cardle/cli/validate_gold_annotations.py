"""CLI command for validating frozen gold annotations."""

from __future__ import annotations

import json

from cardle.annotations import validate_gold_directory
from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "validate-gold-annotations",
        help="Validate gold annotation JSON files against the frozen schema and manifest.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--annotations-dir",
        default="resources/annotations/pilot_gold_v1/final",
        help="Directory containing final gold annotation JSON files.",
    )
    parser.add_argument(
        "--schema",
        default="resources/schemas/cardle_gold_causal_factor_schema_v1.yaml",
        help="Gold causal factor schema file.",
    )
    parser.add_argument(
        "--manifest",
        default="resources/annotations/pilot_gold_v1/manifest.json",
        help="Frozen gold manifest path. Use an empty string to skip hash checks.",
    )
    parser.add_argument("--expected-policy-version", default="v1_front_triplet")
    parser.add_argument("--expected-annotator-id", default="00")
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    manifest_path = resolve_path(project_root, args.manifest) if args.manifest else None
    result = validate_gold_directory(
        annotations_dir=resolve_path(project_root, args.annotations_dir),
        schema_path=resolve_path(project_root, args.schema),
        manifest_path=manifest_path,
        expected_policy_version=args.expected_policy_version,
        expected_annotator_id=args.expected_annotator_id,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1
