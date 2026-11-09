"""CLI command for freezing reviewed draft annotations as gold labels."""

from __future__ import annotations

import json

from cardle.annotations import freeze_reviewed_gold_annotations
from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "freeze-gold-annotations",
        help="Freeze reviewed annotation drafts into a versioned gold directory.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--drafts-dir",
        default="resources/annotations/pilot_v1/drafts",
        help="Directory containing reviewed draft annotation JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default="resources/annotations/pilot_gold_v1",
        help="Frozen gold annotation output directory.",
    )
    parser.add_argument(
        "--schema",
        default="resources/schemas/cardle_gold_causal_factor_schema_v1.yaml",
        help="Gold causal factor schema file.",
    )
    parser.add_argument(
        "--source-manifest",
        default="resources/annotations/pilot_v1/manifest.json",
        help="Optional source pilot manifest path.",
    )
    parser.add_argument("--gold-id", default="pilot_gold_v1", help="Frozen gold version id.")
    parser.add_argument("--expected-policy-version", default="v1_front_triplet")
    parser.add_argument("--expected-annotator-id", default="00")
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    manifest = freeze_reviewed_gold_annotations(
        drafts_dir=resolve_path(project_root, args.drafts_dir),
        output_dir=resolve_path(project_root, args.output_dir),
        schema_path=resolve_path(project_root, args.schema),
        source_manifest_path=resolve_path(project_root, args.source_manifest),
        gold_id=args.gold_id,
        expected_policy_version=args.expected_policy_version,
        expected_annotator_id=args.expected_annotator_id,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0
