"""CLI command for attaching structured priors to annotation drafts."""

from __future__ import annotations

import json

from cardle.annotations.structured_prior import enrich_annotation_structured_prior
from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "enrich-annotation-structured-prior",
        help="Backfill nuScenes structured object priors into draft annotations.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--drafts-dir",
        default="resources/annotations/formal_v2_trainval/drafts",
        help="Directory containing draft annotation JSON files.",
    )
    parser.add_argument(
        "--experiment-config",
        default="configs/experiments/exp01_graph_construction_formal_gold_v2_trainval.yaml",
        help="Experiment config used to build the nuScenes adapter.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    summary = enrich_annotation_structured_prior(
        project_root=project_root,
        drafts_dir=resolve_path(project_root, args.drafts_dir),
        experiment_config_path=resolve_path(project_root, args.experiment_config),
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
