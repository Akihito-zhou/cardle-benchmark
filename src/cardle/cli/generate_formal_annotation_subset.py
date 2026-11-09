"""CLI command for generating quota-based formal annotation drafts."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "generate-formal-annotations",
        help="Generate quota-based formal draft gold annotation files.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--experiment-config",
        default="configs/experiments/exp01_causal_graph_construction.yaml",
        help="Experiment config used to prefill adapter, graph, and intervention settings.",
    )
    parser.add_argument(
        "--schema",
        default="resources/schemas/cardle_gold_causal_factor_schema_v1.yaml",
        help="Gold causal factor schema file.",
    )
    parser.add_argument(
        "--template",
        default="resources/annotations/pilot_gold_annotation_template.json",
        help="Annotation template JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default="resources/annotations/formal_v1",
        help="Directory where formal draft annotation files will be written.",
    )
    parser.add_argument(
        "--pilot-gold-dir",
        default="resources/annotations/pilot_gold_v1/final",
        help="Optional pilot gold directory used only for weak scene-level sampling hints.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=50,
        help="Number of formal draft samples to select.",
    )
    parser.add_argument(
        "--samples-per-scene",
        type=int,
        default=0,
        help="Samples per scene to enumerate before selection. 0 means all samples.",
    )
    parser.add_argument(
        "--max-samples-per-scene",
        type=int,
        default=6,
        help="Soft cap during selection. 0 disables the cap.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Seed used when selecting the formal subset.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    from cardle.annotations import generate_formal_annotation_subset

    project_root = resolve_project_root(args.project_root)
    pilot_gold_dir = resolve_path(project_root, args.pilot_gold_dir) if args.pilot_gold_dir else None
    manifest = generate_formal_annotation_subset(
        project_root=project_root,
        experiment_config_path=resolve_path(project_root, args.experiment_config),
        schema_path=resolve_path(project_root, args.schema),
        template_path=resolve_path(project_root, args.template),
        output_dir=resolve_path(project_root, args.output_dir),
        target_count=args.target_count,
        seed=args.seed,
        samples_per_scene=args.samples_per_scene,
        max_samples_per_scene=args.max_samples_per_scene,
        pilot_gold_dir=pilot_gold_dir,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0
