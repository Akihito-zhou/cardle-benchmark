"""CLI command for generating draft gold-annotation pilot subsets."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "generate-pilot-annotations",
        help="Generate a pilot subset of draft gold annotation files.",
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
        default="resources/annotations/pilot_v1",
        help="Directory where draft annotation files will be written.",
    )
    parser.add_argument(
        "--samples-per-scene-type",
        type=int,
        default=3,
        help="Maximum number of pilot samples per inferred scene type.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Seed used when selecting a diverse pilot subset.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    from cardle.annotations import generate_pilot_annotation_subset

    project_root = resolve_project_root(args.project_root)
    manifest = generate_pilot_annotation_subset(
        project_root=project_root,
        experiment_config_path=resolve_path(project_root, args.experiment_config),
        schema_path=resolve_path(project_root, args.schema),
        template_path=resolve_path(project_root, args.template),
        output_dir=resolve_path(project_root, args.output_dir),
        samples_per_scene_type=args.samples_per_scene_type,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0
