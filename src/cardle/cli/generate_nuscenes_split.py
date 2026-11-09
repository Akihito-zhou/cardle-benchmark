"""CLI command for deterministic nuScenes split generation."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "generate-nuscenes-split",
        help="Generate the deterministic scene-level nuScenes split file.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--config",
        default="configs/local/project_paths.local.yaml",
        help="Path to the local project path config.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test ratio.")
    parser.add_argument(
        "--output",
        default="resources/splits/nuscenes_seed2026.splits.json",
        help="Output JSON split file.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    from cardle.setup import generate_nuscenes_split

    project_root = resolve_project_root(args.project_root)
    payload = generate_nuscenes_split(
        project_root=project_root,
        config_path=resolve_path(project_root, args.config),
        output_path=resolve_path(project_root, args.output),
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(json.dumps(payload["counts"], ensure_ascii=False, indent=2))
    print(f"Saved split file to {resolve_path(project_root, args.output)}")
    return 0
