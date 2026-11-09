"""CLI command for local setup smoke testing."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "verify-setup",
        help="Verify the local CARDLE setup with a smoke test.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--config",
        default="configs/local/project_paths.local.yaml",
        help="Path to the local project path config.",
    )
    parser.add_argument(
        "--split-file",
        default="resources/splits/nuscenes_seed2026.splits.json",
        help="Expected split file path.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    from cardle.setup import verify_local_setup

    project_root = resolve_project_root(args.project_root)
    summary = verify_local_setup(
        project_root=project_root,
        config_path=resolve_path(project_root, args.config),
        split_file=resolve_path(project_root, args.split_file),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
