"""CLI command for Experiment 01 graph construction."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-exp01-graph-construction",
        help="Run Experiment 01 causal graph construction.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--config",
        default="configs/experiments/exp01_causal_graph_construction.yaml",
        help="Experiment config path relative to the project root.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    from cardle.experiments import Exp01GraphConstructionRunner

    project_root = resolve_project_root(args.project_root)
    runner = Exp01GraphConstructionRunner(
        project_root=project_root,
        config_path=resolve_path(project_root, args.config),
    )
    summary = runner.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
