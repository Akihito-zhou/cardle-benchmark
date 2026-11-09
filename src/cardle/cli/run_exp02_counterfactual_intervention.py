"""CLI command for Experiment 02 counterfactual intervention."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-exp02-counterfactual-intervention",
        help="Run Experiment 02 counterfactual intervention consistency.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--config",
        default="configs/experiments/exp02_counterfactual_intervention.yaml",
        help="Experiment config path relative to the project root.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    from cardle.experiments import Exp02CounterfactualInterventionRunner

    project_root = resolve_project_root(args.project_root)
    runner = Exp02CounterfactualInterventionRunner(
        project_root=project_root,
        config_path=resolve_path(project_root, args.config),
    )
    summary = runner.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
