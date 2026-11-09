"""CLI command for evaluating Exp02 counterfactual predictions."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.evaluation.exp02_counterfactual_metrics import evaluate_exp02_predictions
from cardle.utils.io_utils import read_jsonl, resolve_path, write_json


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "evaluate-exp02-counterfactual",
        help="Evaluate Exp02 C2/C3 counterfactual prediction JSONL files.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--references",
        required=True,
        help="Exp02 prompt/reference records JSONL path.",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Prediction JSONL path with record_id and JSON prediction output.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output metrics JSON path.",
    )
    parser.add_argument(
        "--prediction-field",
        default="auto",
        choices=("auto", "prediction", "raw_prediction", "raw_output"),
        help=(
            "Which prediction payload to score. Use raw_prediction/raw_output for "
            "strict model-output audits and prediction for schema-normalized scores."
        ),
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    references_path = resolve_path(project_root, args.references)
    predictions_path = resolve_path(project_root, args.predictions)
    output_path = resolve_path(project_root, args.output)
    summary = evaluate_exp02_predictions(
        reference_records=list(read_jsonl(references_path)),
        prediction_records=list(read_jsonl(predictions_path)),
        prediction_field=args.prediction_field,
    )
    summary["references_path"] = str(references_path)
    summary["predictions_path"] = str(predictions_path)
    write_json(output_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
