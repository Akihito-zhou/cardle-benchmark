"""CLI command for evaluating VLM prefill outputs."""

from __future__ import annotations

import json

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.evaluation.vlm_prefill_eval import evaluate_vlm_prefill
from cardle.utils.io_utils import resolve_path


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "evaluate-vlm-prefill",
        help="Evaluate VLM visual-variable prefill against frozen gold labels.",
    )
    add_project_root_argument(parser)
    parser.add_argument(
        "--predictions",
        default=(
            "artifacts/perception/vlm_prefill/"
            "pilot_gold_v1_qwen3vl2b_v1_1.predictions.jsonl"
        ),
        help="VLM prefill JSONL path.",
    )
    parser.add_argument(
        "--gold-dir",
        default="resources/annotations/pilot_gold_v1/final",
        help="Frozen gold annotation directory.",
    )
    parser.add_argument(
        "--output",
        default=(
            "artifacts/perception/vlm_prefill/"
            "pilot_gold_v1_qwen3vl2b_v1_1.eval.json"
        ),
        help="Output evaluation JSON path.",
    )
    parser.add_argument(
        "--prediction-field",
        default="normalized_prefill",
        help="Prediction field to evaluate, usually normalized_prefill or parsed_prefill.",
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    result = evaluate_vlm_prefill(
        predictions_path=resolve_path(project_root, args.predictions),
        gold_dir=resolve_path(project_root, args.gold_dir),
        output_path=resolve_path(project_root, args.output),
        prediction_field=args.prediction_field,
    )
    compact = {
        key: result[key]
        for key in (
            "matched_samples",
            "parse_error_count",
            "scene_type_accuracy",
            "action_accuracy",
            "primary_factor_f1",
            "primary_factor_exact_accuracy",
            "variable_accuracy",
            "variable_mismatch_counts",
        )
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0
