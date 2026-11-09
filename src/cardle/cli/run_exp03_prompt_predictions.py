"""CLI command for running Exp03 exported prompt records with an HF model."""

from __future__ import annotations

import json
from typing import Dict

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.cli.run_exp02_prompt_predictions import HFTextPromptPredictor
from cardle.perception.parsing import parse_json_object
from cardle.utils.io_utils import read_jsonl, resolve_path, write_jsonl


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-exp03-prompt-predictions",
        help="Run Exp03 exported prompt records and write predictions.jsonl.",
    )
    add_project_root_argument(parser)
    parser.add_argument("--records", required=True, help="Exp03 prompt records JSONL path.")
    parser.add_argument("--output", required=True, help="Output predictions JSONL path.")
    parser.add_argument(
        "--model-name",
        default="OpenGVLab/InternVL3_5-8B-HF",
        help="Hugging Face model id for text-only prompt generation.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional record limit.")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    records_path = resolve_path(project_root, args.records)
    output_path = resolve_path(project_root, args.output)
    records = read_jsonl(records_path)
    if args.limit:
        records = records[: args.limit]

    predictor = HFTextPromptPredictor(
        model_name=args.model_name,
        max_new_tokens=args.max_new_tokens,
    )
    predictions = []
    for index, record in enumerate(records, start=1):
        prompt = build_exp03_prompt(str(record.get("prompt", "")).strip())
        if not prompt:
            predictions.append(
                {
                    "record_id": str(record.get("record_id", "")),
                    "prediction": {},
                    "raw_prediction": {},
                    "raw_output": "",
                    "parse_error": "missing_prompt",
                }
            )
            continue
        raw_output = predictor.generate(prompt)
        parsed, parse_error = parse_json_object(raw_output)
        predictions.append(
            {
                "record_id": str(record["record_id"]),
                "model_name": args.model_name,
                "prediction": normalize_exp03_prediction(parsed),
                "raw_prediction": parsed,
                "raw_output": raw_output,
                "parse_error": parse_error,
            }
        )
        print(
            json.dumps(
                {
                    "index": index,
                    "total": len(records),
                    "record_id": str(record["record_id"]),
                    "parse_error": parse_error,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    write_jsonl(output_path, predictions)
    print(
        json.dumps(
            {
                "records": str(records_path),
                "output": str(output_path),
                "model_name": args.model_name,
                "record_count": len(predictions),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_exp03_prompt(prompt: str) -> str:
    if not prompt:
        return ""
    return (
        prompt.rstrip()
        + "\n\n"
        + "Answer with exactly one valid JSON object and no markdown. "
        + "The first character must be { and the final character must be }. "
        + "Use exactly these top-level keys when the prompt schema requests them: "
        + "driver_advice_text, advice_text, mentioned_action, "
        + "mentioned_primary_factors, mentioned_contextual_factors, causal_chain, "
        + "causal_reasoning_steps, counterfactual_sentence, engineer_trace_sentence, "
        + "unsupported_factors, layer_localization, layer_localization_rationale. "
        + "Keep every list short. advice_text and driver_advice_text must be complete "
        + "natural-language sentences of at least 8 words, must include the recommended "
        + "action, and must not be only go, stop, or yield. Human-facing advice must not "
        + "include schema tokens such as expected_cf_action, expected_effect, must_change, "
        + "or must_keep; those tokens are allowed only in engineer_trace_sentence when "
        + "the prompt explicitly asks for an audit trace sentence. "
        + "Human-facing advice must describe only the current observed scene and the "
        + "current recommended action; it must not describe a candidate what-if change, "
        + "counterfactual target value, or future state. Do not use if, would, could, "
        + "might, changed, increased, decreased, reducing, from ... to ..., or until "
        + "it turns in advice_text or driver_advice_text. Put all what-if wording only "
        + "in counterfactual_sentence or engineer_trace_sentence. "
        + "causal_chain must use exact variable/node names from the input and must include "
        + "ego_action as the final decision node when ego_action is provided or expected. "
        + "layer_localization may be scene_state, primary_factor, contextual_factor, "
        + "graph_topology, counterfactual_trace, advice_language, action_decision, or "
        + "causal_chain. "
        + "unsupported_factors must be [] unless your advice uses a variable or node "
        + "that is absent from the provided input; do not list unused input variables "
        + "or action labels such as go, stop, or yield."
    )


def normalize_exp03_prediction(prediction: Dict[str, object]) -> Dict[str, object]:
    """Keep generation output narrow and stable for downstream scoring."""

    normalized = dict(prediction or {})
    if "driver_advice_text" in normalized and "advice_text" not in normalized:
        normalized["advice_text"] = normalized["driver_advice_text"]
    if "advice_text" in normalized and "driver_advice_text" not in normalized:
        normalized["driver_advice_text"] = normalized["advice_text"]
    if "engineer_trace_sentence" not in normalized:
        normalized["engineer_trace_sentence"] = ""
    for key in (
        "mentioned_primary_factors",
        "mentioned_contextual_factors",
        "causal_chain",
        "causal_reasoning_steps",
        "unsupported_factors",
    ):
        value = normalized.get(key, [])
        if value is None:
            normalized[key] = []
        elif isinstance(value, list):
            normalized[key] = [str(item) for item in value]
        elif isinstance(value, str):
            normalized[key] = [item.strip() for item in value.split(",") if item.strip()]
        else:
            normalized[key] = [str(value)]
    return normalized
