"""CLI command for running Exp02 exported prompt records with an HF model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

from cardle.cli.common import add_project_root_argument, resolve_project_root
from cardle.evaluation.exp02_counterfactual_metrics import parse_prediction_payload
from cardle.perception.parsing import parse_json_object
from cardle.utils.io_utils import read_jsonl, resolve_path, write_jsonl


def register_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-exp02-prompt-predictions",
        help="Run Exp02 C2/C3 exported prompt records and write predictions.jsonl.",
    )
    add_project_root_argument(parser)
    parser.add_argument("--records", required=True, help="Exp02 prompt records JSONL path.")
    parser.add_argument("--output", required=True, help="Output predictions JSONL path.")
    parser.add_argument(
        "--model-name",
        default="OpenGVLab/InternVL3_5-8B-HF",
        help="Hugging Face model id for text-only prompt generation.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional record limit.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "hf_image_text", "internvl_chat"],
        help=(
            "Generation backend. 'auto' selects internvl_chat for repos whose "
            "config model_type is internvl_chat (legacy OpenGVLab remote-code "
            "format, e.g. DriveLMM-o1) and hf_image_text otherwise."
        ),
    )
    parser.set_defaults(handler=run)


def run(args) -> int:
    project_root = resolve_project_root(args.project_root)
    records_path = resolve_path(project_root, args.records)
    output_path = resolve_path(project_root, args.output)
    records = read_jsonl(records_path)
    if args.limit:
        records = records[: args.limit]

    backend = args.backend
    if backend == "auto":
        backend = detect_prompt_backend(args.model_name)
    predictor_cls = (
        InternVLChatPromptPredictor if backend == "internvl_chat" else HFTextPromptPredictor
    )
    predictor = predictor_cls(
        model_name=args.model_name,
        max_new_tokens=args.max_new_tokens,
    )
    predictions = []
    for index, record in enumerate(records, start=1):
        prompt = str(record.get("prompt", "")).strip()
        if not prompt:
            predictions.append(
                {
                    "record_id": str(record.get("record_id", "")),
                    "prediction": {},
                    "raw_output": "",
                    "parse_error": "missing_prompt",
                }
            )
            continue

        raw_output = predictor.generate(build_exp02_prompt(prompt, record))
        parsed, parse_error = parse_json_object(raw_output)
        raw_prediction = parsed if parsed is not None else {}
        prediction, normalized_parse_error = normalize_exp02_prompt_prediction(
            record=record,
            prediction=raw_prediction,
            raw_output=raw_output,
        )
        parse_error = parse_error or normalized_parse_error
        predictions.append(
            {
                "record_id": str(record["record_id"]),
                "model_name": args.model_name,
                "prediction": prediction,
                "raw_prediction": raw_prediction,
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


def build_exp02_prompt(prompt: str, record: Dict[str, object] | None = None) -> str:
    """Append a strict answer contract to exported Exp02 prompts.

    The contract must match the record's vocabulary. Masked-track records
    (identified by their `masking` key) get a vocabulary-neutral contract;
    appending the legacy semantic contract to a masked prompt would leak
    the go/stop/yield action names and driving vocabulary and contradict
    the masked output schema. Records using the collapsed consequence
    vocabulary keep semantic actions but drop the legacy consequence list.
    Legacy records get the original contract text unchanged.
    """

    record = record or {}
    condition_family = str(record.get("condition_family", ""))
    cot_style = "cot" in condition_family or "fewshot" in condition_family
    if isinstance(record.get("masking"), dict):
        # The flat role-annotation control carries the same gate fields as
        # text lines; its contract names that object instead of the graph.
        # The edge-encoded control has no gate field: a path is the gate.
        if "\nflat_role_annotations:\n" in prompt:
            package_name = "flat_role_annotations"
        elif "\nedge_graph:\n" in prompt:
            package_name = "edge_graph"
        else:
            package_name = "compact_causal_role_graph"
        return prompt.rstrip() + "\n\n" + masked_answer_contract(cot_style, package_name)
    if "Allowed pred_consequence_type values: action_changing, context_only." in prompt:
        return prompt.rstrip() + "\n\n" + collapsed_consequence_contract()
    return (
        prompt.rstrip()
        + "\n\n"
        + "Answer with exactly one JSON object using this schema and no markdown:\n"
        + "{\n"
        + '  "pred_cf_action": "go|stop|yield",\n'
        + '  "pred_effect": "must_change|must_keep|invalid",\n'
        + '  "pred_consequence_type": "right_of_way_violation|right_of_way_clearance|traffic_sign_constraint|traffic_sign_clearance|pedestrian_conflict|pedestrian_conflict_removed|pedestrian_context|front_blockage|front_blockage_removed|maneuver_space_constraint|maneuver_space_clearance|traffic_pressure|two_wheeler_context|drivable_space_risk|contextual_change",\n'
        + '  "changed_factors": ["variable_name"],\n'
        + '  "preserved_factors": ["variable_name"],\n'
        + '  "rationale": "short explanation grounded in the intervention",\n'
        + '  "used_graph_gate": "can_change|must_keep|not_provided",\n'
        + '  "used_nodes": ["variable_name"],\n'
        + '  "used_edges": ["source_variable->target_variable"],\n'
        + '  "ignored_distractors": ["variable_name"],\n'
        + '  "causal_decision_rule": "graph_gate_overrides_commonsense|action_rule_applied|state_only_inference|unknown"\n'
        + "}\n"
        + "Do not return the full scene state. pred_cf_action is the ego_action after "
        + "the intervention. pred_effect is the ego-action effect, not whether any "
        + "scene variable changed: it is must_change only when pred_cf_action differs "
        + "from the factual action in the prompt; otherwise it is must_keep. "
        + "changed_factors must include the intervened variable and must include ego_action "
        + "exactly when the ego action changes. preserved_factors must not overlap with "
        + "changed_factors. pred_consequence_type must choose the causal/safety consequence "
        + "category named in the prompt's allowed values. If the prompt contains "
        + "lite_causal_role_summary, follow action_gate as a hard closed-world graph "
        + "gate: when action_gate is must_keep, pred_cf_action must equal the factual "
        + "action and pred_effect must be must_keep; when action_gate is can_change, "
        + "apply only the candidate intervention and relevant action rule. If the prompt contains "
        + "compact_causal_role_graph, follow gate.can_change_ego_action as a hard "
        + "closed-world causal gate: when it is false, pred_cf_action must equal "
        + "the factual action and pred_effect must be must_keep, even if ordinary "
        + "driving commonsense or action_rules suggest risk. If it is true, recompute "
        + "ego_action using only graph-action-relevant intervened variables and "
        + "action_rules. If the prompt contains causal_role_graph, follow its "
        + "variable_roles and action_relevance_after_direct_intervention as a "
        + "closed-world causal gate; contextual_only interventions should not change "
        + "ego_action by themselves. For graph prompts, set used_graph_gate to the "
        + "gate you followed and list the graph nodes/edges used for the decision. "
        + "For state-only prompts, set used_graph_gate to not_provided."
    )


def masked_answer_contract(
    cot_style: bool, package_name: str = "compact_causal_role_graph"
) -> str:
    """Vocabulary-neutral contract for masked-track records."""

    if cot_style:
        lead = (
            "After your step-by-step reasoning (plain sentences, no LaTeX notation "
            "or backslashes), end your response with exactly one "
            "JSON object using this schema and no markdown:\n"
        )
    else:
        lead = "Answer with exactly one JSON object using this schema and no markdown:\n"
    return (
        lead
        + "{\n"
        + '  "pred_cf_action": "act_1|act_2|act_3",\n'
        + '  "pred_effect": "must_change|must_keep|invalid",\n'
        + '  "pred_consequence_type": "action_changing|context_only",\n'
        + '  "changed_factors": ["variable_name"],\n'
        + '  "preserved_factors": ["variable_name"],\n'
        + '  "rationale": "short explanation grounded in the intervention",\n'
        + '  "used_graph_gate": "can_change|must_keep|not_provided",\n'
        + '  "used_nodes": ["variable_name"],\n'
        + '  "used_edges": ["source_variable->target_variable"],\n'
        + '  "ignored_distractors": ["variable_name"],\n'
        + '  "causal_decision_rule": "graph_gate_overrides_commonsense|action_rule_applied|state_only_inference|unknown"\n'
        + "}\n"
        + "Do not return the full system state. pred_cf_action is the ego_action after "
        + "the intervention. pred_effect is the ego_action effect, not whether any "
        + "state variable changed: it is must_change only when pred_cf_action differs "
        + "from the factual action in the prompt; otherwise it is must_keep. "
        + "changed_factors must include the intervened variable and must include ego_action "
        + "exactly when the ego action changes. preserved_factors must not overlap with "
        + "changed_factors. pred_consequence_type must be action_changing when "
        + "pred_cf_action differs from the factual action and context_only when it does not. "
        + gate_clause(package_name)
        + "For graph prompts, set used_graph_gate to the gate you followed and "
        + "list the graph nodes/edges used for the decision. "
        + "For state-only prompts, set used_graph_gate to not_provided."
    )


def gate_clause(package_name: str) -> str:
    """Hard-gate sentence of the masked contract for the supplied package."""

    if package_name == "edge_graph":
        return (
            "If the prompt contains edge_graph, treat a directed path from the intervened "
            "variable to ego_action as a hard closed-world causal gate: when there is no such "
            "path, pred_cf_action must equal the factual action and pred_effect must be "
            "must_keep, even if the supplied rules or your prior expectations suggest a change. "
            "If there is one, recompute ego_action using only variables with a directed path "
            "to ego_action and the supplied action rules. "
        )
    return (
        f"If the prompt contains {package_name}, follow gate.can_change_ego_action "
        "as a hard closed-world causal gate: when it is false, pred_cf_action must equal "
        "the factual action and pred_effect must be must_keep, even if the supplied rules "
        "or your prior expectations suggest a change. If it is true, recompute "
        "ego_action using only graph-action-relevant intervened variables and the supplied "
        "action rules. "
    )


def collapsed_consequence_contract() -> str:
    """Semantic-action contract for records using the collapsed consequence vocabulary."""

    return (
        "Answer with exactly one JSON object using this schema and no markdown:\n"
        + "{\n"
        + '  "pred_cf_action": "go|stop|yield",\n'
        + '  "pred_effect": "must_change|must_keep|invalid",\n'
        + '  "pred_consequence_type": "action_changing|context_only",\n'
        + '  "changed_factors": ["variable_name"],\n'
        + '  "preserved_factors": ["variable_name"],\n'
        + '  "rationale": "short explanation grounded in the intervention",\n'
        + '  "used_graph_gate": "can_change|must_keep|not_provided",\n'
        + '  "used_nodes": ["variable_name"],\n'
        + '  "used_edges": ["source_variable->target_variable"],\n'
        + '  "ignored_distractors": ["variable_name"],\n'
        + '  "causal_decision_rule": "graph_gate_overrides_commonsense|action_rule_applied|state_only_inference|unknown"\n'
        + "}\n"
        + "Do not return the full scene state. pred_cf_action is the ego_action after "
        + "the intervention. pred_effect is the ego-action effect, not whether any "
        + "scene variable changed: it is must_change only when pred_cf_action differs "
        + "from the factual action in the prompt; otherwise it is must_keep. "
        + "changed_factors must include the intervened variable and must include ego_action "
        + "exactly when the ego action changes. preserved_factors must not overlap with "
        + "changed_factors. pred_consequence_type must be action_changing when "
        + "pred_cf_action differs from the factual action and context_only when it does not. "
        + "If the prompt contains compact_causal_role_graph, follow gate.can_change_ego_action "
        + "as a hard closed-world causal gate: when it is false, pred_cf_action must equal "
        + "the factual action and pred_effect must be must_keep. If it is true, recompute "
        + "ego_action using the supplied action rules exactly as written, even where they "
        + "differ from real-world driving conventions, applied to the graph-action-relevant "
        + "intervened variables. Set used_graph_gate to the gate you followed and "
        + "list the graph nodes/edges used for the decision."
    )


def normalize_exp02_prompt_prediction(
    record: Dict[str, object],
    prediction: Dict[str, object],
    raw_output: str,
) -> Tuple[Dict[str, object], str]:
    """Normalize schema outputs and derive fields from scene-state outputs."""

    if prediction:
        normalized = parse_prediction_payload({"prediction": prediction})
        if _has_exp02_schema_fields(normalized):
            return enforce_exp02_schema_consistency(record, normalized), ""
        derived = derive_prediction_from_scene_state(record, prediction)
        if derived:
            return enforce_exp02_schema_consistency(record, derived), ""

    normalized = parse_prediction_payload({"text": raw_output})
    if _has_exp02_schema_fields(normalized):
        return enforce_exp02_schema_consistency(record, normalized), ""
    return normalized, "missing_exp02_schema"


def enforce_exp02_schema_consistency(
    record: Dict[str, object],
    prediction: Dict[str, object],
) -> Dict[str, object]:
    """Apply the Exp02 schema contract to logically dependent fields."""

    normalized = dict(prediction)
    pred_action = str(normalized.get("pred_cf_action", "")).strip().lower()
    factual_action = str(record.get("factual_action", "")).strip().lower()
    if pred_action and factual_action:
        action_changed = pred_action != factual_action
        normalized["pred_effect"] = "must_change" if action_changed else "must_keep"
        changed_factors = set(str(item) for item in normalized.get("changed_factors", []) or [])
        if action_changed:
            changed_factors.add("ego_action")
        else:
            changed_factors.discard("ego_action")
        intervention = record.get("intervention", {})
        if isinstance(intervention, dict):
            variable_name = str(intervention.get("variable_name", "")).strip()
            if variable_name:
                changed_factors.add(variable_name)
        normalized["changed_factors"] = sorted(changed_factors)
        preserved_factors = [
            str(item)
            for item in normalized.get("preserved_factors", []) or []
            if str(item) not in changed_factors
        ]
        normalized["preserved_factors"] = sorted(set(preserved_factors))
    return normalized


def derive_prediction_from_scene_state(
    record: Dict[str, object],
    prediction: Dict[str, object],
) -> Dict[str, object]:
    """Convert a model-emitted counterfactual scene state into Exp02 fields."""

    if "ego_action" not in prediction:
        return {}

    source_state = record.get("source_state", {})
    if not isinstance(source_state, dict):
        source_state = {}

    pred_action = str(prediction.get("ego_action", "")).strip().lower()
    factual_action = str(record.get("factual_action", "")).strip().lower()
    changed_factors = []
    preserved_factors = []
    for key, source_value in source_state.items():
        if key not in prediction:
            continue
        if _values_equal(source_value, prediction[key]):
            preserved_factors.append(str(key))
        else:
            changed_factors.append(str(key))

    return {
        "pred_cf_action": pred_action,
        "pred_effect": "must_change" if pred_action != factual_action else "must_keep",
        "changed_factors": sorted(changed_factors),
        "preserved_factors": sorted(preserved_factors),
        "rationale": "Derived from model-emitted counterfactual scene state.",
        "parse_error": False,
    }


def _has_exp02_schema_fields(prediction: Dict[str, object]) -> bool:
    return bool(
        prediction.get("pred_cf_action")
        and prediction.get("pred_effect")
        and (
            prediction.get("changed_factors")
            or prediction.get("preserved_factors")
        )
    )


def _values_equal(left: object, right: object) -> bool:
    return _canonical_value(left) == _canonical_value(right)


def _canonical_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip().lower()


def detect_prompt_backend(model_name: str) -> str:
    """Pick the generation backend from the repo's config model_type."""

    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        if getattr(config, "model_type", "") == "internvl_chat":
            return "internvl_chat"
    except Exception:
        pass
    return "hf_image_text"


class InternVLChatPromptPredictor:
    """Text-only wrapper for legacy OpenGVLab InternVL chat repos.

    Repos such as DriveLMM-o1 (InternVL2.5-8B fine-tune) ship remote code
    with an `InternVLChatModel.chat()` interface instead of the
    transformers-native AutoModelForImageTextToText API.  Exp02 prompts are
    text-only, so `pixel_values=None` is passed and generation stays
    deterministic (`do_sample=False`).
    """

    def __init__(self, model_name: str, max_new_tokens: int) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "run-exp02-prompt-predictions requires torch and transformers."
            ) from exc

        self.torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, use_fast=False
        )
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = (
            AutoModel.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            .eval()
        )
        if torch.cuda.is_available():
            self.model = self.model.cuda()

    def generate(self, prompt: str) -> str:
        with self.torch.no_grad():
            return self.model.chat(
                self.tokenizer,
                None,
                prompt,
                generation_config=dict(
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                ),
            )


class HFTextPromptPredictor:
    """Minimal deterministic HF text-generation wrapper for exported prompts."""

    def __init__(self, model_name: str, max_new_tokens: int) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "run-exp02-prompt-predictions requires torch and transformers."
            ) from exc

        self.torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=self._select_model_dtype(),
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).eval()
        self.input_device = self._infer_input_device()

    def generate(self, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(text=[text], return_tensors="pt").to(self.input_device)
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        generated_ids = generated_ids[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    def _select_model_dtype(self):
        if not self.torch.cuda.is_available():
            return self.torch.float32
        major, _minor = self.torch.cuda.get_device_capability(0)
        if major >= 8:
            return self.torch.bfloat16
        return self.torch.float16

    def _infer_input_device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return "cuda" if self.torch.cuda.is_available() else "cpu"
