"""Experiment 03: causal natural-language advice generation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, Iterable, List

from cardle.definitions.constants import DECISION_NODE
from cardle.experiments.exp02_counterfactual_intervention import (
    Exp02CounterfactualInterventionRunner,
)
from cardle.interventions.counterfactual_rules import normalize_expected_effect
from cardle.utils.artifact_naming import format_artifact_name
from cardle.utils.io_utils import read_jsonl, resolve_path, write_json, write_jsonl

from .base import BaseExperimentRunner


class Exp03AdviceGenerationRunner(BaseExperimentRunner):
    """Export Exp03 advice-generation prompt records over validated graph state."""

    def run(self) -> Dict[str, object]:
        experiment_cfg = dict(self.config.get("experiment", {}))
        root_run_dir = self.global_settings.paths.runs_dir / str(
            experiment_cfg.get("output_subdir", experiment_cfg.get("id", "exp03"))
        )
        root_run_dir.mkdir(parents=True, exist_ok=True)

        graph_records = self._load_graph_records(dict(self.config.get("graph_records", {})))
        base_records = self._build_base_records(graph_records)
        selected_records = self._select_records(
            records=base_records,
            selection_cfg=dict(self.config.get("selection", {})),
        )

        resolved_config_path = root_run_dir / self._artifact_name(
            experiment_cfg=experiment_cfg,
            key="resolved_config_filename",
            default="resolved_config.yaml",
        )
        self.write_resolved_config(resolved_config_path, self.config)

        manifest_path = root_run_dir / self._artifact_name(
            experiment_cfg=experiment_cfg,
            key="manifest_filename",
            default="selected_records.jsonl",
        )
        write_jsonl(manifest_path, selected_records)

        condition_summaries = []
        prompt_version = str(experiment_cfg.get("prompt_version", "v2")).strip().lower()
        for condition_cfg in self.config.get("conditions", []) or []:
            condition_id = str(condition_cfg["id"])
            family = str(condition_cfg["family"])
            condition_records = []
            for base_record in selected_records:
                record = json.loads(json.dumps(base_record))
                record.update(
                    {
                        "condition_id": condition_id,
                        "condition_family": family,
                        "prompt": self._build_prompt(
                            family=family,
                            record=record,
                            prompt_version=prompt_version,
                        ),
                        "output_schema": self._output_schema(prompt_version),
                    }
                )
                condition_records.append(record)
            condition_dir = root_run_dir / condition_id
            records_path = condition_dir / self._artifact_name(
                experiment_cfg=experiment_cfg,
                key="records_filename",
                default="records.jsonl",
                variant_id=condition_id,
            )
            write_jsonl(records_path, condition_records)
            summary = self._summarize_records(
                records=condition_records,
                extra={
                    "condition_id": condition_id,
                    "condition_family": family,
                    "condition_description": str(condition_cfg.get("description", "")),
                    "records_path": str(records_path),
                },
            )
            write_json(
                condition_dir
                / self._artifact_name(
                    experiment_cfg=experiment_cfg,
                    key="summary_filename",
                    default="summary.json",
                    variant_id=condition_id,
                ),
                summary,
            )
            condition_summaries.append(summary)

        summary = {
            "experiment_id": str(experiment_cfg.get("id", "exp03_advice_generation")),
            "description": experiment_cfg.get("description", ""),
            "config_path": str(self.config_path),
            "output_dir": str(root_run_dir),
            "selected_manifest": str(manifest_path),
            "base_record_summary": self._summarize_records(selected_records),
            "condition_summaries": condition_summaries,
        }
        write_json(
            root_run_dir
            / self._artifact_name(
                experiment_cfg=experiment_cfg,
                key="experiment_summary_filename",
                default="summary.json",
            ),
            summary,
        )
        return summary

    @staticmethod
    def _artifact_name(
        experiment_cfg: Dict[str, object],
        key: str,
        default: str,
        variant_id: str = "",
    ) -> str:
        experiment_id = str(experiment_cfg.get("id", "exp03_advice_generation"))
        template = str(experiment_cfg.get(key, default))
        return format_artifact_name(
            template,
            experiment_id=experiment_id,
            variant_id=variant_id,
        )

    def _load_graph_records(self, records_cfg: Dict[str, object]) -> List[Dict[str, object]]:
        records_path = resolve_path(self.project_root, str(records_cfg["path"]))
        return list(read_jsonl(records_path))

    def _build_base_records(self, graph_records: List[Dict[str, object]]) -> List[Dict[str, object]]:
        dataset_id = str(self.config.get("dataset", {}).get("id", "gold500"))
        subset_id = str(self.config.get("selection", {}).get("subset_id", f"{dataset_id}_advice"))
        graph_key = str(self.config.get("graph_records", {}).get("graph_key", "layered_graph"))
        records: List[Dict[str, object]] = []
        for graph_record in graph_records:
            annotation = dict(graph_record.get("annotation", {}) or {})
            sample_id = str(annotation.get("sample_id", ""))
            if not sample_id:
                continue
            source_state = self._source_state(annotation)
            graph = dict(graph_record.get(graph_key, {}) or graph_record.get("flat_graph", {}) or {})
            graph_facts = self._graph_facts(annotation=annotation, graph=graph, state=source_state)
            for intervention in annotation.get("interventions", []) or []:
                intervention_record = self._make_advice_record(
                    dataset_id=dataset_id,
                    subset_id=subset_id,
                    annotation=annotation,
                    state=source_state,
                    graph=graph,
                    graph_facts=graph_facts,
                    intervention=dict(intervention),
                )
                if intervention_record:
                    records.append(intervention_record)
        return sorted(records, key=lambda record: str(record["record_id"]))

    @staticmethod
    def _source_state(annotation: Dict[str, object]) -> Dict[str, object]:
        state = dict(annotation.get("gold_variables", {}) or {})
        state[DECISION_NODE] = str(annotation.get("gold_action", ""))
        state["primary_factors"] = [str(item) for item in annotation.get("primary_factors", []) or []]
        state["contextual_factors"] = [
            str(item) for item in annotation.get("contextual_factors", []) or []
        ]
        return state

    @staticmethod
    def _make_advice_record(
        dataset_id: str,
        subset_id: str,
        annotation: Dict[str, object],
        state: Dict[str, object],
        graph: Dict[str, object],
        graph_facts: Dict[str, object],
        intervention: Dict[str, object],
    ) -> Dict[str, object] | None:
        variable_name = str(intervention.get("variable_name", "")).strip()
        if not variable_name:
            return None
        source_value = state.get(variable_name)
        target_value = intervention.get("target_value")
        if source_value == target_value:
            return None
        expected_effect = normalize_expected_effect(intervention.get("action_effect"))
        if expected_effect == "unknown":
            return None
        sample_id = str(annotation["sample_id"])
        intervention_id = str(intervention.get("id", variable_name))
        expected_cf_action = str(intervention.get("expected_cf_action", ""))
        expected_changed = [str(item) for item in intervention.get("expected_changed_factors", []) or []]
        expected_preserved = [
            key
            for key in state
            if key not in set(expected_changed) | {DECISION_NODE, "primary_factors", "contextual_factors"}
        ]
        trace_nodes = sorted(
            set(expected_changed)
            | {variable_name}
            | ({DECISION_NODE} if expected_cf_action and expected_cf_action != state.get(DECISION_NODE) else set())
        )
        trace_edges = (
            [f"{variable_name}->{DECISION_NODE}"]
            if expected_cf_action and expected_cf_action != state.get(DECISION_NODE)
            else []
        )
        primary_factors = [str(item) for item in state.get("primary_factors", []) or []]
        contextual_factors = [str(item) for item in state.get("contextual_factors", []) or []]
        expected_chain = sorted(set(primary_factors or ["no_active_hazard"]) | {DECISION_NODE})
        expected_chain.extend(item for item in trace_nodes if item not in expected_chain)
        return {
            "record_id": f"{subset_id}::{sample_id}::{intervention_id}",
            "sample_id": sample_id,
            "scene_name": annotation.get("scene_name"),
            "split": annotation.get("split"),
            "dataset": dataset_id,
            "scene_type": annotation.get("scene_type", ""),
            "sampling_stratum": dict(annotation.get("sampling_metadata", {}) or {}).get(
                "primary_sampling_stratum", ""
            ),
            "graph_source": "gold_validated",
            "factual_action": str(state.get(DECISION_NODE, "")),
            "graph_derived_action": str(graph.get("suggested_action", state.get(DECISION_NODE, ""))),
            "gold_action": str(annotation.get("gold_action", "")),
            "source_state": state,
            "scene_state": Exp02CounterfactualInterventionRunner._direct_scene_state(state),
            "source_primary_factors": primary_factors,
            "source_contextual_factors": contextual_factors,
            "graph_facts": graph_facts,
            "intervention": {
                "id": intervention_id,
                "variable_name": variable_name,
                "source_value": source_value,
                "target_value": target_value,
                "legality_rule_ids": list(intervention.get("legality_rule_ids", []) or []),
                "notes": str(intervention.get("notes", "")),
            },
            "expected_effect": expected_effect,
            "expected_cf_action": expected_cf_action,
            "expected_changed_factors": expected_changed,
            "expected_preserved_factors": expected_preserved,
            "expected_counterfactual_trace": {
                "intervention_variable": variable_name,
                "source_value": source_value,
                "target_value": target_value,
                "expected_effect": expected_effect,
                "factual_action": str(state.get(DECISION_NODE, "")),
                "expected_cf_action": expected_cf_action,
                "changed_factors": expected_changed,
                "preserved_factors": expected_preserved,
                "trace_nodes": trace_nodes,
                "trace_edges": trace_edges,
            },
            "expected_causal_chain_nodes": expected_chain,
        }

    @staticmethod
    def _graph_facts(
        annotation: Dict[str, object],
        graph: Dict[str, object],
        state: Dict[str, object],
    ) -> Dict[str, object]:
        graph_state = dict(graph.get("variable_state", {}) or {})
        nodes = [
            {
                "name": str(node.get("name", "")),
                "layer": str(node.get("layer", "")),
                "node_type": str(node.get("node_type", "")),
                "value": node.get("value"),
            }
            for node in graph.get("nodes", []) or []
            if node.get("name")
        ]
        edges = [
            {
                "source": str(edge.get("source", "")),
                "target": str(edge.get("target", "")),
                "relation": str(edge.get("relation", "")),
            }
            for edge in graph.get("edges", []) or []
            if edge.get("source") and edge.get("target")
        ]
        return {
            "schema": graph_state.get("graph_schema", "validated_graph_state"),
            "observed": Exp02CounterfactualInterventionRunner._direct_scene_state(
                graph_state or state
            ),
            "graph_derived_action": str(graph.get("suggested_action", state.get(DECISION_NODE, ""))),
            "primary_factors": [str(item) for item in annotation.get("primary_factors", []) or []],
            "contextual_factors": [str(item) for item in annotation.get("contextual_factors", []) or []],
            "active_constraints": list(graph_state.get("active_interaction_constraints", []) or []),
            "nodes": nodes,
            "edges": edges,
        }

    def _select_records(
        self,
        records: List[Dict[str, object]],
        selection_cfg: Dict[str, object],
    ) -> List[Dict[str, object]]:
        allowed = self._manifest_values(str(selection_cfg.get("record_manifest", "")).strip())
        if allowed:
            records = [
                record
                for record in records
                if str(record["record_id"]) in allowed or str(record["sample_id"]) in allowed
            ]
        policy = str(selection_cfg.get("policy", "balanced_smoke"))
        limit = int(selection_cfg.get("limit", 0) or 0)
        if policy == "all" or not limit:
            return records[:limit] if limit else records
        if policy != "balanced_smoke":
            raise ValueError(f"Unsupported Exp03 selection policy={policy}")
        action_order = [str(item) for item in selection_cfg.get("action_order", ["go", "stop", "yield"])]
        effect_order = [
            str(item) for item in selection_cfg.get("effect_order", ["must_change", "must_keep"])
        ]
        buckets: Dict[tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
        for record in records:
            buckets[(str(record["factual_action"]), str(record["expected_effect"]))].append(record)
        bucket_order = [(action, effect) for action in action_order for effect in effect_order]
        selected: List[Dict[str, object]] = []
        while len(selected) < limit:
            added = False
            for key in bucket_order:
                bucket = buckets.get(key, [])
                if not bucket:
                    continue
                selected.append(bucket.pop(0))
                added = True
                if len(selected) >= limit:
                    break
            if not added:
                break
        return selected

    def _manifest_values(self, manifest_path: str) -> set[str]:
        if not manifest_path:
            return set()
        path = resolve_path(self.project_root, manifest_path)
        return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}

    @staticmethod
    def _build_prompt(
        family: str,
        record: Dict[str, object],
        prompt_version: str = "v2",
    ) -> str:
        if family == "direct_scene_advice_prompt":
            return (
                "You are generating concise driving advice from a structured scene state.\n"
                "Do not assume an explicit causal graph, factor roles, or counterfactual trace.\n\n"
                f"Sample: {record['sample_id']}\n"
                "Scene state:\n"
                f"{Exp02CounterfactualInterventionRunner._format_state(record['scene_state'])}\n\n"
                f"Candidate what-if change: set {record['intervention']['variable_name']} "
                f"from {record['intervention']['source_value']} to {record['intervention']['target_value']}.\n\n"
                f"{Exp03AdviceGenerationRunner._format_advice_instructions(prompt_version)}"
            )
        if family == "structured_state_advice_prompt":
            structured_state = {
                "observed": record["scene_state"],
                "primary_factor_candidates": record["source_primary_factors"],
                "contextual_factor_candidates": record["source_contextual_factors"],
                "allowed_actions": ["go", "stop", "yield"],
            }
            return (
                "You are generating concise driving advice from structured state facts.\n"
                "Use the factor lists as state annotations, but do not assume graph topology or a counterfactual trace.\n\n"
                f"Sample: {record['sample_id']}\n"
                "structured_state:\n"
                f"{json.dumps(structured_state, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n\n"
                f"Candidate what-if change: set {record['intervention']['variable_name']} "
                f"from {record['intervention']['source_value']} to {record['intervention']['target_value']}.\n\n"
                f"{Exp03AdviceGenerationRunner._format_advice_instructions(prompt_version)}"
            )
        if family == "graph_conditioned_advice_prompt":
            advice_graph = {
                "schema": "exp03_advice_graph_v1",
                "observed": record["graph_facts"]["observed"],
                "graph_derived_action": record["graph_facts"]["graph_derived_action"],
                "action_contract": {
                    "recommended_action": record["graph_facts"]["graph_derived_action"],
                    "mentioned_action_must_equal": record["graph_facts"]["graph_derived_action"],
                    "primary_factors_are_authoritative": True,
                    "contextual_factors_do_not_override_action": True,
                },
                "primary_factors": record["graph_facts"]["primary_factors"],
                "contextual_factors": record["graph_facts"]["contextual_factors"],
                "edges": record["graph_facts"]["edges"],
            }
            return (
                "You are generating concise driving advice using a validated causal graph.\n"
                "Ground the advice in graph facts. Treat graph_derived_action as the final "
                "recommended action, and do not override it with general driving commonsense. "
                "Do not invent factors outside the graph.\n\n"
                f"Sample: {record['sample_id']}\n"
                "advice_graph:\n"
                f"{json.dumps(advice_graph, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n\n"
                f"Candidate what-if change: set {record['intervention']['variable_name']} "
                f"from {record['intervention']['source_value']} to {record['intervention']['target_value']}.\n\n"
                f"{Exp03AdviceGenerationRunner._format_advice_instructions(prompt_version)}"
            )
        if family == "graph_trace_conditioned_advice_prompt":
            advice_graph = {
                "schema": "exp03_advice_graph_trace_v1",
                "observed": record["graph_facts"]["observed"],
                "graph_derived_action": record["graph_facts"]["graph_derived_action"],
                "action_contract": {
                    "recommended_action": record["graph_facts"]["graph_derived_action"],
                    "mentioned_action_must_equal": record["graph_facts"]["graph_derived_action"],
                    "primary_factors_are_authoritative": True,
                    "contextual_factors_do_not_override_action": True,
                },
                "primary_factors": record["graph_facts"]["primary_factors"],
                "contextual_factors": record["graph_facts"]["contextual_factors"],
                "counterfactual_trace": record["expected_counterfactual_trace"],
                "counterfactual_sentence_contract": {
                    "must_include_intervention_variable": record["expected_counterfactual_trace"][
                        "intervention_variable"
                    ],
                    "must_include_source_value": record["expected_counterfactual_trace"][
                        "source_value"
                    ],
                    "must_include_target_value": record["expected_counterfactual_trace"][
                        "target_value"
                    ],
                    "must_include_expected_cf_action": record["expected_counterfactual_trace"][
                        "expected_cf_action"
                    ],
                    "must_include_expected_effect": record["expected_counterfactual_trace"][
                        "expected_effect"
                    ],
                },
                "edges": record["graph_facts"]["edges"],
            }
            return (
                "You are generating concise driving advice using a validated causal graph and a rule-derived counterfactual trace.\n"
                "Treat graph_derived_action as the final recommended action. Use the trace "
                "as authoritative evidence for the what-if sentence, and do not override "
                "either with general driving commonsense. Do not invent factors outside the graph.\n\n"
                f"Sample: {record['sample_id']}\n"
                "advice_graph_with_trace:\n"
                f"{json.dumps(advice_graph, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n\n"
                f"{Exp03AdviceGenerationRunner._format_trace_instruction(prompt_version)}\n\n"
                f"{Exp03AdviceGenerationRunner._format_advice_instructions(prompt_version)}"
            )
        raise ValueError(f"Unsupported Exp03 prompt family={family}")

    @staticmethod
    def _is_v3_prompt(prompt_version: str) -> bool:
        return str(prompt_version).strip().lower() in {"v3", "v3.1", "v3_1", "v31"}

    @staticmethod
    def _is_v31_prompt(prompt_version: str) -> bool:
        return str(prompt_version).strip().lower() in {"v3.1", "v3_1", "v31"}

    @staticmethod
    def _format_trace_instruction(prompt_version: str = "v2") -> str:
        if Exp03AdviceGenerationRunner._is_v3_prompt(prompt_version):
            instruction = (
                "For engineer_trace_sentence, use this exact audit pattern with the "
                "contract values: If <intervention_variable> changed from <source_value> "
                "to <target_value>, expected_cf_action would be <expected_cf_action> and "
                "expected_effect would be <expected_effect>. Do not put expected_cf_action, "
                "expected_effect, must_change, or must_keep inside driver_advice_text."
            )
            if Exp03AdviceGenerationRunner._is_v31_prompt(prompt_version):
                instruction += (
                    " Also do not put what-if, future-state, or transition wording inside "
                    "driver_advice_text; keep all if/would/from-to/change wording in "
                    "counterfactual_sentence or engineer_trace_sentence."
                )
            return instruction
        return (
            "For counterfactual_sentence, use this exact content pattern with the "
            "contract values: If <intervention_variable> changed from <source_value> "
            "to <target_value>, expected_cf_action would be <expected_cf_action> and "
            "expected_effect would be <expected_effect>."
        )

    @staticmethod
    def _format_advice_instructions(prompt_version: str = "v2") -> str:
        if Exp03AdviceGenerationRunner._is_v3_prompt(prompt_version):
            counterfactual_guard = ""
            if Exp03AdviceGenerationRunner._is_v31_prompt(prompt_version):
                counterfactual_guard = (
                    " For prompt_version v3.1, driver_advice_text must describe only "
                    "the current observed scene and the current recommended action. It "
                    "must not describe the candidate what-if change, the counterfactual "
                    "target value, or a future state. Do not use if, would, could, "
                    "might, changed, increased, decreased, reducing, from ... to ..., "
                    "or until it turns in driver_advice_text or advice_text. Put all "
                    "what-if wording only in counterfactual_sentence or "
                    "engineer_trace_sentence."
                )
            return (
                "Return exactly one JSON object and no markdown using this schema:\n"
                "{\n"
                '  "driver_advice_text": "one complete human-facing driving advice sentence",\n'
                '  "advice_text": "same content as driver_advice_text for backward-compatible scoring",\n'
                '  "mentioned_action": "go|stop|yield",\n'
                '  "mentioned_primary_factors": ["variable_name"],\n'
                '  "mentioned_contextual_factors": ["variable_name"],\n'
                '  "causal_chain": ["variable_or_node_name"],\n'
                '  "causal_reasoning_steps": ["short human-readable reasoning step"],\n'
                '  "counterfactual_sentence": "plain-language what-if sentence for humans",\n'
                '  "engineer_trace_sentence": "audit sentence with exact trace fields when a trace is provided",\n'
                '  "unsupported_factors": ["factor_not_supported_by_the_input"],\n'
                '  "layer_localization": "scene_state|primary_factor|contextual_factor|graph_topology|counterfactual_trace|advice_language|action_decision|causal_chain",\n'
                '  "layer_localization_rationale": "one sentence naming the evidence layer used or most likely to fail"\n'
                "}\n"
                "driver_advice_text is for a human driver or engineer. It must be a "
                "complete natural-language sentence of at least 8 words, must include the "
                "recommended action, and must explain the main reason. It must not contain "
                "schema tokens such as expected_cf_action, expected_effect, must_change, "
                "must_keep, graph_derived_action, or raw variable names with underscores. "
                "advice_text must repeat driver_advice_text exactly. "
                "counterfactual_sentence should be plain language for humans; it must not "
                "use expected_cf_action or expected_effect. engineer_trace_sentence is the "
                "only field allowed to use the exact expected_cf_action/expected_effect "
                "audit wording. Never set driver_advice_text or advice_text to only go, "
                "stop, or yield. Advice must be action-specific, causal, and grounded only "
                "in the provided input. If the input contains graph_derived_action or "
                "action_contract.recommended_action, mentioned_action must equal that action, "
                "and driver_advice_text must include that action as part of a natural-language "
                "sentence. Use primary_factors as the main logic-chain anchors; use "
                "contextual_factors only as context, not as independent reasons to change "
                "the action. causal_chain must use exact variable/node names from the input "
                "and must include ego_action as the final decision node when ego_action is "
                "provided or expected; when a counterfactual trace is provided, also include "
                "the intervention variable. causal_reasoning_steps must be concise visible "
                "reasoning, not private hidden reasoning. layer_localization should name the "
                "layer that supports the advice or would explain a failure. unsupported_factors "
                "must contain only unsupported variable or node names, never action labels "
                "such as go, stop, or yield."
                f"{counterfactual_guard}"
            )
        return (
            "Return exactly one JSON object and no markdown using this schema:\n"
            "{\n"
            '  "advice_text": "one complete natural-language driving advice sentence",\n'
            '  "mentioned_action": "go|stop|yield",\n'
            '  "mentioned_primary_factors": ["variable_name"],\n'
            '  "mentioned_contextual_factors": ["variable_name"],\n'
            '  "causal_chain": ["variable_or_node_name"],\n'
            '  "causal_reasoning_steps": ["short human-readable reasoning step"],\n'
            '  "counterfactual_sentence": "one sentence about the candidate what-if change",\n'
            '  "unsupported_factors": ["factor_not_supported_by_the_input"],\n'
            '  "layer_localization": "scene_state|primary_factor|contextual_factor|graph_topology|counterfactual_trace|advice_language|action_decision|causal_chain",\n'
            '  "layer_localization_rationale": "one sentence naming the evidence layer used or most likely to fail"\n'
            "}\n"
            "advice_text is for a human driver or engineer. It must be a complete sentence "
            "of at least 8 words, must include the recommended action, and must explain the "
            "main reason. Never set advice_text to only go, stop, or yield. "
            "Advice must be action-specific, causal, and grounded only in the provided input. "
            "If the input contains graph_derived_action or action_contract.recommended_action, "
            "mentioned_action must equal that action, and advice_text must include that action "
            "as part of a natural-language sentence. Use primary_factors as the main logic-chain "
            "anchors; use contextual_factors only as context, not as independent reasons to "
            "change the action. causal_chain must use exact variable/node names from the input "
            "and must include ego_action as the final decision node when ego_action is provided "
            "or expected. causal_reasoning_steps must be concise visible reasoning, not "
            "private hidden reasoning. layer_localization should name the layer that supports "
            "the advice or would explain a failure. unsupported_factors must contain only "
            "unsupported variable or node names, never action labels such as go, stop, or yield."
        )

    @staticmethod
    def _output_schema(prompt_version: str = "v2") -> Dict[str, object]:
        schema = {
            "advice_text": "one complete natural-language driving advice sentence",
            "mentioned_action": "go|stop|yield",
            "mentioned_primary_factors": ["variable_name"],
            "mentioned_contextual_factors": ["variable_name"],
            "causal_chain": ["variable_or_node_name"],
            "causal_reasoning_steps": ["short human-readable reasoning step"],
            "counterfactual_sentence": "one sentence about the candidate what-if change",
            "unsupported_factors": ["factor_not_supported_by_the_input"],
            "layer_localization": (
                "scene_state|primary_factor|contextual_factor|graph_topology|"
                "counterfactual_trace|advice_language|action_decision|causal_chain"
            ),
            "layer_localization_rationale": (
                "one sentence naming the evidence layer used or most likely to fail"
            ),
        }
        if Exp03AdviceGenerationRunner._is_v3_prompt(prompt_version):
            return {
                "driver_advice_text": "one complete human-facing driving advice sentence",
                **schema,
                "counterfactual_sentence": "plain-language what-if sentence for humans",
                "engineer_trace_sentence": (
                    "audit sentence with exact trace fields when a trace is provided"
                ),
            }
        return schema

    @staticmethod
    def _summarize_records(
        records: List[Dict[str, object]],
        extra: Dict[str, object] | None = None,
    ) -> Dict[str, object]:
        action_counts = Counter(str(record.get("factual_action", "")) for record in records)
        effect_counts = Counter(str(record.get("expected_effect", "")) for record in records)
        variable_counts = Counter(
            str(record.get("intervention", {}).get("variable_name", "")) for record in records
        )
        scene_type_counts = Counter(str(record.get("scene_type", "")) for record in records)
        summary = {
            "record_count": len(records),
            "sample_count": len({str(record.get("sample_id", "")) for record in records}),
            "action_distribution": dict(sorted(action_counts.items())),
            "expected_effect_distribution": dict(sorted(effect_counts.items())),
            "intervention_variable_distribution": dict(sorted(variable_counts.items())),
            "scene_type_distribution": dict(sorted(scene_type_counts.items())),
        }
        if extra:
            summary.update(extra)
        return summary
