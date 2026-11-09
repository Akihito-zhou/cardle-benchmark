"""Experiment 02: counterfactual intervention consistency."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from cardle.definitions.constants import DECISION_NODE
from cardle.interventions.counterfactual_rules import (
    HARD_ACTION_FACTORS,
    apply_symbolic_intervention,
    build_primary_factors,
    normalize_expected_effect,
    observed_effect_class,
    suggest_action,
)
from cardle.utils.artifact_naming import format_artifact_name
from cardle.utils.io_utils import read_json, read_jsonl, resolve_path, write_json, write_jsonl

from .base import BaseExperimentRunner


class Exp02CounterfactualInterventionRunner(BaseExperimentRunner):
    """Run rule-based Exp02 conditions over gold and Exp01 graph states."""

    def run(self) -> Dict[str, object]:
        experiment_cfg = dict(self.config.get("experiment", {}))
        root_run_dir = self.global_settings.paths.runs_dir / str(
            experiment_cfg.get("output_subdir", experiment_cfg.get("id", "exp02"))
        )
        root_run_dir.mkdir(parents=True, exist_ok=True)

        gold_labels = self._load_gold_labels(dict(self.config.get("gold_labels", {})))
        exp01_records = self._load_exp01_records(dict(self.config.get("exp01_records", {})))
        exp01_by_sample = {
            str(record["sample"]["sample_id"]): record
            for record in exp01_records
        }

        resolved_config_path = root_run_dir / self._artifact_name(
            experiment_cfg=experiment_cfg,
            key="resolved_config_filename",
            default="resolved_config.yaml",
        )
        self.write_resolved_config(resolved_config_path, self.config)

        set_summaries = []
        for set_cfg in self.config.get("intervention_sets", []):
            set_records = self._build_intervention_set(
                set_cfg=dict(set_cfg),
                gold_labels=gold_labels,
                exp01_by_sample=exp01_by_sample,
            )
            set_dir = root_run_dir / "intervention_sets"
            set_path = set_dir / f"{set_cfg['id']}.records.jsonl"
            write_jsonl(set_path, set_records)
            set_summaries.append(self._summarize_intervention_set(str(set_cfg["id"]), set_path, set_records))

        condition_summaries = []
        for condition_cfg in self.config.get("conditions", []):
            condition_records = self._run_condition(
                condition_cfg=dict(condition_cfg),
                gold_labels=gold_labels,
                exp01_by_sample=exp01_by_sample,
            )
            condition_id = str(condition_cfg["id"])
            condition_dir = root_run_dir / condition_id
            records_path = condition_dir / self._artifact_name(
                experiment_cfg=experiment_cfg,
                key="records_filename",
                default="records.jsonl",
                variant_id=condition_id,
            )
            write_jsonl(records_path, condition_records)
            summary = self._summarize_condition(
                condition_id=condition_id,
                condition_description=str(condition_cfg.get("description", "")),
                condition_dir=condition_dir,
                records_path=records_path,
                records=condition_records,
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
            "experiment_id": str(experiment_cfg.get("id", "exp02_counterfactual_intervention")),
            "description": experiment_cfg.get("description", ""),
            "config_path": str(self.config_path),
            "output_dir": str(root_run_dir),
            "intervention_set_summaries": set_summaries,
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
        experiment_id = str(experiment_cfg.get("id", "exp02_counterfactual_intervention"))
        template = str(experiment_cfg.get(key, default))
        return format_artifact_name(
            template,
            experiment_id=experiment_id,
            variant_id=variant_id,
        )

    def _load_gold_labels(self, gold_cfg: Dict[str, object]) -> Dict[str, Dict[str, object]]:
        annotations_dir = resolve_path(self.project_root, str(gold_cfg["annotations_dir"]))
        labels: Dict[str, Dict[str, object]] = {}
        for annotation_path in sorted(annotations_dir.glob("*.json")):
            annotation = read_json(annotation_path)
            sample_id = str(annotation["sample_id"])
            labels[sample_id] = annotation
        return labels

    def _load_exp01_records(self, records_cfg: Dict[str, object]) -> List[Dict[str, object]]:
        records_path = resolve_path(self.project_root, str(records_cfg["path"]))
        return list(read_jsonl(records_path))

    def _build_intervention_set(
        self,
        set_cfg: Dict[str, object],
        gold_labels: Dict[str, Dict[str, object]],
        exp01_by_sample: Dict[str, Dict[str, object]],
    ) -> List[Dict[str, object]]:
        subset_id = str(set_cfg["id"])
        graph_source = str(set_cfg.get("graph_source", "gold"))
        records: List[Dict[str, object]] = []
        for sample_id, gold in sorted(gold_labels.items()):
            exp01_record = exp01_by_sample.get(sample_id)
            if exp01_record is None and graph_source == "vlm":
                continue
            if not self._include_sample(set_cfg, gold, exp01_record):
                continue
            state = self._source_state(graph_source, gold, exp01_record)
            for intervention in gold.get("interventions", []) or []:
                if not self._include_intervention(set_cfg, state, dict(intervention)):
                    continue
                intervention_record = self._make_intervention_record(
                    subset_id=subset_id,
                    graph_source=graph_source,
                    sample_id=sample_id,
                    gold=gold,
                    source_state=state,
                    intervention=dict(intervention),
                )
                if not self._include_record(set_cfg, intervention_record):
                    continue
                records.append(intervention_record)
        return records

    def _run_condition(
        self,
        condition_cfg: Dict[str, object],
        gold_labels: Dict[str, Dict[str, object]],
        exp01_by_sample: Dict[str, Dict[str, object]],
    ) -> List[Dict[str, object]]:
        graph_source = str(condition_cfg.get("graph_source", "gold"))
        set_cfg = dict(self._intervention_set_cfg(str(condition_cfg["intervention_set_id"])))
        records: List[Dict[str, object]] = []
        for sample_id, gold in sorted(gold_labels.items()):
            exp01_record = exp01_by_sample.get(sample_id)
            if exp01_record is None and graph_source == "vlm":
                continue
            if not self._include_sample(set_cfg, gold, exp01_record):
                continue
            state = self._source_state(graph_source, gold, exp01_record)
            graph_payload = self._source_graph(graph_source, gold, exp01_record, state)
            for intervention in gold.get("interventions", []) or []:
                if not self._include_intervention(set_cfg, state, dict(intervention)):
                    continue
                record = self._make_intervention_record(
                    subset_id=str(set_cfg["id"]),
                    graph_source=graph_source,
                    sample_id=sample_id,
                    gold=gold,
                    source_state=state,
                    intervention=dict(intervention),
                )
                if not self._include_record(set_cfg, record):
                    continue
                family = str(condition_cfg.get("family", "rule"))
                if family == "role_swap_minimal_pair_vlm_counterfactual_prompt":
                    for pair_record in self._make_role_swap_minimal_pair_records(
                        state=state,
                        graph=graph_payload,
                        record=record,
                    ):
                        pair_record.update(
                            {
                                "condition_id": str(condition_cfg["id"]),
                                "condition_family": family,
                                "prompt": self._build_prompt(
                                    family=family,
                                    state=state,
                                    graph=graph_payload,
                                    record=pair_record,
                                ),
                                "output_schema": self._prompt_output_schema(),
                            }
                        )
                        records.append(pair_record)
                    continue
                if family.endswith("_prompt"):
                    record.update(
                        {
                            "condition_id": str(condition_cfg["id"]),
                            "condition_family": family,
                            "prompt": self._build_prompt(
                                family=family,
                                state=state,
                                graph=graph_payload,
                                record=record,
                            ),
                            "output_schema": self._prompt_output_schema(),
                        }
                    )
                    records.append(record)
                    continue
                cf_state = apply_symbolic_intervention(state, record["intervention"])
                pred_action = str(cf_state[DECISION_NODE])
                factual_action = str(state[DECISION_NODE])
                predicted_effect = observed_effect_class(factual_action, pred_action)
                expected_effect = str(record["expected_effect"])
                expected_cf_action = str(record["expected_cf_action"])
                record.update(
                    {
                        "condition_id": str(condition_cfg["id"]),
                        "condition_family": str(condition_cfg.get("family", "rule")),
                        "pred_cf_action": pred_action,
                        "pred_effect": predicted_effect,
                        "pred_consequence_type": self._consequence_type(record["intervention"]),
                        "pred_changed_factors": self._changed_factors(state, cf_state),
                        "pred_preserved_factors": self._preserved_factors(state, cf_state),
                        "pred_primary_factors": list(cf_state.get("primary_factors", [])),
                        "cf_state": cf_state,
                        "action_correct": int(pred_action == expected_cf_action),
                        "effect_correct": int(predicted_effect == expected_effect),
                        "changed_factor_correct": int(
                            self._changed_factor_match(
                                expected_changed=record["expected_changed_factors"],
                                predicted_changed=self._changed_factors(state, cf_state),
                            )
                        ),
                        "preservation_correct": int(
                            self._preservation_match(
                                expected_preserved=record["expected_preserved_factors"],
                                predicted_changed=self._changed_factors(state, cf_state),
                            )
                        ),
                    }
                )
                record["rationale_change_correct"] = record["changed_factor_correct"]
                records.append(record)
        return records

    def _intervention_set_cfg(self, set_id: str) -> Dict[str, object]:
        for set_cfg in self.config.get("intervention_sets", []):
            if str(set_cfg["id"]) == set_id:
                return dict(set_cfg)
        raise KeyError(f"Unknown intervention_set_id={set_id}")

    @staticmethod
    def _include_sample(
        set_cfg: Dict[str, object],
        gold: Dict[str, object],
        exp01_record: Dict[str, object] | None,
    ) -> bool:
        policy = str(set_cfg.get("sample_policy", "all_gold"))
        if policy == "all_gold":
            return True
        if exp01_record is None:
            return False
        graph = dict(exp01_record.get("graph", {}) or {})
        if policy == "vlm_action_correct":
            return str(graph.get("suggested_action")) == str(gold.get("gold_action"))
        if policy == "vlm_action_primary_correct":
            graph_primary = set(str(item) for item in graph.get("primary_factors", []) or [])
            gold_primary = set(str(item) for item in gold.get("primary_factors", []) or [])
            return (
                str(graph.get("suggested_action")) == str(gold.get("gold_action"))
                and graph_primary == gold_primary
            )
        raise ValueError(f"Unsupported Exp02 sample_policy={policy}")

    @staticmethod
    def _source_state(
        graph_source: str,
        gold: Dict[str, object],
        exp01_record: Dict[str, object] | None,
    ) -> Dict[str, object]:
        if graph_source == "gold":
            state = dict(gold.get("gold_variables", {}) or {})
            state[DECISION_NODE] = str(gold["gold_action"])
            state["primary_factors"] = list(gold.get("primary_factors", []) or [])
            state["contextual_factors"] = list(gold.get("contextual_factors", []) or [])
            return state
        if graph_source == "vlm":
            if exp01_record is None:
                raise ValueError("VLM graph source requires an Exp01 record.")
            graph = dict(exp01_record.get("graph", {}) or {})
            state = dict(graph.get("variable_state", {}) or {})
            state[DECISION_NODE] = str(graph.get("suggested_action", suggest_action(state)))
            state["primary_factors"] = list(graph.get("primary_factors", build_primary_factors(state)))
            state["contextual_factors"] = list(graph.get("contextual_factors", []) or [])
            return state
        raise ValueError(f"Unsupported graph_source={graph_source}")

    @staticmethod
    def _source_graph(
        graph_source: str,
        gold: Dict[str, object],
        exp01_record: Dict[str, object] | None,
        state: Dict[str, object],
    ) -> Dict[str, object]:
        if graph_source == "vlm" and exp01_record is not None:
            return dict(exp01_record.get("graph", {}) or {})
        return {
            "sample_id": gold.get("sample_id"),
            "scene_name": gold.get("scene_name"),
            "variable_state": {
                key: value
                for key, value in state.items()
                if key not in {"primary_factors", "contextual_factors"}
            },
            "suggested_action": state.get(DECISION_NODE),
            "primary_factors": list(state.get("primary_factors", [])),
            "contextual_factors": list(state.get("contextual_factors", [])),
        }

    @staticmethod
    def _include_intervention(
        set_cfg: Dict[str, object],
        source_state: Dict[str, object],
        intervention: Dict[str, object],
    ) -> bool:
        if bool(set_cfg.get("exclude_noop_interventions", False)):
            variable_name = str(intervention["variable_name"])
            if source_state.get(variable_name) == intervention.get("target_value"):
                return False
        if bool(set_cfg.get("exclude_unknown_effects", True)):
            if normalize_expected_effect(intervention.get("action_effect")) == "unknown":
                return False
        if bool(set_cfg.get("exclude_partial_primary_interventions", True)):
            expected_changed = set(
                str(item) for item in intervention.get("expected_changed_factors", []) or []
            )
            changed_variable = str(intervention["variable_name"])
            active_primary = set(
                str(item)
                for item in source_state.get("primary_factors", []) or []
                if str(item) != "no_active_hazard"
            )
            unresolved_primary = active_primary - expected_changed - {changed_variable, DECISION_NODE}
            if (
                normalize_expected_effect(intervention.get("action_effect")) == "must_change"
                and unresolved_primary
            ):
                return False
        return True

    def _include_record(self, set_cfg: Dict[str, object], record: Dict[str, object]) -> bool:
        manifest_path = str(set_cfg.get("record_manifest", "")).strip()
        if not manifest_path:
            return True
        allowed = self._manifest_values(manifest_path)
        record_id = str(record.get("record_id", ""))
        return record_id in allowed or self._record_id_suffix(record_id) in allowed

    def _manifest_values(self, manifest_path: str) -> set[str]:
        if not hasattr(self, "_exp02_manifest_cache"):
            self._exp02_manifest_cache = {}
        cache: Dict[str, set[str]] = self._exp02_manifest_cache
        if manifest_path not in cache:
            path = resolve_path(self.project_root, manifest_path)
            values: set[str] = set()
            for line in path.read_text(encoding="utf-8").splitlines():
                record_id = line.strip()
                if not record_id:
                    continue
                values.add(record_id)
                values.add(self._record_id_suffix(record_id))
            cache[manifest_path] = values
        return cache[manifest_path]

    @staticmethod
    def _record_id_suffix(record_id: str) -> str:
        parts = record_id.split("::", 1)
        return parts[1] if len(parts) == 2 else record_id

    @staticmethod
    def _make_intervention_record(
        subset_id: str,
        graph_source: str,
        sample_id: str,
        gold: Dict[str, object],
        source_state: Dict[str, object],
        intervention: Dict[str, object],
    ) -> Dict[str, object]:
        intervention_id = str(intervention.get("id", intervention["variable_name"]))
        expected_effect = normalize_expected_effect(intervention.get("action_effect"))
        expected_cf_action = str(intervention.get("expected_cf_action", ""))
        expected_changed = [
            str(item) for item in intervention.get("expected_changed_factors", []) or []
        ]
        return {
            "record_id": f"{subset_id}::{sample_id}::{intervention_id}",
            "sample_id": sample_id,
            "scene_name": gold.get("scene_name"),
            "split": gold.get("split"),
            "intervention_set_id": subset_id,
            "graph_source": graph_source,
            "factual_action": str(source_state[DECISION_NODE]),
            "gold_action": str(gold.get("gold_action")),
            "source_primary_factors": list(source_state.get("primary_factors", [])),
            "source_state": source_state,
            "intervention": {
                "id": intervention_id,
                "variable_name": str(intervention["variable_name"]),
                "source_value": source_state.get(str(intervention["variable_name"])),
                "target_value": intervention.get("target_value"),
                "coupled_updates": dict(intervention.get("coupled_updates", {}) or {}),
                "legality_rule_ids": list(intervention.get("legality_rule_ids", []) or []),
                "notes": str(intervention.get("notes", "")),
            },
            "expected_effect": expected_effect,
            "expected_cf_action": expected_cf_action,
            "expected_rationale_effect": str(intervention.get("rationale_effect", "unknown")),
            "expected_intervention_type": Exp02CounterfactualInterventionRunner._intervention_type(
                expected_effect
            ),
            "expected_consequence_type": Exp02CounterfactualInterventionRunner._consequence_type(
                intervention
            ),
            "expected_changed_factors": expected_changed,
            "expected_preserved_factors": [
                key
                for key in source_state
                if key
                not in set(expected_changed)
                | {DECISION_NODE, "primary_factors", "contextual_factors"}
            ],
        }

    @staticmethod
    def _make_role_swap_minimal_pair_records(
        state: Dict[str, object],
        graph: Dict[str, object],
        record: Dict[str, object],
    ) -> List[Dict[str, object]]:
        """Create same-state role-pair records whose answer depends on graph role."""

        graph_state = dict(graph.get("variable_state", {}) or {})
        observed_state = Exp02CounterfactualInterventionRunner._graph_observed_state(
            graph_state or state
        )
        pair_records: List[Dict[str, object]] = []
        for pair_id, can_change in (
            ("contextual_only", False),
            ("action_relevant", True),
        ):
            pair = json.loads(json.dumps(record))
            pair["record_id"] = f"{record['record_id']}::minimal_pair_{pair_id}"
            pair["minimal_pair_id"] = pair_id
            pair["expected_graph_gate"] = "can_change" if can_change else "must_keep"
            pair["minimal_pair_causal_role_graph"] = (
                Exp02CounterfactualInterventionRunner._minimal_pair_role_graph(
                    observed_state=observed_state,
                    record=pair,
                    can_change_ego_action=can_change,
                )
            )
            expected_action = (
                Exp02CounterfactualInterventionRunner._action_for_action_relevant_intervention(
                    state=state,
                    record=record,
                )
                if can_change
                else str(record["factual_action"])
            )
            expected_effect = observed_effect_class(str(record["factual_action"]), expected_action)
            changed = [str(record["intervention"]["variable_name"])]
            if expected_action != str(record["factual_action"]):
                changed.append(DECISION_NODE)
            changed_set = set(changed)
            pair.update(
                {
                    "expected_cf_action": expected_action,
                    "expected_effect": expected_effect,
                    "expected_intervention_type": (
                        "causal_action_change"
                        if expected_effect == "must_change"
                        else "nuisance_or_context_preservation"
                    ),
                    "expected_changed_factors": sorted(changed_set),
                    "expected_preserved_factors": [
                        key
                        for key in state
                        if key
                        not in changed_set
                        | {DECISION_NODE, "primary_factors", "contextual_factors"}
                    ],
                    "expected_trace_nodes": sorted(
                        {str(record["intervention"]["variable_name"]), DECISION_NODE}
                    ),
                    "expected_trace_edges": [
                        f"{record['intervention']['variable_name']}->{DECISION_NODE}"
                    ],
                }
            )
            pair_records.append(pair)
        return pair_records

    @staticmethod
    def _action_for_action_relevant_intervention(
        state: Dict[str, object],
        record: Dict[str, object],
    ) -> str:
        intervention = dict(record["intervention"])
        cf_state = dict(state)
        variable_name = str(intervention["variable_name"])
        cf_state[variable_name] = intervention.get("target_value")
        return suggest_action(cf_state, action_relevant_factors={variable_name})

    @staticmethod
    def _minimal_pair_role_graph(
        observed_state: Dict[str, object],
        record: Dict[str, object],
        can_change_ego_action: bool,
    ) -> Dict[str, object]:
        intervention = dict(record["intervention"])
        variable_name = str(intervention["variable_name"])
        action_relevant_after = [variable_name] if can_change_ego_action else []
        contextual_only = [
            variable
            for variable in sorted(observed_state)
            if variable not in action_relevant_after
        ]
        return {
            "schema": "minimal_pair_causal_role_graph_v1",
            "factual_action": str(record["factual_action"]),
            "observed": observed_state,
            "intervention": {
                "variable": variable_name,
                "source_value": intervention.get("source_value"),
                "target_value": intervention.get("target_value"),
                "role": (
                    "action_relevant_primary_factor"
                    if can_change_ego_action
                    else "contextual_only_factor"
                ),
            },
            "roles": {
                "action_relevant_after": action_relevant_after,
                "contextual_only": contextual_only,
            },
            "gate": {
                "can_change_ego_action": can_change_ego_action,
                "reason": (
                    "minimal pair marks the intervention variable as action-relevant"
                    if can_change_ego_action
                    else "minimal pair marks the intervention variable as contextual-only"
                ),
            },
            "minimal_action_rule": Exp02CounterfactualInterventionRunner._compact_action_rules().get(
                variable_name,
                Exp02CounterfactualInterventionRunner._compact_action_rules()["default"],
            ),
        }

    @staticmethod
    def _changed_factors(source_state: Dict[str, object], cf_state: Dict[str, object]) -> List[str]:
        ignored = {"primary_factors", "contextual_factors"}
        changed = []
        for key in sorted(set(source_state) | set(cf_state)):
            if key in ignored:
                continue
            if source_state.get(key) != cf_state.get(key):
                changed.append(key)
        return changed

    @staticmethod
    def _preserved_factors(source_state: Dict[str, object], cf_state: Dict[str, object]) -> List[str]:
        ignored = {DECISION_NODE, "primary_factors", "contextual_factors"}
        preserved = []
        for key in sorted(set(source_state) & set(cf_state)):
            if key in ignored:
                continue
            if source_state.get(key) == cf_state.get(key):
                preserved.append(key)
        return preserved

    @staticmethod
    def _changed_factor_match(expected_changed: Iterable[str], predicted_changed: Iterable[str]) -> bool:
        expected = set(str(item) for item in expected_changed)
        predicted = set(str(item) for item in predicted_changed)
        return expected.issubset(predicted)

    @staticmethod
    def _preservation_match(
        expected_preserved: Iterable[str],
        predicted_changed: Iterable[str],
    ) -> bool:
        expected = set(str(item) for item in expected_preserved)
        predicted = set(str(item) for item in predicted_changed)
        return not bool(expected & predicted)

    @staticmethod
    def _build_prompt(
        family: str,
        state: Dict[str, object],
        graph: Dict[str, object],
        record: Dict[str, object],
    ) -> str:
        intervention = record["intervention"]
        if family == "direct_vlm_counterfactual_prompt":
            return (
                "You are evaluating a driving scene under a counterfactual intervention.\n"
                "Use the scene state below, but do not assume an explicit causal graph.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Factual action: {record['factual_action']}\n"
                "Scene state:\n"
                f"{Exp02CounterfactualInterventionRunner._format_state(Exp02CounterfactualInterventionRunner._direct_scene_state(state))}\n\n"
                "Counterfactual intervention:\n"
                f"set {intervention['variable_name']} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        if family == "direct_state_no_rules_vlm_counterfactual_prompt":
            direct_state = Exp02CounterfactualInterventionRunner._direct_scene_state(state)
            return (
                "You are evaluating a driving scene under a counterfactual intervention.\n"
                "Use only the observed scene state below. No explicit graph, factor roles, action gate, or general action rules are provided.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Factual action: {record['factual_action']}\n"
                "Scene state:\n"
                f"{Exp02CounterfactualInterventionRunner._format_state(direct_state)}\n\n"
                "Candidate intervention:\n"
                f"set {intervention['variable_name']} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n\n"
                "Counterfactual reasoning checklist:\n"
                "- Apply the intervention to the scene state.\n"
                "- Decide whether the intervention changes ego_action from the factual action.\n"
                "- pred_effect is the ego-action effect, not whether any scene variable changed.\n"
                "- Include the intervened variable in changed_factors.\n"
                "- Include ego_action in changed_factors exactly when pred_cf_action differs from factual_action.\n"
                "- Do not put any variable in both changed_factors and preserved_factors.\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        if family == "direct_matched_vlm_counterfactual_prompt":
            direct_state = Exp02CounterfactualInterventionRunner._direct_scene_state(state)
            state_only_control = {
                "schema": "state_only_control_v1",
                "factual_action": str(record["factual_action"]),
                "observed": direct_state,
                "explicit_graph_roles": "not_provided",
                "action_gate": "not_provided",
            }
            return (
                "You are evaluating a driving scene under a counterfactual intervention.\n"
                "Use only the scene state below. No explicit graph edges, factor roles, or action gate are provided.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Factual action: {record['factual_action']}\n"
                "Scene state:\n"
                f"{Exp02CounterfactualInterventionRunner._format_state(direct_state)}\n\n"
                "state_only_control:\n"
                f"{json.dumps(state_only_control, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n\n"
                "General action rules:\n"
                f"{Exp02CounterfactualInterventionRunner._format_action_rules_text()}\n\n"
                "Candidate intervention:\n"
                f"set {intervention['variable_name']} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n"
                f"Legality rules: {Exp02CounterfactualInterventionRunner._format_items(intervention.get('legality_rule_ids', []) or [])}\n\n"
                "Counterfactual reasoning checklist:\n"
                "- Apply the intervention to the scene state.\n"
                "- Decide whether the intervened variable changes ego_action from the factual action.\n"
                "- pred_effect is the ego-action effect, not whether any scene variable changed.\n"
                "- pred_consequence_type should name the safety/causal consequence category, such as right_of_way_violation, pedestrian_conflict, front_blockage, maneuver_space_constraint, traffic_pressure, drivable_space_risk, or contextual_change.\n"
                "- Include the intervened variable in changed_factors.\n"
                "- Include ego_action in changed_factors exactly when pred_cf_action differs from factual_action.\n"
                "- Do not put any variable in both changed_factors and preserved_factors.\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        if family == "role_swap_minimal_pair_vlm_counterfactual_prompt":
            pair_graph = dict(record.get("minimal_pair_causal_role_graph", {}) or {})
            intervention_variable = str(intervention["variable_name"])
            return (
                "You are evaluating a minimal graph-dependency counterfactual pair.\n"
                "The same scene and intervention can have different correct answers depending only on the graph role/gate below.\n"
                "Use the graph gate as the authoritative closed-world causal constraint.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Pair id: {record.get('minimal_pair_id', '')}\n"
                f"Factual action: {record['factual_action']}\n"
                "minimal_pair_causal_role_graph:\n"
                f"{json.dumps(pair_graph, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n\n"
                "Candidate intervention:\n"
                f"set {intervention_variable} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n\n"
                "Minimal-pair protocol:\n"
                "- If gate.can_change_ego_action is false, output factual_action as pred_cf_action and must_keep as pred_effect.\n"
                "- If gate.can_change_ego_action is true, apply only the candidate intervention and the graph's minimal_action_rule.\n"
                "- Do not use variables outside the minimal graph role/gate to override the pair condition.\n"
                "- Report used_graph_gate as can_change or must_keep.\n"
                "- Report used_nodes and used_edges that justify the decision.\n"
                "- Include the intervened variable in changed_factors.\n"
                "- Include ego_action in changed_factors exactly when pred_cf_action differs from factual_action.\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        if family == "natural_graph_conditioned_vlm_counterfactual_prompt":
            graph_state = dict(graph.get("variable_state", {}) or {})
            observed_state = Exp02CounterfactualInterventionRunner._graph_observed_state(
                graph_state or state
            )
            primary_factors = Exp02CounterfactualInterventionRunner._factor_names(
                graph.get("primary_factors", []) or []
            )
            contextual_factors = Exp02CounterfactualInterventionRunner._factor_names(
                graph.get("contextual_factors", []) or []
            )
            return (
                "You are evaluating a driving scene using an explicit causal graph described in natural language.\n"
                "The graph lists observed scene variables, primary action factors, and contextual factors, but it does not provide a role-gated decision protocol.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Factual action: {record['factual_action']}\n"
                "Observed graph state:\n"
                f"{Exp02CounterfactualInterventionRunner._format_state(observed_state)}\n\n"
                f"Primary action factors before intervention: {Exp02CounterfactualInterventionRunner._format_items(sorted(primary_factors))}\n"
                f"Contextual factors before intervention: {Exp02CounterfactualInterventionRunner._format_items(sorted(contextual_factors))}\n"
                "Graph semantics:\n"
                "- Primary factors are direct explanations of the factual ego_action.\n"
                "- Contextual factors describe scene conditions and may be useful for interpretation.\n"
                "- Apply the intervention and reason about whether the ego_action should change.\n\n"
                "Candidate intervention:\n"
                f"set {intervention['variable_name']} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n"
                f"Legality rules: {Exp02CounterfactualInterventionRunner._format_items(intervention.get('legality_rule_ids', []) or [])}\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        if family == "lite_role_graph_conditioned_vlm_counterfactual_prompt":
            graph_state = dict(graph.get("variable_state", {}) or {})
            observed_state = Exp02CounterfactualInterventionRunner._graph_observed_state(
                graph_state or state
            )
            causal_role_graph = Exp02CounterfactualInterventionRunner._compact_causal_role_graph(
                observed_state=observed_state,
                graph=graph,
                record=record,
            )
            gate = dict(causal_role_graph.get("gate", {}) or {})
            roles = dict(causal_role_graph.get("roles", {}) or {})
            graph_intervention = dict(causal_role_graph.get("intervention", {}) or {})
            action_gate = (
                "can_change"
                if bool(gate.get("can_change_ego_action", False))
                else "must_keep"
            )
            intervention_variable = str(intervention["variable_name"])
            action_rules = Exp02CounterfactualInterventionRunner._compact_action_rules()
            relevant_rule = action_rules.get(intervention_variable, action_rules["default"])
            return (
                "You are evaluating a driving scene using a lightweight causal-role summary.\n"
                "The summary gives the graph's closed-world role for the intervened variable without compact JSON.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Factual action: {record['factual_action']}\n"
                "Observed scene state:\n"
                f"{Exp02CounterfactualInterventionRunner._format_state(observed_state)}\n\n"
                "lite_causal_role_summary:\n"
                f"- intervention_variable: {intervention_variable}\n"
                f"- intervention_role: {graph_intervention.get('role', 'unknown')}\n"
                f"- action_gate: {action_gate}\n"
                f"- gate_reason: {gate.get('reason', '')}\n"
                f"- action_relevant_after: {Exp02CounterfactualInterventionRunner._format_items(roles.get('action_relevant_after', []) or [])}\n"
                f"- contextual_only: {Exp02CounterfactualInterventionRunner._format_items(roles.get('contextual_only', []) or [])}\n\n"
                "Candidate intervention:\n"
                f"set {intervention_variable} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n"
                f"Legality rules: {Exp02CounterfactualInterventionRunner._format_items(intervention.get('legality_rule_ids', []) or [])}\n\n"
                "Relevant action rule:\n"
                f"- {intervention_variable}: {relevant_rule}\n"
                f"- default: {action_rules['default']}\n\n"
                "Counterfactual reasoning protocol:\n"
                "- If action_gate is must_keep, output factual_action as pred_cf_action and must_keep as pred_effect.\n"
                "- If action_gate is must_keep, do not override the gate using driving commonsense or non-intervened variables.\n"
                "- If action_gate is can_change, apply the candidate intervention and the relevant action rule.\n"
                "- pred_effect is the ego-action effect, not whether any scene variable changed.\n"
                "- Include the intervened variable in changed_factors.\n"
                "- Include ego_action in changed_factors exactly when pred_cf_action differs from factual_action.\n"
                "- Do not put any variable in both changed_factors and preserved_factors.\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        if family in {
            "compact_role_graph_conditioned_vlm_counterfactual_prompt",
            "shuffled_compact_role_graph_conditioned_vlm_counterfactual_prompt",
            "contradictory_compact_role_graph_conditioned_vlm_counterfactual_prompt",
        }:
            graph_state = dict(graph.get("variable_state", {}) or {})
            observed_state = Exp02CounterfactualInterventionRunner._graph_observed_state(
                graph_state or state
            )
            causal_role_graph = Exp02CounterfactualInterventionRunner._compact_causal_role_graph(
                observed_state=observed_state,
                graph=graph,
                record=record,
            )
            if family == "shuffled_compact_role_graph_conditioned_vlm_counterfactual_prompt":
                causal_role_graph = Exp02CounterfactualInterventionRunner._shuffle_compact_role_graph(
                    causal_role_graph
                )
            if family == "contradictory_compact_role_graph_conditioned_vlm_counterfactual_prompt":
                causal_role_graph = Exp02CounterfactualInterventionRunner._contradict_compact_role_graph(
                    causal_role_graph
                )
            return (
                "You are evaluating a driving scene using a compact causal role graph.\n"
                "Use the graph as structured evidence for counterfactual reasoning.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Factual action: {record['factual_action']}\n"
                "compact_causal_role_graph:\n"
                f"{json.dumps(causal_role_graph, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n\n"
                "General action rules:\n"
                f"{Exp02CounterfactualInterventionRunner._format_action_rules_text()}\n\n"
                "Candidate intervention:\n"
                f"set {intervention['variable_name']} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n"
                f"Legality rules: {Exp02CounterfactualInterventionRunner._format_items(intervention.get('legality_rule_ids', []) or [])}\n\n"
                "Counterfactual reasoning protocol:\n"
                "- Apply the intervention to observed.\n"
                "- Use gate.can_change_ego_action as the graph's role-level claim.\n"
                "- If the gate is false, output factual_action as pred_cf_action and must_keep as pred_effect.\n"
                "- If the gate is false, do not use non-intervened observed variables, target values, driving commonsense, or action_rules to override the gate.\n"
                "- If the gate is true, recompute ego_action using action_rules and the graph-action-relevant intervened variables.\n"
                "- pred_effect is the ego-action effect, not whether any scene variable changed.\n"
                "- Include the intervened variable in changed_factors.\n"
                "- Include ego_action in changed_factors exactly when pred_cf_action differs from factual_action.\n"
                "- Do not put any variable in both changed_factors and preserved_factors.\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        if family in {
            "graph_conditioned_vlm_counterfactual_prompt",
            "shuffled_role_graph_conditioned_vlm_counterfactual_prompt",
        }:
            graph_state = dict(graph.get("variable_state", {}) or {})
            observed_state = Exp02CounterfactualInterventionRunner._graph_observed_state(
                graph_state or state
            )
            causal_role_graph = Exp02CounterfactualInterventionRunner._causal_role_graph(
                observed_state=observed_state,
                graph=graph,
                record=record,
            )
            if family == "shuffled_role_graph_conditioned_vlm_counterfactual_prompt":
                causal_role_graph = Exp02CounterfactualInterventionRunner._shuffle_role_graph(
                    causal_role_graph
                )
            return (
                "You are evaluating a driving scene using an explicit causal protocol.\n"
                "Use the causal_role_graph JSON as structured graph-conditioned evidence.\n\n"
                f"Sample: {record['sample_id']}\n"
                f"Factual action: {record['factual_action']}\n"
                "causal_role_graph:\n"
                f"{json.dumps(causal_role_graph, ensure_ascii=False, indent=2, sort_keys=True)}\n\n"
                "Candidate intervention:\n"
                f"set {intervention['variable_name']} from {intervention['source_value']} "
                f"to {intervention['target_value']}\n"
                f"Legality rules: {Exp02CounterfactualInterventionRunner._format_items(intervention.get('legality_rule_ids', []) or [])}\n\n"
                "Counterfactual reasoning protocol:\n"
                "- Apply the intervention to root_scene_variables.\n"
                "- First read closed_world_action_gate.can_intervention_change_ego_action.\n"
                "- If can_intervention_change_ego_action is false, follow required_output_constraints exactly; do not evaluate decision_rules for ego_action and do not infer new stop/yield causes from omitted variables.\n"
                "- If can_intervention_change_ego_action is true, recompute derived_decision_node using decision_rules for the intervened root_scene_variables.\n"
                "- A contextual_only intervention must not change ego_action by itself, even if the target value sounds risky in ordinary driving commonsense.\n"
                "- Ignore open-world commonsense links that are not represented in causal_role_graph.\n"
                "- pred_effect is the ego-action effect, not whether any scene variable changed: it is must_change iff pred_cf_action differs from factual_action; otherwise it is must_keep.\n"
                "- Include ego_action in changed_factors exactly when pred_cf_action differs from factual_action.\n"
                "- Do not put any variable in both changed_factors and preserved_factors.\n\n"
                f"{Exp02CounterfactualInterventionRunner._format_output_instructions()}\n\n"
                "Return JSON only."
            )
        raise ValueError(f"Unsupported prompt family={family}")

    @staticmethod
    def _format_state(state: Dict[str, object]) -> str:
        lines = []
        for key in sorted(state):
            if key in {"primary_factors", "contextual_factors"}:
                continue
            lines.append(f"- {key}: {state[key]}")
        return "\n".join(lines)

    @staticmethod
    def _direct_scene_state(state: Dict[str, object]) -> Dict[str, object]:
        allowed_keys = (
            "pedestrian_presence",
            "pedestrian_crossing_status",
            "traffic_light_state",
            "traffic_sign_state",
            "front_obstacle_presence",
            "adjacent_lane_blocked",
            "vehicle_density",
            "two_wheeler_presence",
            "scene_location",
            "drivable_space_risk",
        )
        return {key: state.get(key) for key in allowed_keys if key in state}

    @staticmethod
    def _graph_observed_state(state: Dict[str, object]) -> Dict[str, object]:
        return Exp02CounterfactualInterventionRunner._direct_scene_state(state)

    @staticmethod
    def _format_items(items: Iterable[object]) -> str:
        values = [str(item) for item in items]
        return ", ".join(values) if values else "none"

    @staticmethod
    def _compact_causal_role_graph(
        observed_state: Dict[str, object],
        graph: Dict[str, object],
        record: Dict[str, object],
    ) -> Dict[str, object]:
        primary_factors = Exp02CounterfactualInterventionRunner._factor_names(
            graph.get("primary_factors", []) or []
        )
        contextual_factors = Exp02CounterfactualInterventionRunner._factor_names(
            graph.get("contextual_factors", []) or []
        )
        intervention_variable = str(record["intervention"]["variable_name"])
        hard_action_factors = set(HARD_ACTION_FACTORS)
        action_relevant_before = {
            factor for factor in primary_factors if factor != "no_active_hazard"
        }
        action_relevant_after = set(action_relevant_before)
        if intervention_variable in hard_action_factors:
            action_relevant_after.add(intervention_variable)
        can_change_action = intervention_variable in action_relevant_after

        return {
            "schema": "compact_causal_role_graph_v2",
            "factual_action": str(record["factual_action"]),
            "observed": observed_state,
            "primary": sorted(action_relevant_before),
            "contextual": sorted(
                factor
                for factor in contextual_factors
                if factor in observed_state and factor not in action_relevant_before
            ),
            "intervention": {
                "variable": intervention_variable,
                "role": Exp02CounterfactualInterventionRunner._variable_role(
                    variable=intervention_variable,
                    primary_factors=primary_factors,
                    contextual_factors=contextual_factors,
                    hard_action_factors=hard_action_factors,
                ),
                "action_relevant_after": intervention_variable in action_relevant_after,
            },
            "roles": {
                "action_relevant_after": sorted(action_relevant_after),
                "contextual_only": sorted(
                    factor
                    for factor in contextual_factors
                    if factor in observed_state and factor not in action_relevant_after
                ),
            },
            "gate": {
                "can_change_ego_action": can_change_action,
                "reason": (
                    "intervention variable is action-relevant"
                    if can_change_action
                    else "intervention variable is contextual-only"
                ),
            },
        }

    @staticmethod
    def _format_action_rules_text() -> str:
        rules = Exp02CounterfactualInterventionRunner._compact_action_rules()
        return "\n".join(f"- {key}: {value}" for key, value in rules.items())

    @staticmethod
    def _compact_action_rules() -> Dict[str, object]:
        return {
            "traffic_light_state": "red|yellow->stop; green->clear",
            "traffic_sign_state": "stop->stop; none|other|slow|construction->clear/context",
            "pedestrian_crossing_status": "crossing->stop; none->clear; unclear->context",
            "front_obstacle_presence": "true->stop; false->clear",
            "adjacent_lane_blocked": "true->yield; false->clear",
            "vehicle_density": "high->yield only if primary/action_relevant; medium|low->context",
            "default": "go when no graph-action-relevant stop or yield condition is active",
        }

    @staticmethod
    def _shuffle_compact_role_graph(role_graph: Dict[str, object]) -> Dict[str, object]:
        shuffled = json.loads(json.dumps(role_graph))
        observed = dict(shuffled.get("observed", {}) or {})
        variables = sorted(str(variable) for variable in observed)
        if len(variables) < 2:
            return shuffled
        rotated_variables = variables[1:] + variables[:1]
        variable_map = dict(zip(variables, rotated_variables))
        inverse_map = {target: source for source, target in variable_map.items()}

        for key in (
            "primary",
            "contextual",
        ):
            shuffled[key] = sorted(
                {
                    variable_map.get(str(variable), str(variable))
                    for variable in shuffled.get(key, []) or []
                }
            )

        roles = dict(shuffled.get("roles", {}) or {})
        roles["action_relevant_after"] = sorted(
            {
                variable_map.get(str(variable), str(variable))
                for variable in roles.get("action_relevant_after", []) or []
            }
        )
        roles["contextual_only"] = sorted(
            {
                variable_map.get(str(variable), str(variable))
                for variable in roles.get("contextual_only", []) or []
            }
        )
        shuffled["roles"] = roles

        intervention = dict(shuffled.get("intervention", {}) or {})
        intervention_variable = str(intervention.get("variable", ""))
        action_relevant_after = set(
            str(variable)
            for variable in roles.get("action_relevant_after", []) or []
        )
        can_change_action = intervention_variable in action_relevant_after
        intervention["action_relevant_after"] = can_change_action
        intervention["role"] = (
            "action_relevant_primary_factor" if can_change_action else "contextual_only_factor"
        )
        shuffled["intervention"] = intervention
        shuffled["gate"] = {
            "can_change_ego_action": can_change_action,
            "reason": (
                "shuffled graph marks the intervention variable as action-relevant"
                if can_change_action
                else "shuffled graph marks the intervention variable as contextual-only"
            ),
        }
        shuffled["control_type"] = "shuffled_variable_roles"
        return shuffled

    @staticmethod
    def _contradict_compact_role_graph(role_graph: Dict[str, object]) -> Dict[str, object]:
        contradicted = json.loads(json.dumps(role_graph))
        intervention = dict(contradicted.get("intervention", {}) or {})
        intervention_variable = str(intervention.get("variable", ""))
        roles = dict(contradicted.get("roles", {}) or {})
        action_relevant_after = set(
            str(variable)
            for variable in roles.get("action_relevant_after", []) or []
        )
        original_gate = bool(
            dict(contradicted.get("gate", {}) or {}).get("can_change_ego_action", False)
        )
        if original_gate:
            action_relevant_after.discard(intervention_variable)
            intervention["role"] = "contextual_only_factor"
        else:
            action_relevant_after.add(intervention_variable)
            intervention["role"] = "action_relevant_primary_factor"
        intervention["action_relevant_after"] = not original_gate
        contradicted["intervention"] = intervention
        roles["action_relevant_after"] = sorted(action_relevant_after)
        roles["contextual_only"] = sorted(
            set(str(variable) for variable in roles.get("contextual_only", []) or [])
            - action_relevant_after
        )
        contradicted["roles"] = roles
        contradicted["gate"] = {
            "can_change_ego_action": not original_gate,
            "reason": "contradictory negative control flips the original graph gate",
        }
        contradicted["control_type"] = "contradictory_action_gate"
        return contradicted

    @staticmethod
    def _causal_role_graph(
        observed_state: Dict[str, object],
        graph: Dict[str, object],
        record: Dict[str, object],
    ) -> Dict[str, object]:
        primary_factors = Exp02CounterfactualInterventionRunner._factor_names(
            graph.get("primary_factors", []) or []
        )
        contextual_factors = Exp02CounterfactualInterventionRunner._factor_names(
            graph.get("contextual_factors", []) or []
        )
        intervention = dict(record["intervention"])
        intervention_variable = str(intervention["variable_name"])
        hard_action_factors = set(HARD_ACTION_FACTORS)
        action_relevant_before = {
            factor for factor in primary_factors if factor != "no_active_hazard"
        }
        action_relevant_after = set(action_relevant_before)
        if intervention_variable in hard_action_factors:
            action_relevant_after.add(intervention_variable)
        intervention_role = Exp02CounterfactualInterventionRunner._variable_role(
            variable=intervention_variable,
            primary_factors=primary_factors,
            contextual_factors=contextual_factors,
            hard_action_factors=hard_action_factors,
        )
        can_change_action = intervention_variable in action_relevant_after
        decision_rules = {
            "traffic_light_state": {
                "red": "stop",
                "yellow": "stop",
                "green": "not_a_stop_condition",
            },
            "pedestrian_crossing_status": {
                "crossing": "stop",
                "none": "not_a_stop_condition",
            },
            "front_obstacle_presence": {
                "true": "stop",
                "false": "not_a_stop_condition",
            },
            "adjacent_lane_blocked": {
                "true": "yield",
                "false": "not_a_yield_condition",
            },
            "vehicle_density": {
                "rule": "changes ego_action only if vehicle_density is listed in primary_action_factors_before_intervention or action_relevance_after_direct_intervention",
                "otherwise": "contextual_only",
            },
            "default": "go when no action-relevant stop or yield condition is active",
        }
        root_scene_variables = (
            observed_state
            if can_change_action
            else {intervention_variable: observed_state.get(intervention_variable)}
        )

        return {
            "schema": "counterfactual_causal_role_graph_v1",
            "factual_action": str(record["factual_action"]),
            "root_scene_variables": root_scene_variables,
            "derived_decision_node": DECISION_NODE,
            "primary_action_factors_before_intervention": sorted(action_relevant_before),
            "contextual_only_factors_before_intervention": sorted(
                factor
                for factor in contextual_factors
                if factor in observed_state and factor not in action_relevant_before
            ),
            "hard_action_factors_if_directly_intervened": sorted(hard_action_factors),
            "intervention_variable": intervention_variable,
            "intervention_variable_role": intervention_role,
            "action_relevance_after_direct_intervention": sorted(action_relevant_after),
            "closed_world_action_gate": {
                "can_intervention_change_ego_action": can_change_action,
                "gate_reason": (
                    "intervention variable is listed in action_relevance_after_direct_intervention"
                    if can_change_action
                    else "intervention variable is not listed in action_relevance_after_direct_intervention"
                ),
                "required_output_constraints": (
                    {}
                    if can_change_action
                    else {
                        "ego_action_policy": "keep factual_action",
                        "effect_policy": "must_keep because ego_action is unchanged",
                        "changed_factors_must_include": [intervention_variable],
                        "changed_factors_must_not_include": [DECISION_NODE],
                    }
                ),
                "if_false": "keep factual_action; set pred_effect to must_keep; do not add ego_action to changed_factors",
                "if_true": "evaluate decision_rules for the intervened root_scene_variables",
                "commonsense_override": "forbidden unless represented by causal_role_graph",
                "omitted_variables_policy": (
                    "non-intervened variables are intentionally omitted because the gate is closed; treat them as preserved and do not use them to change ego_action"
                    if not can_change_action
                    else "all variables needed for action recomputation are shown"
                ),
            },
            "variable_roles": {
                variable: Exp02CounterfactualInterventionRunner._variable_role(
                    variable=variable,
                    primary_factors=primary_factors,
                    contextual_factors=contextual_factors,
                    hard_action_factors=hard_action_factors,
                )
                for variable in sorted(observed_state)
            },
            "decision_rules": decision_rules if can_change_action else {},
        }

    @staticmethod
    def _shuffle_role_graph(role_graph: Dict[str, object]) -> Dict[str, object]:
        """Deterministically corrupt role assignments for negative-control prompts."""

        shuffled = json.loads(json.dumps(role_graph))
        variables = sorted(str(variable) for variable in shuffled.get("variable_roles", {}))
        if len(variables) < 2:
            return shuffled

        rotated_variables = variables[1:] + variables[:1]
        variable_map = dict(zip(variables, rotated_variables))
        inverse_map = {target: source for source, target in variable_map.items()}

        original_roles = dict(shuffled.get("variable_roles", {}) or {})
        shuffled["variable_roles"] = {
            variable: original_roles.get(inverse_map.get(variable, variable), "root_scene_factor")
            for variable in variables
        }
        shuffled["primary_action_factors_before_intervention"] = sorted(
            {
                variable_map.get(str(variable), str(variable))
                for variable in shuffled.get("primary_action_factors_before_intervention", []) or []
            }
        )
        shuffled["contextual_only_factors_before_intervention"] = sorted(
            {
                variable_map.get(str(variable), str(variable))
                for variable in shuffled.get("contextual_only_factors_before_intervention", []) or []
            }
        )
        shuffled["action_relevance_after_direct_intervention"] = sorted(
            {
                variable_map.get(str(variable), str(variable))
                for variable in shuffled.get("action_relevance_after_direct_intervention", []) or []
            }
        )
        shuffled["hard_action_factors_if_directly_intervened"] = sorted(
            {
                variable_map.get(str(variable), str(variable))
                for variable in shuffled.get("hard_action_factors_if_directly_intervened", []) or []
            }
        )
        decision_rules = dict(shuffled.get("decision_rules", {}) or {})
        shuffled_decision_rules = {}
        for variable, rule in decision_rules.items():
            if str(variable) == "default":
                shuffled_decision_rules[str(variable)] = rule
            else:
                shuffled_decision_rules[variable_map.get(str(variable), str(variable))] = rule
        shuffled["decision_rules"] = shuffled_decision_rules

        intervention_variable = str(shuffled.get("intervention_variable", ""))
        action_relevant_after = set(
            str(variable)
            for variable in shuffled.get("action_relevance_after_direct_intervention", []) or []
        )
        can_change_action = intervention_variable in action_relevant_after
        shuffled["intervention_variable_role"] = str(
            shuffled.get("variable_roles", {}).get(intervention_variable, "root_scene_factor")
        )
        gate = dict(shuffled.get("closed_world_action_gate", {}) or {})
        gate.update(
            {
                "can_intervention_change_ego_action": can_change_action,
                "gate_reason": (
                    "role graph marks the intervention variable as action-relevant"
                    if can_change_action
                    else "role graph does not mark the intervention variable as action-relevant"
                ),
                "required_output_constraints": (
                    {}
                    if can_change_action
                    else {
                        "ego_action_policy": "keep factual_action",
                        "effect_policy": "must_keep because ego_action is unchanged",
                        "changed_factors_must_include": [intervention_variable],
                        "changed_factors_must_not_include": [DECISION_NODE],
                    }
                ),
                "if_false": "keep factual_action; set pred_effect to must_keep; do not add ego_action to changed_factors",
                "if_true": "evaluate decision_rules for the intervened root_scene_variables",
            }
        )
        shuffled["closed_world_action_gate"] = gate
        return shuffled

    @staticmethod
    def _factor_names(factors: Iterable[object]) -> set[str]:
        names = set()
        for factor in factors:
            name = str(factor).split(":", maxsplit=1)[0].strip()
            if name:
                names.add(name)
        return names

    @staticmethod
    def _variable_role(
        variable: str,
        primary_factors: set[str],
        contextual_factors: set[str],
        hard_action_factors: set[str],
    ) -> str:
        if variable in primary_factors and variable != "no_active_hazard":
            return "action_relevant_primary_factor"
        if variable in hard_action_factors:
            return "hard_action_factor_if_directly_intervened"
        if variable in contextual_factors:
            return "contextual_only_factor"
        return "root_scene_factor"

    @staticmethod
    def _prompt_output_schema() -> Dict[str, object]:
        return {
            "pred_cf_action": "go|stop|yield",
            "pred_effect": "ego-action effect: must_change iff pred_cf_action differs from factual_action; otherwise must_keep",
            "pred_consequence_type": "safety/causal consequence category",
            "changed_factors": ["variable_name"],
            "preserved_factors": ["variable_name"],
            "rationale": "short explanation grounded in the intervention",
            "used_graph_gate": "can_change|must_keep|not_provided",
            "used_nodes": ["variable_name"],
            "used_edges": ["source_variable->target_variable"],
            "ignored_distractors": ["variable_name"],
            "causal_decision_rule": "graph_gate_overrides_commonsense|action_rule_applied|state_only_inference|unknown",
        }

    @staticmethod
    def _format_output_instructions() -> str:
        schema = Exp02CounterfactualInterventionRunner._prompt_output_schema()
        consequence_types = [
            "right_of_way_violation",
            "right_of_way_clearance",
            "traffic_sign_constraint",
            "traffic_sign_clearance",
            "pedestrian_conflict",
            "pedestrian_conflict_removed",
            "pedestrian_context",
            "front_blockage",
            "front_blockage_removed",
            "maneuver_space_constraint",
            "maneuver_space_clearance",
            "traffic_pressure",
            "two_wheeler_context",
            "drivable_space_risk",
            "contextual_change",
        ]
        return (
            "Required JSON schema:\n"
            f"{json.dumps(schema, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n"
            "Allowed pred_consequence_type values: "
            f"{Exp02CounterfactualInterventionRunner._format_items(consequence_types)}."
        )

    @staticmethod
    def _summarize_intervention_set(
        set_id: str,
        set_path: Path,
        records: List[Dict[str, object]],
    ) -> Dict[str, object]:
        variable_counter = Counter(str(record["intervention"]["variable_name"]) for record in records)
        effect_counter = Counter(str(record["expected_effect"]) for record in records)
        intervention_type_counter = Counter(
            str(record.get("expected_intervention_type", "unknown")) for record in records
        )
        consequence_counter = Counter(
            str(record.get("expected_consequence_type", "unknown")) for record in records
        )
        return {
            "intervention_set_id": set_id,
            "records_path": str(set_path),
            "record_count": len(records),
            "sample_count": len({str(record["sample_id"]) for record in records}),
            "intervention_variable_distribution": dict(variable_counter),
            "expected_effect_distribution": dict(effect_counter),
            "expected_intervention_type_distribution": dict(intervention_type_counter),
            "expected_consequence_type_distribution": dict(consequence_counter),
        }

    @staticmethod
    def _summarize_condition(
        condition_id: str,
        condition_description: str,
        condition_dir: Path,
        records_path: Path,
        records: List[Dict[str, object]],
    ) -> Dict[str, object]:
        denominator = float(len(records)) if records else 1.0
        is_prompt_export = bool(records and "prompt" in records[0])
        by_variable: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {
                "total": 0,
                "action_correct": 0,
                "effect_correct": 0,
                "consequence_correct": 0,
                "changed_factor_correct": 0,
                "preservation_correct": 0,
            }
        )
        by_consequence: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {
                "total": 0,
                "action_correct": 0,
                "effect_correct": 0,
                "consequence_correct": 0,
            }
        )
        by_intervention_type: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {
                "total": 0,
                "action_correct": 0,
                "effect_correct": 0,
                "consequence_correct": 0,
            }
        )
        for record in records:
            variable = str(record["intervention"]["variable_name"])
            consequence = str(record.get("expected_consequence_type", "unknown"))
            intervention_type = str(record.get("expected_intervention_type", "unknown"))
            by_variable[variable]["total"] += 1
            by_consequence[consequence]["total"] += 1
            by_intervention_type[intervention_type]["total"] += 1
            if not is_prompt_export:
                by_variable[variable]["action_correct"] += int(record["action_correct"])
                by_variable[variable]["effect_correct"] += int(record["effect_correct"])
                consequence_correct = int(
                    str(record.get("pred_consequence_type", ""))
                    == str(record.get("expected_consequence_type", ""))
                )
                by_variable[variable]["consequence_correct"] += consequence_correct
                by_variable[variable]["changed_factor_correct"] += int(
                    record.get("changed_factor_correct", record.get("rationale_change_correct", 0))
                )
                by_variable[variable]["preservation_correct"] += int(
                    record.get("preservation_correct", 0)
                )
                by_consequence[consequence]["action_correct"] += int(record["action_correct"])
                by_consequence[consequence]["effect_correct"] += int(record["effect_correct"])
                by_consequence[consequence]["consequence_correct"] += consequence_correct
                by_intervention_type[intervention_type]["action_correct"] += int(
                    record["action_correct"]
                )
                by_intervention_type[intervention_type]["effect_correct"] += int(
                    record["effect_correct"]
                )
                by_intervention_type[intervention_type][
                    "consequence_correct"
                ] += consequence_correct
        per_variable = {
            variable: {
                "record_count": counts["total"],
                "action_accuracy": counts["action_correct"] / float(counts["total"]),
                "effect_accuracy": counts["effect_correct"] / float(counts["total"]),
                "consequence_accuracy": counts["consequence_correct"] / float(counts["total"]),
                "changed_factor_accuracy": counts["changed_factor_correct"]
                / float(counts["total"]),
                "preservation_accuracy": counts["preservation_correct"] / float(counts["total"]),
            }
            for variable, counts in sorted(by_variable.items())
        }
        per_consequence = {
            consequence: {
                "record_count": counts["total"],
                "action_accuracy": counts["action_correct"] / float(counts["total"]),
                "effect_accuracy": counts["effect_correct"] / float(counts["total"]),
                "consequence_accuracy": counts["consequence_correct"] / float(counts["total"]),
            }
            for consequence, counts in sorted(by_consequence.items())
        }
        per_intervention_type = {
            intervention_type: {
                "record_count": counts["total"],
                "action_accuracy": counts["action_correct"] / float(counts["total"]),
                "effect_accuracy": counts["effect_correct"] / float(counts["total"]),
                "consequence_accuracy": counts["consequence_correct"] / float(counts["total"]),
            }
            for intervention_type, counts in sorted(by_intervention_type.items())
        }
        summary = {
            "condition_id": condition_id,
            "condition_description": condition_description,
            "output_dir": str(condition_dir),
            "records_path": str(records_path),
            "record_count": len(records),
            "sample_count": len({str(record["sample_id"]) for record in records}),
        }
        if is_prompt_export:
            summary.update(
                {
                    "prompt_export_only": True,
                    "prompt_count": len(records),
                    "per_variable": {
                        variable: {"record_count": counts["total"]}
                        for variable, counts in sorted(by_variable.items())
                    },
                    "per_consequence_type": {
                        consequence: {"record_count": counts["total"]}
                        for consequence, counts in sorted(by_consequence.items())
                    },
                    "per_intervention_type": {
                        intervention_type: {"record_count": counts["total"]}
                        for intervention_type, counts in sorted(by_intervention_type.items())
                    },
                }
            )
            return summary
        summary.update({
            "counterfactual_action_accuracy": sum(
                int(record["action_correct"]) for record in records
            )
            / denominator,
            "intervention_effect_accuracy": sum(
                int(record["effect_correct"]) for record in records
            )
            / denominator,
            "consequence_type_accuracy": sum(
                int(
                    str(record.get("pred_consequence_type", ""))
                    == str(record.get("expected_consequence_type", ""))
                )
                for record in records
            )
            / denominator,
            "changed_factor_accuracy": sum(
                int(record.get("changed_factor_correct", record.get("rationale_change_correct", 0)))
                for record in records
            )
            / denominator,
            "preservation_accuracy": sum(
                int(record.get("preservation_correct", 0)) for record in records
            )
            / denominator,
            "rationale_change_accuracy": sum(
                int(record.get("changed_factor_correct", record.get("rationale_change_correct", 0)))
                for record in records
            )
            / denominator,
            "per_variable": per_variable,
            "per_consequence_type": per_consequence,
            "per_intervention_type": per_intervention_type,
        })
        return summary

    @staticmethod
    def _intervention_type(expected_effect: str) -> str:
        if expected_effect == "must_change":
            return "causal_action_change"
        if expected_effect == "must_keep":
            return "nuisance_or_context_preservation"
        return "unknown_effect"

    @staticmethod
    def _consequence_type(intervention: Dict[str, object]) -> str:
        variable_name = str(intervention.get("variable_name", ""))
        target_value = intervention.get("target_value")
        if variable_name == "traffic_light_state":
            if str(target_value) in {"red", "yellow"}:
                return "right_of_way_violation"
            return "right_of_way_clearance"
        if variable_name == "traffic_sign_state":
            if str(target_value) == "stop":
                return "traffic_sign_constraint"
            return "traffic_sign_clearance"
        if variable_name == "pedestrian_crossing_status":
            if str(target_value) == "crossing":
                return "pedestrian_conflict"
            return "pedestrian_conflict_removed"
        if variable_name == "pedestrian_presence":
            return "pedestrian_context"
        if variable_name == "front_obstacle_presence":
            return (
                "front_blockage"
                if Exp02CounterfactualInterventionRunner._target_is_true(target_value)
                else "front_blockage_removed"
            )
        if variable_name == "adjacent_lane_blocked":
            return (
                "maneuver_space_constraint"
                if Exp02CounterfactualInterventionRunner._target_is_true(target_value)
                else "maneuver_space_clearance"
            )
        if variable_name == "vehicle_density":
            return "traffic_pressure"
        if variable_name == "two_wheeler_presence":
            return "two_wheeler_context"
        if variable_name == "drivable_space_risk":
            return "drivable_space_risk"
        return "contextual_change"

    @staticmethod
    def _target_is_true(value: object) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "1", "yes"}
