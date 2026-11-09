"""Experiment 01: structured causal graph construction."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from cardle.data import build_dataset_adapter
from cardle.definitions.constants import CORE_CAUSAL_VARIABLES
from cardle.evaluation.exp01_gold_metrics import (
    compute_gold_metric_row,
    summarize_gold_metric_rows,
    summarize_gold_metric_rows_by_key,
)
from cardle.graphs import build_graph_builder
from cardle.interventions import build_intervention_engine
from cardle.models import build_frozen_model
from cardle.perception import EmptyPerceptionPrefillStore, PerceptionPrefillStore
from cardle.utils.checkpoint import JsonCheckpointStore
from cardle.utils.artifact_naming import format_artifact_name
from cardle.utils.io_utils import append_jsonl, read_json, read_jsonl, resolve_path, write_json
from cardle.verifiers import build_verifier

from .base import BaseExperimentRunner


class Exp01GraphConstructionRunner(BaseExperimentRunner):
    """Run the first method experiment around explicit graph construction.

    This experiment is deliberately composed from small swappable modules:
    dataset adapter -> graph builder -> intervention engine -> frozen model ->
    verifier. The same chain can later be reused by other experiments.
    """

    def run(self) -> Dict[str, object]:
        experiment_cfg = dict(self.config.get("experiment", {}))
        dataset_cfg = dict(self.config.get("dataset", {}))
        root_run_dir = self.global_settings.paths.runs_dir / str(
            experiment_cfg.get("output_subdir", experiment_cfg.get("id", "exp01"))
        )
        root_run_dir.mkdir(parents=True, exist_ok=True)

        scene_names_by_split = self._load_scene_names(dataset_cfg)
        adapter = build_dataset_adapter(
            adapter_name=str(dataset_cfg.get("adapter", "nuscenes")),
            settings=self.global_settings,
            config=dataset_cfg,
        )

        variant_summaries: List[Dict[str, object]] = []
        gold_labels = self._load_gold_labels(dict(self.config.get("gold_labels", {})))
        for variant_cfg in self.config.get("variants", []):
            if not bool(dict(variant_cfg).get("enabled", True)):
                variant_summaries.append(
                    {
                        "variant_id": str(dict(variant_cfg).get("id", "unknown")),
                        "variant_description": str(dict(variant_cfg).get("description", "")),
                        "skipped": True,
                        "skip_reason": str(dict(variant_cfg).get("skip_reason", "variant_disabled")),
                    }
                )
                continue
            variant_summaries.append(
                self._run_variant(
                    adapter=adapter,
                    root_run_dir=root_run_dir,
                    experiment_cfg=experiment_cfg,
                    dataset_cfg=dataset_cfg,
                    scene_names_by_split=scene_names_by_split,
                    gold_labels=gold_labels,
                    variant_cfg=dict(variant_cfg),
                )
            )

        experiment_id = str(experiment_cfg.get("id", "exp01_causal_graph_construction"))
        summary = {
            "experiment_id": experiment_id,
            "description": experiment_cfg.get("description", ""),
            "config_path": str(self.config_path),
            "output_dir": str(root_run_dir),
            "variant_summaries": variant_summaries,
        }
        root_summary_name = self._artifact_name(
            experiment_cfg=experiment_cfg,
            key="experiment_summary_filename",
            default="summary.json",
        )
        write_json(root_run_dir / root_summary_name, summary)
        return summary

    def _run_variant(
        self,
        adapter,
        root_run_dir: Path,
        experiment_cfg: Dict[str, object],
        dataset_cfg: Dict[str, object],
        scene_names_by_split: Dict[str, List[str]],
        gold_labels: Dict[str, Dict[str, object]],
        variant_cfg: Dict[str, object],
    ) -> Dict[str, object]:
        runtime_cfg = self.merge_config(
            dict(self.config.get("runtime", {})),
            dict(variant_cfg.get("runtime", {})),
        )
        graph_builder_cfg = self.merge_config(
            dict(self.config.get("graph_builder", {})),
            dict(variant_cfg.get("graph_builder", {})),
        )
        intervention_cfg = self.merge_config(
            dict(self.config.get("intervention_engine", {})),
            dict(variant_cfg.get("intervention_engine", {})),
        )
        model_cfg = self.merge_config(
            dict(self.config.get("model", {})),
            dict(variant_cfg.get("model", {})),
        )
        verifier_cfg = self.merge_config(
            dict(self.config.get("verifier", {})),
            dict(variant_cfg.get("verifier", {})),
        )
        perception_cfg = self.merge_config(
            dict(self.config.get("perception_prefill", {})),
            dict(variant_cfg.get("perception_prefill", {})),
        )

        variant_id = str(variant_cfg["id"])
        experiment_id = str(experiment_cfg.get("id", "exp01_causal_graph_construction"))
        variant_run_dir = root_run_dir / variant_id
        variant_run_dir.mkdir(parents=True, exist_ok=True)

        resume = bool(runtime_cfg.get("resume", self.global_settings.runtime.default_resume))
        checkpoint_path = variant_run_dir / self._artifact_name(
            experiment_cfg=experiment_cfg,
            key="checkpoint_filename",
            default="checkpoint.json",
            variant_id=variant_id,
        )
        records_path = variant_run_dir / self._artifact_name(
            experiment_cfg=experiment_cfg,
            key="records_filename",
            default="records.jsonl",
            variant_id=variant_id,
        )

        if not resume and records_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing records without resume: {records_path}"
            )

        checkpoint_store = JsonCheckpointStore(path=checkpoint_path, experiment_id=variant_id)
        graph_builder = build_graph_builder(graph_builder_cfg)
        intervention_engine = build_intervention_engine(intervention_cfg)
        frozen_model = build_frozen_model(model_cfg)
        verifier = build_verifier(verifier_cfg)
        perception_store = self._build_perception_store(perception_cfg)

        resolved_config = {
            "experiment": experiment_cfg,
            "dataset": dataset_cfg,
            "gold_labels": dict(self.config.get("gold_labels", {})),
            "runtime": runtime_cfg,
            "variant": variant_cfg,
            "graph_builder": graph_builder_cfg,
            "intervention_engine": intervention_cfg,
            "perception_prefill": perception_cfg,
            "model": model_cfg,
            "verifier": verifier_cfg,
        }
        resolved_config_path = variant_run_dir / self._artifact_name(
            experiment_cfg=experiment_cfg,
            key="resolved_config_filename",
            default="resolved_config.yaml",
            variant_id=variant_id,
        )
        self.write_resolved_config(resolved_config_path, resolved_config)

        flush_interval = int(
            runtime_cfg.get(
                "checkpoint_flush_interval",
                self.global_settings.runtime.checkpoint_flush_interval,
            )
        )
        samples_per_scene = int(
            dataset_cfg.get("samples_per_scene", self.global_settings.runtime.default_samples_per_scene)
        )
        max_scenes_per_split = dataset_cfg.get("max_scenes_per_split")
        processed_since_flush = 0

        for normalized_sample in adapter.iter_normalized_samples(
            scene_names_by_split=scene_names_by_split,
            samples_per_scene=samples_per_scene,
            max_scenes_per_split=max_scenes_per_split,
        ):
            if resume and checkpoint_store.is_completed(normalized_sample.sample_id):
                continue

            perception_prefill = perception_store.get_prefill(normalized_sample.sample_id)
            graph_record = graph_builder.build(
                normalized_sample,
                perception_prefill=perception_prefill,
            )
            graph_record.candidate_interventions = intervention_engine.generate(
                normalized_sample,
                graph_record,
            )
            model_output = frozen_model.generate(normalized_sample, graph_record)
            verifier_output = verifier.verify(normalized_sample, graph_record, model_output)

            append_jsonl(
                records_path,
                {
                    "variant_id": variant_id,
                    "sample": normalized_sample.to_dict(),
                    "perception_prefill": perception_prefill,
                    "graph": graph_record.to_dict(),
                    "model_output": model_output.to_dict(),
                    "verifier_output": verifier_output.to_dict(),
                },
            )
            checkpoint_store.mark_completed(normalized_sample.sample_id)
            processed_since_flush += 1

            if processed_since_flush >= flush_interval:
                checkpoint_store.flush()
                processed_since_flush = 0

        checkpoint_store.update_metadata(output_records=str(records_path))
        checkpoint_store.flush()

        records = read_jsonl(records_path)
        summary = self._summarize_variant(
            variant_id=variant_id,
            variant_description=str(variant_cfg.get("description", "")),
            variant_run_dir=variant_run_dir,
            records=records,
            gold_labels=gold_labels,
        )
        write_json(
            variant_run_dir
            / self._artifact_name(
                experiment_cfg=experiment_cfg,
                key="summary_filename",
                default="summary.json",
                variant_id=variant_id,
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
        experiment_id = str(experiment_cfg.get("id", "exp01_causal_graph_construction"))
        template = str(experiment_cfg.get(key, default))
        return format_artifact_name(
            template,
            experiment_id=experiment_id,
            variant_id=variant_id,
        )

    def _load_scene_names(self, dataset_cfg: Dict[str, object]) -> Dict[str, List[str]]:
        split_file = resolve_path(self.project_root, str(dataset_cfg["split_file"]))
        split_payload = read_json(split_file)
        requested_splits = list(dataset_cfg.get("splits", ["train", "val", "test"]))
        return {
            split_name: list(split_payload["scene_names"].get(split_name, []))
            for split_name in requested_splits
        }

    def _load_gold_labels(self, gold_cfg: Dict[str, object]) -> Dict[str, Dict[str, object]]:
        if not bool(gold_cfg.get("enabled", False)):
            return {}

        annotations_dir = resolve_path(self.project_root, str(gold_cfg["annotations_dir"]))
        labels: Dict[str, Dict[str, object]] = {}
        for annotation_path in sorted(annotations_dir.glob("*.json")):
            annotation = read_json(annotation_path)
            sample_id = str(annotation["sample_id"])
            if sample_id in labels:
                raise ValueError(f"Duplicate gold annotation for sample_id={sample_id}")
            labels[sample_id] = annotation
        return labels

    def _build_perception_store(self, perception_cfg: Dict[str, object]):
        if not bool(perception_cfg.get("enabled", False)):
            return EmptyPerceptionPrefillStore()
        prefill_path = resolve_path(self.project_root, str(perception_cfg["path"]))
        return PerceptionPrefillStore.from_jsonl(
            path=prefill_path,
            field=str(perception_cfg.get("field", "normalized_prefill")),
        )

    def _summarize_variant(
        self,
        variant_id: str,
        variant_description: str,
        variant_run_dir: Path,
        records: List[Dict[str, object]],
        gold_labels: Dict[str, Dict[str, object]],
    ) -> Dict[str, object]:
        split_counts: Dict[str, int] = defaultdict(int)
        action_counter: Counter[str] = Counter()
        total_nodes = 0
        total_edges = 0
        total_interventions = 0
        total_verifier_score = 0.0
        total_graph_coverage = 0.0
        total_primary_factors = 0
        unique_scene_names = set()
        gold_metric_rows: List[Dict[str, object]] = []
        layer_counter: Counter[str] = Counter()
        edge_relation_counter: Counter[str] = Counter()
        layer_transition_counter: Counter[str] = Counter()

        for record in records:
            sample = record["sample"]
            graph = record["graph"]
            verifier_output = record["verifier_output"]

            split_counts[sample["split"]] += 1
            action_counter[graph["suggested_action"]] += 1
            unique_scene_names.add(sample["scene_name"])
            total_nodes += len(graph["nodes"])
            total_edges += len(graph["edges"])
            total_interventions += len(graph["candidate_interventions"])
            total_verifier_score += float(verifier_output["score"])
            total_primary_factors += len(graph["primary_factors"])
            total_graph_coverage += self._graph_coverage(graph["variable_state"])
            layer_counter.update(
                str(node.get("layer", "unlayered") or "unlayered")
                for node in graph.get("nodes", [])
            )
            for edge in graph.get("edges", []):
                edge_relation_counter[str(edge.get("relation", ""))] += 1
                transition = str(edge.get("evidence", {}).get("layer_transition", ""))
                if transition:
                    layer_transition_counter[transition] += 1
            gold = gold_labels.get(sample["sample_id"])
            if gold is not None:
                gold_metric_rows.append(compute_gold_metric_row(record, gold))

        sample_count = len(records)
        denominator = float(sample_count) if sample_count else 1.0

        summary = {
            "variant_id": variant_id,
            "variant_description": variant_description,
            "output_dir": str(variant_run_dir),
            "sample_count": sample_count,
            "scene_count": len(unique_scene_names),
            "split_counts": dict(split_counts),
            "action_distribution": dict(action_counter),
            "mean_node_count": total_nodes / denominator,
            "mean_edge_count": total_edges / denominator,
            "mean_intervention_count": total_interventions / denominator,
            "mean_verifier_score": total_verifier_score / denominator,
            "mean_graph_coverage": total_graph_coverage / denominator,
            "mean_primary_factor_count": total_primary_factors / denominator,
            "node_layer_distribution": dict(layer_counter),
            "edge_relation_distribution": dict(edge_relation_counter),
            "edge_layer_transition_distribution": dict(layer_transition_counter),
            "gold_factor_metrics_available": bool(gold_metric_rows),
            "gold_label_sample_count": len(gold_metric_rows),
        }
        if gold_metric_rows:
            summary.update(summarize_gold_metric_rows(gold_metric_rows))
            summary["gold_metrics_by_primary_sampling_stratum"] = (
                summarize_gold_metric_rows_by_key(
                    gold_metric_rows,
                    key="primary_sampling_stratum",
                )
            )
            summary["gold_metrics_by_scene_type"] = summarize_gold_metric_rows_by_key(
                gold_metric_rows,
                key="scene_type",
            )
        return summary

    @staticmethod
    def _graph_coverage(variable_state: Dict[str, object]) -> float:
        if not variable_state:
            return 0.0
        covered_variables = sum(1 for key in CORE_CAUSAL_VARIABLES if key in variable_state)
        return covered_variables / float(len(CORE_CAUSAL_VARIABLES))
