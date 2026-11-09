"""Build cluster-aware sensitivity statistics for the driving Track M effects.

The frozen driving manifests can contain two interventions for one nuScenes
sample and multiple samples from one scene. The paper's exact McNemar tests are
record-level descriptive tests; this script adds sample- and scene-cluster
inference so the headline claim does not rely on treating related records as
independent.

Missing or unparseable outputs remain in the denominator and count as wrong.
The point estimate is therefore identical to the full-record paired estimate.
Confidence intervals resample clusters with replacement and retain all records
inside each sampled cluster. Two-sided p-values use a deterministic Monte Carlo
sign-flip test on cluster-level sums of paired correctness differences.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / "artifacts/results/formal_v2_trainval/current/02_exp02"
DEFAULT_TABLES = CURRENT / "tables"

RUNS = {
    "Core-312": CURRENT
    / "runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610",
    "Scale-262": CURRENT
    / "runs/exp02_formal_v2_trainval_silver1000_masked_track_20260612",
}

CONTRASTS = {
    "supplied_structure_gain": (
        "M_B3_compact_role_graph",
        "M_B2a_state_only_no_rules",
    ),
    "rules_controlled_increment": (
        "M_B3_compact_role_graph",
        "M_B2b_state_plus_rules",
    ),
    "correct_vs_gate_flipped": (
        "M_B3_compact_role_graph",
        "M_B6_contradictory_compact_role_graph",
    ),
}

BOOTSTRAP_SAMPLES = 20_000
SIGN_FLIP_SAMPLES = 200_000
SEED = 20260714


def load_condition(run_dir: Path, condition: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for path in sorted((run_dir / condition).glob("eval_*_raw_prediction.json")):
        model = path.name.removeprefix("eval_").removesuffix("_raw_prediction.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        by_model[model] = {str(row["record_id"]): row for row in payload.get("rows", [])}
    return by_model


def scene_id(sample_id: str) -> str:
    return sample_id.split(":", 1)[0]


def cluster_bootstrap_ci(
    differences: Sequence[int],
    groups: Sequence[str],
    *,
    seed: int,
    samples: int = BOOTSTRAP_SAMPLES,
) -> Tuple[float, float]:
    members: Dict[str, List[int]] = {}
    for difference, group in zip(differences, groups):
        members.setdefault(group, []).append(difference)
    cluster_ids = sorted(members)
    sums = np.asarray([sum(members[key]) for key in cluster_ids], dtype=float)
    counts = np.asarray([len(members[key]) for key in cluster_ids], dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty(samples, dtype=float)
    chunk_size = 1_000
    for start in range(0, samples, chunk_size):
        stop = min(samples, start + chunk_size)
        indices = rng.integers(0, len(cluster_ids), size=(stop - start, len(cluster_ids)))
        draws[start:stop] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975], method="lower"))


def cluster_sign_flip_p(
    differences: Sequence[int],
    groups: Sequence[str],
    *,
    seed: int,
    samples: int = SIGN_FLIP_SAMPLES,
) -> float:
    sums: Dict[str, int] = {}
    for difference, group in zip(differences, groups):
        sums[group] = sums.get(group, 0) + difference
    cluster_sums = np.asarray([value for value in sums.values() if value != 0], dtype=int)
    if not len(cluster_sums):
        return 1.0
    observed = abs(sum(cluster_sums))
    if len(cluster_sums) <= 20:
        extreme = 0
        total = 1 << len(cluster_sums)
        for mask in range(total):
            statistic = sum(
                value if (mask >> index) & 1 else -value
                for index, value in enumerate(cluster_sums)
            )
            extreme += abs(statistic) >= observed
        return extreme / total
    rng = np.random.default_rng(seed)
    extreme = 0
    chunk_size = 10_000
    for start in range(0, samples, chunk_size):
        count = min(chunk_size, samples - start)
        signs = rng.integers(0, 2, size=(count, len(cluster_sums)), dtype=np.int8)
        signs = signs * 2 - 1
        statistics = np.abs(signs @ cluster_sums)
        extreme += int(np.count_nonzero(statistics >= observed))
    return (extreme + 1) / (samples + 1)


def fmt(value: float) -> str:
    return f"{value:.6f}"


def build_rows() -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for dataset_index, (dataset, run_dir) in enumerate(RUNS.items()):
        loaded = {
            condition: load_condition(run_dir, condition)
            for pair in CONTRASTS.values()
            for condition in pair
        }
        for contrast_index, (contrast, (point_name, base_name)) in enumerate(CONTRASTS.items()):
            point_models = loaded[point_name]
            base_models = loaded[base_name]
            for model_index, model in enumerate(sorted(set(point_models) & set(base_models))):
                point = point_models[model]
                base = base_models[model]
                common = sorted(set(point) & set(base))
                if not common:
                    continue
                differences = [
                    int(point[key].get("action_correct", 0))
                    - int(base[key].get("action_correct", 0))
                    for key in common
                ]
                sample_groups = [str(point[key].get("sample_id", "")) for key in common]
                scene_groups = [scene_id(group) for group in sample_groups]
                offset = dataset_index * 10_000 + contrast_index * 1_000 + model_index * 10
                sample_low, sample_high = cluster_bootstrap_ci(
                    differences, sample_groups, seed=SEED + offset + 1
                )
                scene_low, scene_high = cluster_bootstrap_ci(
                    differences, scene_groups, seed=SEED + offset + 2
                )
                output.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "contrast": contrast,
                        "point_condition": point_name,
                        "baseline_condition": base_name,
                        "record_count": len(common),
                        "sample_cluster_count": len(set(sample_groups)),
                        "scene_cluster_count": len(set(scene_groups)),
                        "delta": fmt(sum(differences) / len(differences)),
                        "sample_cluster_ci_low": fmt(sample_low),
                        "sample_cluster_ci_high": fmt(sample_high),
                        "sample_cluster_sign_flip_p": fmt(
                            cluster_sign_flip_p(
                                differences, sample_groups, seed=SEED + offset + 3
                            )
                        ),
                        "scene_cluster_ci_low": fmt(scene_low),
                        "scene_cluster_ci_high": fmt(scene_high),
                        "scene_cluster_sign_flip_p": fmt(
                            cluster_sign_flip_p(
                                differences, scene_groups, seed=SEED + offset + 4
                            )
                        ),
                    }
                )
    return output


def build_overlap_rows() -> List[Dict[str, Any]]:
    samples: Dict[str, set[str]] = {}
    scenes: Dict[str, set[str]] = {}
    records: Dict[str, List[str]] = {}
    for dataset, run_dir in RUNS.items():
        loaded = load_condition(run_dir, "M_B3_compact_role_graph")
        if not loaded:
            continue
        first_model = loaded[sorted(loaded)[0]]
        sample_values = [str(row.get("sample_id", "")) for row in first_model.values()]
        samples[dataset] = set(sample_values)
        scenes[dataset] = {scene_id(value) for value in sample_values}
        records[dataset] = sample_values
    core, scale = "Core-312", "Scale-262"
    shared_samples = samples[core] & samples[scale]
    shared_scenes = scenes[core] & scenes[scale]
    return [
        {
            "split_a": core,
            "split_b": scale,
            "sample_overlap": len(shared_samples),
            "scene_overlap": len(shared_scenes),
            "split_b_records_in_shared_scenes": sum(
                scene_id(sample) in shared_scenes for sample in records[scale]
            ),
            "split_b_record_count": len(records[scale]),
        }
    ]


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise RuntimeError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    args = parser.parse_args()
    tables_dir = args.tables_dir if args.tables_dir.is_absolute() else ROOT / args.tables_dir
    statistics_path = tables_dir / "exp02_cluster_sensitivity.csv"
    overlap_path = tables_dir / "exp02_core_scale_overlap.csv"
    write_csv(statistics_path, build_rows())
    write_csv(overlap_path, build_overlap_rows())
    print(statistics_path)
    print(overlap_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
