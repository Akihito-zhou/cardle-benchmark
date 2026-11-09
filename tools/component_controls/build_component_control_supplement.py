"""Scene-level component-control numbers for supplementary Table S9.

No new inference. Reads the raw_prediction evals of the component controls and
reports them with the paper's main inference: differences between conditions
on the same records, a scene-level bootstrap 95% interval, and a scene-level
sign-flip test (helpers of tools/build_exp02_cluster_sensitivity.py).

Sources are the same-job reruns of M-B3, M-B6 and C2. Boolean package gains are
M-B3B minus M-B2aB, both run with Boolean values masked in the same job.
Exp3 metrics are the paper's Agr, Contra and PathCov.

    python tools/component_controls/build_component_control_supplement.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from build_exp02_cluster_sensitivity import cluster_bootstrap_ci, cluster_sign_flip_p, scene_id  # noqa: E402

CONTROLS = ROOT / "artifacts/results/formal_v2_trainval/current/05_component_controls"
FLAT = CONTROLS / "exp02_flat_role_annotations"
BOOL = CONTROLS / "exp02_boolean_masked"
EDGE = CONTROLS / "exp02_edge_encoded_roles"
ANCHOR = FLAT / "anchor_rerun"
ABL = CONTROLS / "exp03_edge_ablation"
B3 = ANCHOR / "M_B3_compact_role_graph"
B6 = ANCHOR / "M_B6_contradictory_compact_role_graph"
MASKED_B6 = (ROOT / "artifacts/results/formal_v2_trainval/current/02_exp02/runs"
             / "exp02_formal_v2_trainval_gold500_masked_track_v2_20260610/M_B6_contradictory_compact_role_graph")
SEED = 20260611

MODELS = {
    "qwen3vl_8b": "Qwen3-VL-8B",
    "varco2_14b": "VARCO-14B",
    "qwen3vl_32b": "Qwen3-VL-32B",
    "gemma3_12b": "Gemma-3-12B",
    "internvl35_8b": "InternVL3.5-8B",
    "internvl35_2b": "InternVL3.5-2B",
    "qwen3vl_2b": "Qwen3-VL-2B",
    "llava_ov_7b": "LLaVA-OV-7B",
}
EXP3_MODELS = ("internvl35_8b", "qwen3vl_8b", "varco2_14b", "qwen3vl_2b")

# (contrast, control folder, source folder, value function, records restricted to must_change)
ACC = lambda row: int(row["action_correct"])  # noqa: E731
# Follow on action-changing records: the parsed action equals M_i(y_i^-), which is the
# factual action there (paper Eq. changed-target-rate); needs the prompt record.
FOLLOW = "follow"
EXP02 = [
    ("flat_vs_correct", FLAT / "M_B3F_flat_role_annotations", B3, ACC, False),
    ("edge_vs_correct", EDGE / "M_B3E_edge_encoded_role_graph", B3, ACC, False),
    ("boolean_gain", BOOL / "M_B3B_boolean_masked_compact_role_graph", BOOL / "M_B2aB_boolean_masked_state_only", ACC, False),
    ("boolean_vs_correct", BOOL / "M_B3B_boolean_masked_compact_role_graph", B3, ACC, False),
    ("follow_flat", FLAT / "M_B6F_contradictory_flat_role_annotations", B6, FOLLOW, True),
    ("follow_edge", EDGE / "M_B6E_edge_encoded_changed_graph", B6, FOLLOW, True),
]
EXP3_METRICS = {
    "Agr": lambda row: float(row["advice_action_consistency"]),
    "Contra": lambda row: float(row["graph_contradiction"]),
    "PathCov": lambda row: float(row["causal_chain_completeness"]),
}


def rows(path: Path) -> dict[str, dict]:
    return {row["record_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]}


def factual_actions() -> dict[str, str]:
    # The anchor reruns have no records file; they use the frozen masked-track M-B6 records.
    with (MASKED_B6 / "records.jsonl").open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return {r["record_id"]: r["factual_action"] for r in records}


def contrast(experiment: str, name: str, model: str, control: list[float], source: list[float], groups: list[str]) -> dict:
    # Differences are rescaled to integers so that the shared integer sign-flip helper applies.
    scale = 1_000_000
    differences = [round((c - s) * scale) for c, s in zip(control, source)]
    low, high = cluster_bootstrap_ci(differences, groups, seed=SEED)
    n = len(control)
    return {
        "experiment": experiment,
        "contrast": name,
        "model": model,
        "n": n,
        "scenes": len(set(groups)),
        "control": f"{sum(control) / n:.6f}",
        "source": f"{sum(source) / n:.6f}",
        "delta": f"{(sum(control) - sum(source)) / n:.6f}",
        "scene_ci_low": f"{low / scale:.6f}",
        "scene_ci_high": f"{high / scale:.6f}",
        "scene_sign_flip_p": f"{cluster_sign_flip_p(differences, groups, seed=SEED):.6f}",
    }


def main() -> int:
    output = []
    for name, control_dir, source_dir, value, must_change in EXP02:
        for model in MODELS:
            control = rows(control_dir / f"eval_{model}_raw_prediction.json")
            source = rows(source_dir / f"eval_{model}_raw_prediction.json")
            if set(control) != set(source):
                raise RuntimeError(f"record sets differ: {name} {model}")
            ids = sorted(i for i in control if not must_change or source[i]["expected_effect"] == "must_change")
            if value == FOLLOW:
                factual = factual_actions()
                control_values = [int(control[i]["pred_cf_action"] == factual[i]) for i in ids]
                source_values = [int(source[i]["pred_cf_action"] == factual[i]) for i in ids]
            else:
                control_values = [value(control[i]) for i in ids]
                source_values = [value(source[i]) for i in ids]
            output.append(contrast("exp02", name, model, control_values, source_values,
                                   [scene_id(source[i]["sample_id"]) for i in ids]))
    for model in EXP3_MODELS:
        control = rows(ABL / "C2N_graph_without_edges_advice" / f"eval_{model}_raw_prediction.json")
        source = rows(ABL / "anchor_rerun/C2_graph_conditioned_advice" / f"eval_{model}_raw_prediction.json")
        if set(control) != set(source):
            raise RuntimeError(f"record sets differ: C2N {model}")
        ids = sorted(control)
        for metric, value in EXP3_METRICS.items():
            output.append(contrast("exp03", metric, model, [value(control[i]) for i in ids], [value(source[i]) for i in ids],
                                   [scene_id(source[i]["sample_id"]) for i in ids]))
    target = CONTROLS / "tables/component_control_scene_level.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
