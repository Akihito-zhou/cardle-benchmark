"""Scene-level contrasts for the package-label control (PJM part 3).

No new inference. Each control is compared with its same-job rerun on the same
records: scene-level bootstrap 95% interval and scene-level sign-flip test
(helpers of tools/build_exp02_cluster_sensitivity.py), as in Table S9.

Contrasts, per model:
- follow_neutral_vs_labelled (primary): on the 180 action-changing records,
  share of answers equal to the factual action (the changed-package target,
  paper Eq. changed-target-rate), M-B6N minus M-B6.
- keep_arm_accuracy_neutral_vs_labelled: on the 132 action-keeping records,
  accuracy against the reviewed target, M-B6N minus M-B6.
- accuracy_labelled_vs_correct: on all 312 records, accuracy against the
  reviewed target, M-B3L minus M-B3.

    python tools/component_controls/build_package_label_tables.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from build_exp02_cluster_sensitivity import cluster_bootstrap_ci, cluster_sign_flip_p, scene_id  # noqa: E402

CURRENT = ROOT / "artifacts/results/formal_v2_trainval/current"
LABEL = CURRENT / "05_component_controls/exp02_package_label"
MASKED_B6 = (CURRENT / "02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"
             / "M_B6_contradictory_compact_role_graph")
B3 = LABEL / "anchor_rerun/M_B3_compact_role_graph"
B6 = LABEL / "anchor_rerun/M_B6_contradictory_compact_role_graph"
B6N = LABEL / "M_B6N_neutral_changed_compact_role_graph"
B3L = LABEL / "M_B3L_labelled_compact_role_graph"
OUTPUT = CURRENT / "05_component_controls/tables/package_label_scene_level.csv"
SEED = 20260611
SCALE = 1_000_000
MODELS = ["qwen3vl_8b", "varco2_14b", "qwen3vl_32b", "gemma3_12b", "internvl35_8b", "internvl35_2b", "qwen3vl_2b", "llava_ov_7b"]
# (name, control folder, source folder, arm, value)
CONTRASTS = [
    ("follow_neutral_vs_labelled", B6N, B6, "must_change", "follow"),
    ("keep_arm_accuracy_neutral_vs_labelled", B6N, B6, "must_keep", "accuracy"),
    ("accuracy_labelled_vs_correct", B3L, B3, "all", "accuracy"),
]


def rows(path: Path) -> dict[str, dict]:
    return {row["record_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]}


def factual_actions() -> dict[str, str]:
    with (MASKED_B6 / "records.jsonl").open(encoding="utf-8") as handle:
        return {r["record_id"]: r["factual_action"] for r in map(json.loads, filter(str.strip, handle))}


def table() -> list[dict]:
    factual = factual_actions()
    output = []
    for name, control_dir, source_dir, arm, kind in CONTRASTS:
        for model in MODELS:
            control = rows(control_dir / f"eval_{model}_raw_prediction.json")
            source = rows(source_dir / f"eval_{model}_raw_prediction.json")
            if set(control) != set(source):
                raise RuntimeError(f"record sets differ: {name} {model}")
            ids = sorted(i for i in source if arm == "all" or source[i]["expected_effect"] == arm)
            if kind == "follow":
                value = lambda row, i: int(row["pred_cf_action"] == factual[i])  # noqa: E731
            else:
                value = lambda row, i: int(row["action_correct"])  # noqa: E731
            c = [value(control[i], i) for i in ids]
            s = [value(source[i], i) for i in ids]
            groups = [scene_id(source[i]["sample_id"]) for i in ids]
            differences = [(a - b) * SCALE for a, b in zip(c, s)]
            low, high = cluster_bootstrap_ci(differences, groups, seed=SEED)
            output.append({
                "contrast": name, "model": model, "n": len(ids), "scenes": len(set(groups)),
                "control": f"{sum(c) / len(ids):.6f}", "source": f"{sum(s) / len(ids):.6f}",
                "delta": f"{(sum(c) - sum(s)) / len(ids):.6f}",
                "scene_ci_low": f"{low / SCALE:.6f}", "scene_ci_high": f"{high / SCALE:.6f}",
                "scene_sign_flip_p": f"{cluster_sign_flip_p(differences, groups, seed=SEED):.6f}",
            })
    return output


def main() -> int:
    output = table()
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
