"""Paired contrasts for the component controls against their source conditions.

No new inference. Every control is compared with its source condition on the
same records using the frozen raw_prediction evals (the paper convention):
paired record bootstrap 95% interval and exact McNemar p value, with the
helpers of the masked-track tables. Sources are the anchor reruns made in the
same job and environment (M-B3, M-B6, C2); M-B2a/M-B2b were not rerun, so the
Boolean no-package controls use the frozen masked-track runs.

Exp02 rows report action accuracy (for M-B6-type conditions this is world
accuracy, lower = more misled) and, for changed-graph conditions, the
must_change-arm follow rate of tools/build_exp02_corrupt_following.py
(pred_effect == must_keep). Exp03 rows report per-record advice metrics.
The repro check compares the first 20 rerun M-B3 prompts with the frozen
outputs.

    python tools/component_controls/build_component_control_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from build_exp02_masked_track_tables import fmt, mcnemar_exact_p, paired_bootstrap_ci, write_csv  # noqa: E402

CURRENT = ROOT / "artifacts/results/formal_v2_trainval/current"
CONTROLS = CURRENT / "05_component_controls"
MASKED = CURRENT / "02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"
FLAT, BOOL, EDGE = (CONTROLS / d for d in ("exp02_flat_role_annotations", "exp02_boolean_masked", "exp02_edge_encoded_roles"))
ANCHOR = FLAT / "anchor_rerun"
B3, B6 = "M_B3_compact_role_graph", "M_B6_contradictory_compact_role_graph"
# (paper name, control folder, source name, source folder, changed graph)
EXP02 = [
    ("M-B3F vs M-B3", FLAT / "M_B3F_flat_role_annotations", "M-B3 rerun", ANCHOR / B3, False),
    ("M-B6F vs M-B6", FLAT / "M_B6F_contradictory_flat_role_annotations", "M-B6 rerun", ANCHOR / B6, True),
    ("M-B2aB vs M-B2a", BOOL / "M_B2aB_boolean_masked_state_only", "M-B2a frozen", MASKED / "M_B2a_state_only_no_rules", False),
    ("M-B2bB vs M-B2b", BOOL / "M_B2bB_boolean_masked_state_plus_rules", "M-B2b frozen", MASKED / "M_B2b_state_plus_rules", False),
    ("M-B3B vs M-B3", BOOL / "M_B3B_boolean_masked_compact_role_graph", "M-B3 rerun", ANCHOR / B3, False),
    ("M-B6B vs M-B6", BOOL / "M_B6B_boolean_masked_contradictory_compact_role_graph", "M-B6 rerun", ANCHOR / B6, True),
    ("M-B3E vs M-B3", EDGE / "M_B3E_edge_encoded_role_graph", "M-B3 rerun", ANCHOR / B3, False),
    ("M-B6E vs M-B6", EDGE / "M_B6E_edge_encoded_changed_graph", "M-B6 rerun", ANCHOR / B6, True),
]
EXP03_CONTROL = CONTROLS / "exp03_edge_ablation/C2N_graph_without_edges_advice"
EXP03_SOURCE = CONTROLS / "exp03_edge_ablation/anchor_rerun/C2_graph_conditioned_advice"
EXP03_METRICS = ["primary_factor_f1", "contextual_factor_f1", "causal_chain_completeness", "natural_language_advice_consistency"]


def rows_by_id(path: Path) -> dict[str, dict]:
    return {row["record_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]}


def models(folder: Path) -> list[str]:
    return sorted(p.name.removeprefix("eval_").removesuffix("_raw_prediction.json")
                  for p in folder.glob("eval_*_raw_prediction.json"))


def contrast(control: list[float], source: list[float], binary: bool) -> dict:
    n = len(control)
    low, high = paired_bootstrap_ci(control, source)
    out = {"n": n, "control": fmt(sum(control) / n), "source": fmt(sum(source) / n),
           "delta": fmt((sum(control) - sum(source)) / n), "ci_low": fmt(low), "ci_high": fmt(high)}
    if binary:
        only_c = sum(1 for c, s in zip(control, source) if c and not s)
        only_s = sum(1 for c, s in zip(control, source) if s and not c)
        out["mcnemar_exact_p"] = fmt(mcnemar_exact_p(only_c, only_s))
    else:
        out["mcnemar_exact_p"] = ""
    return out


def follow_must_change(row: dict) -> int:
    return int(row["pred_effect"] == "must_keep")


def exp02_rows() -> list[dict]:
    out = []
    for name, control_dir, source_name, source_dir, changed in EXP02:
        for model in models(control_dir):
            source_path = source_dir / f"eval_{model}_raw_prediction.json"
            if not source_path.exists():
                continue
            control = rows_by_id(control_dir / f"eval_{model}_raw_prediction.json")
            source = rows_by_id(source_path)
            if set(control) != set(source):
                raise RuntimeError(f"record sets differ: {name} {model}")
            ids = sorted(control)
            base = {"experiment": "exp02", "comparison": name, "source": source_name, "model": model}
            out.append({**base, "metric": "world_accuracy" if changed else "action_accuracy",
                        **contrast([int(control[i]["action_correct"]) for i in ids],
                                   [int(source[i]["action_correct"]) for i in ids], True)})
            if changed:
                arm = [i for i in ids if source[i]["expected_effect"] == "must_change"]
                out.append({**base, "metric": "follow_changed_graph_must_change",
                            **contrast([follow_must_change(control[i]) for i in arm],
                                       [follow_must_change(source[i]) for i in arm], True)})
    return out


def exp03_rows() -> list[dict]:
    out = []
    for model in models(EXP03_CONTROL):
        control = rows_by_id(EXP03_CONTROL / f"eval_{model}_raw_prediction.json")
        source = rows_by_id(EXP03_SOURCE / f"eval_{model}_raw_prediction.json")
        if set(control) != set(source):
            raise RuntimeError(f"record sets differ: C2N {model}")
        ids = sorted(control)
        for metric in EXP03_METRICS:
            out.append({"experiment": "exp03", "comparison": "C2N vs C2", "source": "C2 rerun", "model": model,
                        "metric": metric, **contrast([float(control[i][metric]) for i in ids],
                                                     [float(source[i][metric]) for i in ids], False)})
    return out


def repro_rows() -> list[dict]:
    out = []
    rerun_dir = FLAT / "repro_check" / B3
    for path in sorted(rerun_dir.glob("predictions_*.jsonl")):
        model = path.name.removeprefix("predictions_").removesuffix("_limit20.jsonl")
        frozen_path = MASKED / B3 / f"predictions_{model}.jsonl"
        if not frozen_path.exists():
            continue
        def answers(p: Path) -> dict[str, str]:
            with p.open(encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            return {r["record_id"]: (r.get("raw_prediction") or {}).get("pred_cf_action") for r in rows}
        rerun, frozen = answers(path), answers(frozen_path)
        ids = sorted(rerun)
        same = sum(rerun[i] == frozen.get(i) for i in ids)
        out.append({"model": model, "records": len(ids), "same_action": same, "agreement": fmt(same / len(ids))})
    return out


def main() -> int:
    tables = CONTROLS / "tables"
    tables.mkdir(exist_ok=True)
    contrasts = exp02_rows() + exp03_rows()
    write_csv(tables / "component_control_contrasts.csv", contrasts, list(contrasts[0]))
    repro = repro_rows()
    write_csv(tables / "repro_check_m_b3.csv", repro, list(repro[0]))
    for row in contrasts:
        print(row)
    for row in repro:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
