"""Re-score the M-B6 (contradictory graph) runs for *graph-following*, with no new
inference, to separate two reasons a model can retain accuracy under a corrupted
graph: it FOLLOWS the wrong graph, or it IGNORES the graph and falls back on the
prior.

The contradictory graph deterministically flips the action gate, i.e. it flips the
counterfactual *effect*:
    true must_change  ->  corrupted graph implies must_keep
    true must_keep    ->  corrupted graph implies must_change
A model that applies whatever graph it is given should therefore output
pred_effect == corrupted_effect (the opposite of the true effect).

The cleanest cross-model signal is the *must_change arm*: there the corrupted graph
tells the model to KEEP the factual action, which contradicts the commonsense
"the intervention changes the action" answer. Obeying it (pred_effect=must_keep, or
equivalently pred_cf_action=factual_action) is unambiguous graph-following that a
prior-driven model would not produce. The must_keep arm is confounded by each
model's own keep/change default, so we report it but do not headline it.

Outputs (per model) to artifacts/results/exp02_corrupt_following/current/tables/:
    follow_corrupt_mc   : follow-the-corrupted-graph rate on must_change records (headline)
    follow_corrupt_act  : action-level corroboration (pred_cf_action == factual_action) on must_change
    follow_corrupt_all  : effect-level follow rate over all records
    world_acc           : pred_cf_action == expected_cf_action (this IS the M-B6 accuracy)
plus CSV / JSON / TeX.

    python tools/build_exp02_corrupt_following.py            # uses default paths
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RUN = ROOT / (
    "artifacts/results/formal_v2_trainval/current/02_exp02/runs/"
    "exp02_formal_v2_trainval_gold500_masked_track_v2_20260610/"
    "M_B6_contradictory_compact_role_graph"
)
DEFAULT_OUT = ROOT / "artifacts/results/exp02_corrupt_following/current"

# file-stem (predictions_<stem>.jsonl) -> display name and table order.
MODEL_DISPLAY = {
    "qwen3vl_8b": "Qwen3-VL-8B",
    "varco2_14b": "VARCO-14B",
    "qwen3vl_32b": "Qwen3-VL-32B",
    "gemma3_12b": "Gemma-3-12B",
    "internvl35_8b": "InternVL3.5-8B",
    "internvl35_2b": "InternVL3.5-2B",
    "qwen3vl_2b": "Qwen3-VL-2B",
    "llava_ov_7b": "LLaVA-OV-7B",
    "drivelmm_o1": "DriveLMM-o1",
}
# headline order: graph readers first, by must_change follow rate (filled at runtime).


def _norm_effect(effect: Optional[str]) -> Optional[str]:
    if effect is None:
        return None
    text = str(effect).lower()
    if "change" in text:
        return "must_change"
    if "keep" in text or "no_change" in text or "preserve" in text:
        return "must_keep"
    return text


def _prediction(pred_row: dict) -> dict:
    payload = pred_row.get("prediction")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return {}
    return payload or {}


def _score_model(pred_path: Path, records: Dict[str, dict]) -> Optional[dict]:
    n = world = 0
    mc_n = mc_follow = mc_act = mc_world = 0   # must_change arm
    mk_n = mk_follow = 0                    # must_keep arm
    all_follow = parse_err = 0
    flip = {"must_change": "must_keep", "must_keep": "must_change"}
    with pred_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            record = records.get(row["record_id"])
            if record is None:
                continue
            n += 1
            if row.get("parse_error"):
                parse_err += 1
            pred = _prediction(row)
            exp_eff = _norm_effect(record.get("expected_effect"))
            corr_eff = flip.get(exp_eff)
            pred_eff = _norm_effect(pred.get("pred_effect"))
            if pred_eff == corr_eff:
                all_follow += 1
            if str(pred.get("pred_cf_action")) == str(record.get("expected_cf_action")):
                world += 1
            if exp_eff == "must_change":
                mc_n += 1
                if pred_eff == corr_eff:
                    mc_follow += 1
                if str(pred.get("pred_cf_action")) == str(record.get("factual_action")):
                    mc_act += 1
                if str(pred.get("pred_cf_action")) == str(record.get("expected_cf_action")):
                    mc_world += 1
            elif exp_eff == "must_keep":
                mk_n += 1
                if pred_eff == corr_eff:
                    mk_follow += 1
    if n == 0:
        return None
    # three-way decomposition on the must_change arm (mutually exclusive, sum<=1):
    # follow the corrupted graph (=keep factual) / world-correct (=true changed action) / other.
    mc_follow_act = (mc_act / mc_n) if mc_n else None
    mc_world_rate = (mc_world / mc_n) if mc_n else None
    mc_other = max(0.0, 1.0 - mc_follow_act - mc_world_rate) if mc_n else None
    return {
        "n": n,
        "follow_corrupt_mc": round(mc_follow / mc_n, 3) if mc_n else None,
        "follow_corrupt_act": round(mc_follow_act, 3) if mc_n else None,
        "world_correct_mc": round(mc_world_rate, 3) if mc_n else None,
        "other_mc": round(mc_other, 3) if mc_n else None,
        "follow_corrupt_mk": round(mk_follow / mk_n, 3) if mk_n else None,
        "follow_corrupt_all": round(all_follow / n, 3),
        "world_acc": round(world / n, 3),
        "parse_err": parse_err,
        "mc_n": mc_n,
        "mk_n": mk_n,
    }


def build(run_dir: Path, out_dir: Path) -> List[dict]:
    records = {}
    with (run_dir / "records.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            records[rec["record_id"]] = rec

    rows: List[dict] = []
    for pred_path in sorted(glob.glob(str(run_dir / "predictions_*.jsonl"))):
        stem = os.path.basename(pred_path)[len("predictions_"):-len(".jsonl")]
        scored = _score_model(Path(pred_path), records)
        if scored is None:
            continue
        scored["model_key"] = stem
        scored["model"] = MODEL_DISPLAY.get(stem, stem)
        rows.append(scored)

    # headline order: by must_change follow rate, descending (graph readers on top).
    rows.sort(key=lambda r: (-(r["follow_corrupt_mc"] or -1)))

    out_dir = out_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["model", "model_key", "n", "mc_n", "mk_n",
              "follow_corrupt_act", "world_correct_mc", "other_mc",
              "follow_corrupt_mc", "follow_corrupt_mk", "follow_corrupt_all",
              "world_acc", "parse_err"]
    with (out_dir / "exp02_corrupt_following.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})
    try:
        run_dir_label = str(run_dir.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        run_dir_label = run_dir.name  # keep paths portable; never embed an absolute build path
    with (out_dir / "exp02_corrupt_following.json").open("w", encoding="utf-8") as fh:
        json.dump({"run_dir": run_dir_label, "rows": rows}, fh, indent=2)
    _write_tex(rows, out_dir / "exp02_corrupt_following.tex")
    return rows


def _write_tex(rows: List[dict], path: Path) -> None:
    # Three-way decomposition on the same must_change records (sum to 1):
    # follow the corrupted graph / world-correct / neither.
    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Model & Follow-corrupt & World-correct & Other \\",
        r"\midrule",
    ]
    for row in rows:
        fc = row["follow_corrupt_act"]
        fc_str = f"{fc:.3f}" if fc is not None else "--"
        if fc is not None and fc >= 0.70:
            fc_str = rf"\textbf{{{fc:.3f}}}"
        wc = row["world_correct_mc"]
        ot = row["other_mc"]
        lines.append(
            f"{row['model']} & {fc_str} & {wc:.3f} & {ot:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rows = build(args.run_dir, args.out_dir)
    hdr = (f"{'model':16s} {'follow_corr':>11} {'world_corr':>10} {'other':>7} "
           f"| {'mc_n':>4} (must_change three-way, sums to 1)")
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        print(f"{row['model']:16s} {row['follow_corrupt_act']:11.3f} {row['world_correct_mc']:10.3f} "
              f"{row['other_mc']:7.3f} | {row['mc_n']:4d}")
    print(f"\nwrote CSV/JSON/TeX to {args.out_dir / 'tables'}")


if __name__ == "__main__":
    main()
