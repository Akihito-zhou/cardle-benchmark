"""Combine the four domains into one portability summary table (CSV / JSON / TeX).

Joins the masked graph-necessity battery across:
  * Driving  (Exp02, main scope) -- the nuScenes counterfactual benchmark
  * MetaQA   (Exp05) -- text KG-QA, 2-hop
  * ProofWriter (Exp05) -- closed-world deductive reasoning
  * CLUTRR   (Exp05) -- kinship-chain composition

For the four readers that all four domains share (Qwen3-VL-8B, VARCO-14B,
Gemma-3-12B, InternVL3.5-8B) it reports, per (domain, model):
  M_B2a (no graph)  M_B3 (correct graph)  M_B6 (corrupted graph)
  gap = M_B3 - M_B2a   and the exact McNemar p on the paired M_B2a-vs-M_B3 records.

IMPORTANT -- gaps are RAW, not normalized. Answer spaces and chance floors differ
per domain (free-form driving action vs. multiple-choice KG-QA / kinship / 3-way
entailment), so the magnitudes are NOT directly comparable. What ports is the
*pattern*: a positive, significant M_B3-M_B2a gap together with an M_B6 collapse
back toward the floor (the model follows graph *content*, not graph *presence*).
The table and its caption state this explicitly.

  python tools/build_portability_summary.py            # uses default paths
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]

# Shared four-model set (the portability domains were all run on these four).
MODELS = [
    ("qwen3vl_8b", "Qwen3-VL-8B"),
    ("varco2_14b", "VARCO-14B"),
    ("gemma3_12b", "Gemma-3-12B"),
    ("internvl35_8b", "InternVL3.5-8B"),
    # Frontier API rows (WSDM addenda, 2026-07-02).
    ("gpt54", "GPT-5.4"),
    ("sonnet46", "Claude-Sonnet-4.6"),
    ("gemini31pro", "Gemini-3.1-Pro"),
]
MODEL_ORDER = [d for _, d in MODELS]

# Driving (Exp02) condition labels.
DRV_B2A = "M_B2a_state_only_no_rules"
DRV_B3 = "M_B3_compact_role_graph"
DRV_B6 = "M_B6_contradictory_compact_role_graph"

DEFAULTS = {
    "driving_summary": ROOT / "artifacts/results/formal_v2_trainval/current/02_exp02/tables/exp02_masked_track_summary.csv",
    "driving_deltas": ROOT / "artifacts/results/formal_v2_trainval/current/02_exp02/tables/exp02_masked_track_deltas.csv",
    "metaqa": ROOT / "artifacts/results/metaqa_2hop/current/05_exp05/tables/exp05_metaqa_masked_gap.csv",
    "proofwriter": ROOT / "artifacts/results/proofwriter_cwa/current/05_exp05/tables/exp05_proofwriter_masked_gap.csv",
    "clutrr": ROOT / "artifacts/results/clutrr_kinship/current/05_exp05/tables/exp05_clutrr_masked_gap.csv",
    "out_dir": ROOT / "artifacts/results/portability_summary/current",
}


def _read_csv(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _disp(label: str) -> Optional[str]:
    for lab, disp in MODELS:
        if lab == label:
            return disp
    return None


def load_driving(summary_csv: Path, deltas_csv: Path) -> Dict[str, dict]:
    """display_model -> {M_B2a, M_B3, M_B6, gap, mcnemar_p, n} from the action metric."""
    acc: Dict[str, Dict[str, float]] = {}
    n_by: Dict[str, int] = {}
    for row in _read_csv(summary_csv):
        disp = _disp(row["model"])
        if disp is None:
            continue
        cond = row["condition"]
        a = float(row["action_accuracy"])
        acc.setdefault(disp, {})
        if cond == DRV_B2A:
            acc[disp]["M_B2a"] = a
            n_by[disp] = int(row["record_count"])
        elif cond == DRV_B3:
            acc[disp]["M_B3"] = a
        elif cond == DRV_B6:
            acc[disp]["M_B6"] = a
    out: Dict[str, dict] = {}
    for row in _read_csv(deltas_csv):
        if row["delta_name"] != "graph_necessity_gap":
            continue
        disp = _disp(row["model"])
        if disp is None:
            continue
        a = acc.get(disp, {})
        out[disp] = {
            "M_B2a": round(a.get("M_B2a", float("nan")), 3),
            "M_B3": round(a.get("M_B3", float("nan")), 3),
            "M_B6": round(a.get("M_B6", float("nan")), 3),
            "gap": round(float(row["delta"]), 3),
            "mcnemar_p": float(row["mcnemar_exact_p"]),
            "n": n_by.get(disp, int(row["n_common"])),
        }
    return out


def load_gap_csv(path: Path) -> Dict[str, dict]:
    """display_model -> {M_B2a, M_B3, M_B6, gap, mcnemar_p, n} from a portability gap CSV."""
    out: Dict[str, dict] = {}
    for row in _read_csv(path):
        disp = row["model"]
        if disp not in MODEL_ORDER:
            continue
        out[disp] = {
            "M_B2a": float(row["M_B2a"]),
            "M_B3": float(row["M_B3"]),
            "M_B6": float(row["M_B6"]) if row.get("M_B6") not in (None, "", "None") else float("nan"),
            "gap": float(row["gap"]),
            "mcnemar_p": float(row["mcnemar_p"]),
            "n": int(row["n"]),
        }
    return out


def stars(p: float) -> str:
    if p != p:  # nan
        return ""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."


def fmt_p(p: float) -> str:
    if p != p:
        return "--"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4g}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the four-domain portability summary.")
    for key, val in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=Path, default=val)
    args = ap.parse_args()

    domains = [
        ("Driving", load_driving(args.driving_summary, args.driving_deltas)),
        ("MetaQA", load_gap_csv(args.metaqa)),
        ("ProofWriter", load_gap_csv(args.proofwriter)),
        ("CLUTRR", load_gap_csv(args.clutrr)),
    ]

    out_dir = args.out_dir
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    # ---- long-format records ----
    records: List[dict] = []
    for dom, data in domains:
        for disp in MODEL_ORDER:
            r = data.get(disp)
            if r is None:
                continue
            records.append({"domain": dom, "model": disp, **r, "sig": stars(r["mcnemar_p"])})

    # ---- CSV ----
    csv_path = out_dir / "tables" / "portability_summary.csv"
    with csv_path.open("w", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["domain", "model", "M_B2a", "M_B3", "M_B6", "gap", "mcnemar_p", "sig", "n"])
        for r in records:
            w.writerow([r["domain"], r["model"], r["M_B2a"], r["M_B3"], r["M_B6"],
                        r["gap"], r["mcnemar_p"], r["sig"], r["n"]])

    # ---- JSON ----
    (out_dir / "tables" / "portability_summary.json").write_text(
        json.dumps({"domains": [d for d, _ in domains], "models": MODEL_ORDER,
                    "records": records}, indent=2), encoding="utf-8")

    # ---- LaTeX fragment (gap + significance, grouped by domain) ----
    tex = [
        "% Auto-generated by tools/build_portability_summary.py -- do not edit by hand.",
        "% Raw masked graph-necessity gap (M_B3 - M_B2a) with exact McNemar significance.",
        "% Gaps are NOT normalized: answer spaces and chance floors differ across domains;",
        "% read the sign/significance and the M_B6 collapse, not the magnitude.",
        "\\begin{tabular}{l" + "c" * len(MODEL_ORDER) + "}",
        "\\toprule",
        "Domain & " + " & ".join(MODEL_ORDER) + " \\\\",
        "\\midrule",
    ]
    for dom, data in domains:
        cells = []
        for disp in MODEL_ORDER:
            r = data.get(disp)
            if r is None:
                cells.append("--")
            else:
                mark = stars(r["mcnemar_p"])
                sup = "" if mark in ("", "n.s.") else f"$^{{{mark}}}$"
                cells.append(f"{r['gap']:+.3f}{sup}")
        tex.append(f"{dom} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out_dir / "tables" / "portability_summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # ---- console ----
    print(f"{'domain':<13}{'model':<16}{'M_B2a':>7}{'M_B3':>7}{'M_B6':>7}{'gap':>9}{'sig':>6}{'mcnemarP':>10}{'n':>6}")
    for r in records:
        print(f"{r['domain']:<13}{r['model']:<16}{r['M_B2a']:>7}{r['M_B3']:>7}"
              f"{str(round(r['M_B6'],3)):>7}{r['gap']:>+9.3f}{r['sig']:>6}{fmt_p(r['mcnemar_p']):>10}{r['n']:>6}")
    n_pos = sum(1 for r in records if r["gap"] > 0)
    n_sig = sum(1 for r in records if r["gap"] > 0 and r["mcnemar_p"] < 0.05)
    print(f"\npositive gaps: {n_pos}/{len(records)}   positive & significant (p<0.05): {n_sig}/{len(records)}")

    print(f"wrote: {csv_path}")
    print(f"wrote: {out_dir/'tables'/'portability_summary.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
