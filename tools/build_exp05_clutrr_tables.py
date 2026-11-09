"""Aggregate Exp05 CLUTRR predictions into the portability table.

Reads predictions_<label>.jsonl from each condition dir, computes per-model
M_B2a / M_B3 / M_B6 accuracy, the masked graph-necessity gap (M_B3 - M_B2a), and
an exact McNemar test on the paired M_B2a-vs-M_B3 records. Output mirrors driving's
tab:exp02-masked and the other Exp05 portability domains (MetaQA, ProofWriter) so
driving and the three transfer domains compare directly.

CLUTRR-specific extras:
  * parse rate per (model, condition) -- CoT outputs must reach "Answer: cX"; a low
    parse rate means truncation, not reasoning failure, so it is reported explicitly.
  * gap stratified by kinship-chain length (3 vs 4 hops) -- the only clean difficulty
    gradient in this domain (longer chain = more composition steps).

  python tools/build_exp05_clutrr_tables.py --run-dir <run>
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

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
CONDITIONS = ["M_B2a", "M_B3", "M_B6"]


def load_preds(path: Path) -> Optional[Dict[str, dict]]:
    if not path.exists():
        return None
    out: Dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[str(row["record_id"])] = row
    return out


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def load_lengths(run: Path) -> Dict[str, int]:
    """record_id -> kinship-chain length, from the frozen records."""
    out: Dict[str, int] = {}
    path = run / "M_B3" / "records.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[str(r["record_id"])] = int(r.get("length", -1))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Exp05 CLUTRR portability table.")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    tables_dir = run.parent.parent / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    lengths = load_lengths(run)

    rows: List[dict] = []
    length_rows: List[dict] = []
    for label, display in MODELS:
        preds = {c: load_preds(run / c / f"predictions_{label}.jsonl") for c in CONDITIONS}
        if preds["M_B2a"] is None or preds["M_B3"] is None:
            print(f"skip {label}: missing predictions")
            continue
        acc, parse = {}, {}
        for c, p in preds.items():
            if p is None:
                acc[c] = parse[c] = float("nan")
            else:
                acc[c] = sum(r["correct"] for r in p.values()) / len(p)
                parse[c] = sum(bool(r["predicted"]) for r in p.values()) / len(p)
        ids = set(preds["M_B2a"]) & set(preds["M_B3"])
        b = sum(1 for i in ids if preds["M_B2a"][i]["correct"] and not preds["M_B3"][i]["correct"])
        c = sum(1 for i in ids if not preds["M_B2a"][i]["correct"] and preds["M_B3"][i]["correct"])
        rows.append({
            "model": display, "label": label, "n": len(ids),
            "M_B2a": round(acc["M_B2a"], 3), "M_B3": round(acc["M_B3"], 3),
            "M_B6": round(acc["M_B6"], 3) if acc["M_B6"] == acc["M_B6"] else None,
            "gap": round(acc["M_B3"] - acc["M_B2a"], 3),
            "parse_B2a": round(parse["M_B2a"], 3), "parse_B3": round(parse["M_B3"], 3),
            "mcnemar_discordant_b_c": [b, c], "mcnemar_p": round(exact_mcnemar(b, c), 6),
        })
        # gap stratified by kinship-chain length
        by_l_b2a, by_l_b3 = defaultdict(list), defaultdict(list)
        for i in ids:
            l = lengths.get(i, -1)
            by_l_b2a[l].append(preds["M_B2a"][i]["correct"])
            by_l_b3[l].append(preds["M_B3"][i]["correct"])
        for l in sorted(by_l_b3):
            a2 = sum(by_l_b2a[l]) / len(by_l_b2a[l])
            a3 = sum(by_l_b3[l]) / len(by_l_b3[l])
            length_rows.append({"model": display, "length": l, "n": len(by_l_b3[l]),
                                "M_B2a": round(a2, 3), "M_B3": round(a3, 3), "gap": round(a3 - a2, 3)})

    (tables_dir / "exp05_clutrr_masked_gap.json").write_text(
        json.dumps({"run": str(run), "rows": rows, "by_length": length_rows}, indent=2), encoding="utf-8")
    lines = ["model,M_B2a,M_B3,M_B6,gap,mcnemar_p,parse_B3,n"]
    for r in rows:
        lines.append(f"{r['model']},{r['M_B2a']},{r['M_B3']},{r['M_B6']},{r['gap']},"
                     f"{r['mcnemar_p']},{r['parse_B3']},{r['n']}")
    (tables_dir / "exp05_clutrr_masked_gap.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{'model':<16}{'M_B2a':>8}{'M_B3':>8}{'M_B6':>8}{'gap':>9}{'mcnemar_p':>12}{'parseB3':>9}{'n':>6}")
    for r in rows:
        print(f"{r['model']:<16}{r['M_B2a']:>8}{r['M_B3']:>8}{str(r['M_B6']):>8}"
              f"{r['gap']:>9}{r['mcnemar_p']:>12}{r['parse_B3']:>9}{r['n']:>6}")
    if length_rows:
        print("\n-- gap by kinship-chain length --")
        print(f"{'model':<16}{'length':>7}{'n':>5}{'M_B2a':>8}{'M_B3':>8}{'gap':>8}")
        for r in length_rows:
            print(f"{r['model']:<16}{r['length']:>7}{r['n']:>5}{r['M_B2a']:>8}{r['M_B3']:>8}{r['gap']:>8}")
    print(f"\nwrote: {tables_dir/'exp05_clutrr_masked_gap.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
