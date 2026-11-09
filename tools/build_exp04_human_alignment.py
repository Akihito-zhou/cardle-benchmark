"""Exp04 human-review closeout: IAA, per-condition means, human-vs-automatic alignment.

Inputs (two fully-paired scored sheets, 200 records each, annotators A and B
scoring the identical review_id set on a 0--2 ordinal scale for correctness,
usefulness, and causal faithfulness):
    .../exp04_exp03_advice_review_scored_A.csv
    .../exp04_exp03_advice_review_scored_B.csv

Outputs (written next to the inputs):
    exp04_exp03_human_iaa_summary.csv       per-dimension agreement (raw, Cohen,
                                            linear/quadratic weighted kappa)
    exp04_exp03_human_score_summary_50x4.csv per-condition means (both annotators)
    exp04_exp03_human_alignment_50x4.json    machine-readable rollup

All statistics are implemented locally (no scipy) so the closeout reproduces
under the bare research venv.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

TABLES = Path(
    "artifacts/results/formal_v2_trainval/current/04_exp04/tables"
)
DIMS = ["human_correctness", "human_usefulness", "human_causal_faithfulness"]
CATS = [0, 1, 2]
CONDS = [
    "C0_direct_scene_advice",
    "C1_structured_state_advice",
    "C2_graph_conditioned_advice",
    "C3_graph_trace_advice",
]


def load(tag: str) -> list[dict]:
    path = TABLES / f"exp04_exp03_advice_review_scored_{tag}.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def confusion(a: list[int], b: list[int]) -> list[list[int]]:
    m = [[0, 0, 0] for _ in CATS]
    for x, y in zip(a, b):
        m[x][y] += 1
    return m


def kappa(a: list[int], b: list[int], weight: str = "unweighted") -> float:
    """Cohen's kappa; weight in {unweighted, linear, quadratic} (disagreement form)."""
    n = len(a)
    m = confusion(a, b)
    row = [sum(m[i]) for i in CATS]
    col = [sum(m[i][j] for i in CATS) for j in CATS]
    k = len(CATS) - 1

    def d(i: int, j: int) -> float:
        if weight == "unweighted":
            return 0.0 if i == j else 1.0
        if weight == "linear":
            return abs(i - j) / k
        return (i - j) ** 2 / k**2  # quadratic

    do = sum(d(i, j) * m[i][j] for i in CATS for j in CATS) / n
    de = sum(d(i, j) * row[i] * col[j] / n for i in CATS for j in CATS) / n
    if de == 0:
        return 1.0
    return 1.0 - do / de


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for t in range(i, j + 1):
                r[order[t]] = avg
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    return pearson(rx, ry)


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x[i] - mx) * (y[i] - my) for i in range(n)) / (sx * sy)


def main() -> int:
    A, B = load("A"), load("B")
    index = {r["review_id"]: r for r in B}
    pairs = [(a, index[a["review_id"]]) for a in A if a["review_id"] in index]
    assert len(pairs) == len(A) == 200, f"pairing failed: {len(pairs)}"

    # ---- inter-annotator agreement, per dimension ----
    iaa_rows = []
    for dim in DIMS:
        a = [int(x[dim]) for x, _ in pairs]
        b = [int(y[dim]) for _, y in pairs]
        raw = sum(1 for i in range(len(a)) if a[i] == b[i]) / len(a)
        iaa_rows.append(
            {
                "dimension": dim,
                "n_paired": len(a),
                "raw_agreement": round(raw, 4),
                "cohen_kappa": round(kappa(a, b, "unweighted"), 4),
                "linear_weighted_kappa": round(kappa(a, b, "linear"), 4),
                "quadratic_weighted_kappa": round(kappa(a, b, "quadratic"), 4),
                "mean_A": round(sum(a) / len(a), 3),
                "mean_B": round(sum(b) / len(b), 3),
            }
        )

    # ---- per-condition means (pooled over both annotators) ----
    cond_rows = []
    for cond in CONDS:
        vals = {d: [] for d in DIMS}
        for x, y in pairs:
            if x["condition"] == cond:
                for d in DIMS:
                    vals[d].append(int(x[d]))
                    vals[d].append(int(y[d]))
        n_records = sum(1 for x, _ in pairs if x["condition"] == cond)
        row = {"condition": cond, "n_records": n_records, "n_ratings": n_records * 2}
        for d in DIMS:
            row[d + "_mean"] = round(sum(vals[d]) / len(vals[d]), 3)
        cond_rows.append(row)

    # ---- human vs automatic alignment (auto cols identical for A/B) ----
    def avg_human(dim: str) -> list[float]:
        return [(int(x[dim]) + int(y[dim])) / 2 for x, y in pairs]

    auto_consist = [int(x["natural_language_advice_consistency"]) for x, _ in pairs]
    auto_chain = [float(x["causal_chain_completeness"]) for x, _ in pairs]
    auto_contra = [int(x["graph_contradiction"]) for x, _ in pairs]
    h_corr = avg_human("human_correctness")
    h_faith = avg_human("human_causal_faithfulness")

    def group_means(human: list[float], binary: list[int]) -> dict:
        g0 = [human[i] for i in range(len(human)) if binary[i] == 0]
        g1 = [human[i] for i in range(len(human)) if binary[i] == 1]
        return {
            "mean_when_0": round(sum(g0) / len(g0), 3) if g0 else None,
            "n_0": len(g0),
            "mean_when_1": round(sum(g1) / len(g1), 3) if g1 else None,
            "n_1": len(g1),
        }

    alignment = {
        "human_correctness_vs_auto_consistency": {
            "point_biserial_r": round(pearson(h_corr, [float(v) for v in auto_consist]), 4),
            **group_means(h_corr, auto_consist),
        },
        "human_faithfulness_vs_chain_completeness": {
            "spearman_r": round(spearman(h_faith, auto_chain), 4),
            "pearson_r": round(pearson(h_faith, auto_chain), 4),
        },
        "human_faithfulness_vs_graph_contradiction": {
            "point_biserial_r": round(pearson(h_faith, [float(v) for v in auto_contra]), 4),
            **group_means(h_faith, auto_contra),
        },
    }

    # ---- write outputs ----
    with open(TABLES / "exp04_exp03_human_iaa_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(iaa_rows[0].keys()))
        w.writeheader()
        w.writerows(iaa_rows)
    with open(TABLES / "exp04_exp03_human_score_summary_50x4.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cond_rows[0].keys()))
        w.writeheader()
        w.writerows(cond_rows)
    rollup = {
        "n_paired_records": len(pairs),
        "annotators": ["A", "B"],
        "scale": "0-2 ordinal",
        "iaa": iaa_rows,
        "per_condition": cond_rows,
        "human_vs_automatic": alignment,
    }
    with open(TABLES / "exp04_exp03_human_alignment_50x4.json", "w") as f:
        json.dump(rollup, f, indent=2)

    print(json.dumps(rollup, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
