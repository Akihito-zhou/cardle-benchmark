"""Regression gate for the masking-core extraction.

Masking is deterministic (per-record RNG seeded by record_id), so the committed
masked records are a golden we can reproduce. This harness applies the current
``mask_record`` to the source records and compares field-by-field against the
committed masked golden.

  PYTHONPATH=src python3.11 tests/regression/test_masking_regression.py
  PYTHONPATH=src python3.11 tests/regression/test_masking_regression.py 30

Run BEFORE the extraction (must pass: validates the harness) and AFTER
(must still pass: validates the refactor preserves behaviour).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# import the builder module by path
ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import build_exp02_masked_track_subset as B  # noqa: E402

SRC = ROOT / "artifacts/results/formal_v2_trainval/current/02_exp02/runs/exp02_formal_v2_trainval_gold500_hard_v2_20260610"
MASK = ROOT / "artifacts/results/formal_v2_trainval/current/02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    total = matched = 0
    first_diff = None
    for src_cond, masked_cond in B.CONDITION_MAP.items():
        src_path = SRC / src_cond / "records.jsonl"
        gold_path = MASK / masked_cond / "records.jsonl"
        if not src_path.exists() or not gold_path.exists():
            print(f"SKIP {src_cond}: missing {src_path if not src_path.exists() else gold_path}")
            continue
        src = load_jsonl(src_path)
        gold = {r["record_id"]: r for r in load_jsonl(gold_path)}
        if limit:
            src = src[:limit]
        for rec in src:
            rid = rec["record_id"]
            if rid not in gold:
                continue
            produced = B.mask_record(rec, src_cond, masked_cond)
            total += 1
            if produced == gold[rid]:
                matched += 1
            elif first_diff is None:
                gk, pk = set(gold[rid]), set(produced)
                diff_keys = [k for k in (gk | pk) if gold[rid].get(k) != produced.get(k)]
                first_diff = (masked_cond, rid, diff_keys[:8])
    print(f"masking regression: {matched}/{total} records reproduce committed golden")
    if first_diff:
        print(f"first mismatch [{first_diff[0]}] {first_diff[1]} diff-keys={first_diff[2]}")
    return 0 if matched == total and total > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
