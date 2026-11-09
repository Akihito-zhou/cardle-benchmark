#!/usr/bin/env python3
"""Export self-contained CARDLE case records from a condition run directory.

A condition run directory holds the input manifest ``records.jsonl`` and one
``predictions_<model>.jsonl`` per evaluated model.  This script joins them on
``record_id``, de-masks the symbolic tokens, computes the audit verdict, and
writes one self-contained JSON per record (the ``cardle_case_v1`` schema in
``cardle_case_utils``).  These per-record JSONs are the inspectable benchmark
asset; ``render_case.py`` turns any of them into a figure on demand.

Example
-------
    python tools/export_cases.py \
        --run-dir artifacts/results/formal_v2_trainval/current/02_exp02/runs/\
exp02_formal_v2_trainval_gold500_masked_track_v2_20260610/M_B3_compact_role_graph \
        --out data/cases/M_B3 --limit 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cardle_case_utils import (  # noqa: E402
    build_case,
    discover_models,
    index_predictions,
    read_jsonl,
)


def slugify(record_id: str) -> str:
    keep = []
    for ch in record_id:
        keep.append(ch if (ch.isalnum() or ch in "-_.") else "_")
    slug = "".join(keep)
    return slug[:180]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True,
                    help="Condition run directory containing records.jsonl and "
                         "predictions_<model>.jsonl files.")
    ap.add_argument("--out", required=True, help="Output directory for case JSONs.")
    ap.add_argument("--models", nargs="*", default=None,
                    help="Model keys to include (default: all predictions_* found).")
    ap.add_argument("--record-id", default=None,
                    help="Export only this record_id.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Export at most this many records.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    records_path = run_dir / "records.jsonl"
    if not records_path.exists():
        ap.error(f"no records.jsonl in {run_dir}")

    models = args.models or discover_models(run_dir)
    if not models:
        ap.error(f"no predictions_<model>.jsonl found in {run_dir}")

    pred_index = {}
    for m in models:
        ppath = run_dir / f"predictions_{m}.jsonl"
        if not ppath.exists():
            print(f"  war: missing {ppath.name}, skipping model {m}", file=sys.stderr)
            continue
        pred_index[m] = index_predictions(ppath)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 0
    for record in read_jsonl(records_path):
        rid = record.get("record_id")
        if args.record_id and rid != args.record_id:
            continue
        preds = {m: idx.get(rid) for m, idx in pred_index.items() if idx.get(rid)}
        case = build_case(record, preds)
        out_path = out_dir / f"{slugify(rid)}.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(case, fh, indent=2, ensure_ascii=False)
        n += 1
        if args.limit and n >= args.limit:
            break

    print(f"wrote {n} case file(s) to {out_dir} "
          f"(models: {', '.join(pred_index)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
