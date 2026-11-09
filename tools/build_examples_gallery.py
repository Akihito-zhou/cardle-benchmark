#!/usr/bin/env python3
"""Regenerate the curated CARDLE examples gallery from real records.

Selects a handful of representative records per behavioural category (correct
graph use, graph ignored, prior-dominated failure, corrupted-graph following),
exports each as a self-contained case JSON, and renders it to SVG + PNG under
``examples/<category>/``.  Everything is derived from the released run
directories; no nuScenes pixels are written (camera panels are placeholders).

    python tools/build_examples_gallery.py            # default 4-category gallery
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from cardle_case_utils import build_case, index_predictions, read_jsonl  # noqa: E402
import render_case as rc  # noqa: E402

EXP02 = REPO / "artifacts/results/formal_v2_trainval/current/02_exp02/runs"
MASKED = EXP02 / "exp02_formal_v2_trainval_gold500_masked_track_v2_20260610"
ANTIPRIOR = EXP02 / "exp02_formal_v2_trainval_gold500_antiprior_track_20260610"


def _correct(case, m):
    a = case["audit"].get(m, {})
    return a.get("available") and a.get("overall_correct")


def _wrong(case, m):
    a = case["audit"].get(m, {})
    return a.get("available") and not a.get("overall_correct") and not a.get("parse_error")


def _graph_ignored(case, m):
    mo = case["model_outputs"].get(m, {})
    if not mo or mo.get("parse_error"):
        return False
    return (case["expected"].get("effect") == "must_change"
            and mo.get("pred_cf_action") == case.get("factual_action"))


SOURCES = [
    dict(category="correct_graph_use",
         run=MASKED / "M_B3_compact_role_graph", model="qwen3vl_8b",
         mode=_correct, n=2,
         blurb="Masked M-B3: the model changes its action because the role "
               "graph's gate says it may."),
    dict(category="graph_ignored",
         run=MASKED / "M_B3_compact_role_graph", model="qwen3vl_2b",
         mode=_graph_ignored, n=2,
         blurb="Masked M-B3: the gate licenses a change but the model keeps "
               "the factual action."),
    dict(category="prior_dominated_failure",
         run=ANTIPRIOR / "A_B3_antiprior_role_graph", model="qwen3vl_8b",
         mode=_wrong, n=2,
         blurb="Anti-prior: the supplied rule disagrees with commonsense and "
               "the model follows its prior."),
    dict(category="corrupted_graph_following",
         run=MASKED / "M_B6_contradictory_compact_role_graph", model="qwen3vl_8b",
         mode=_wrong, n=2,
         blurb="Masked M-B6: the model faithfully follows a corrupted graph "
               "and gets the wrong answer."),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "examples"))
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out)
    manifest = {"schema": "cardle_examples_v1", "categories": {}}
    total = 0

    for src in SOURCES:
        run = src["run"]
        rpath = run / "records.jsonl"
        ppath = run / f"predictions_{src['model']}.jsonl"
        cat = src["category"]
        if not rpath.exists() or not ppath.exists():
            print(f"  skip {cat}: missing {rpath if not rpath.exists() else ppath}",
                  file=sys.stderr)
            continue
        pidx = index_predictions(ppath)
        cat_dir = out_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        picked = []
        for record in read_jsonl(rpath):
            rid = record.get("record_id")
            prow = pidx.get(rid)
            if not prow:
                continue
            case = build_case(record, {src["model"]: prow})
            if not src["mode"](case, src["model"]):
                continue
            stem = f"case_{len(picked)+1:02d}"
            (cat_dir / f"{stem}.json").write_text(
                json.dumps(case, indent=2, ensure_ascii=False), encoding="utf-8")
            svg_path = cat_dir / f"{stem}.svg"
            svg_path.write_text(rc.render_case(case, src["model"], None),
                                encoding="utf-8")
            if not args.no_png:
                rc.to_png(svg_path, cat_dir / f"{stem}.png")
            picked.append({"file": stem, "record_id": rid,
                           "model": src["model"]})
            if len(picked) >= src["n"]:
                break
        manifest["categories"][cat] = {"model": src["model"],
                                       "blurb": src["blurb"], "cases": picked}
        total += len(picked)
        print(f"  {cat}: {len(picked)} case(s) [{src['model']}]")

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "gallery_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"gallery: {total} cases across {len(manifest['categories'])} "
          f"categories -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
