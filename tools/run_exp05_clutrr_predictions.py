"""Run Exp05 CLUTRR prompt records through a frozen model and score the answer.

Kinship-domain inference glue: reuses the shared frozen-model predictors from
``cardle.cli.run_exp02_prompt_predictions`` (same as MetaQA/ProofWriter). The prompt
asks which kinship relation holds after the intervention and to return its option
label (``c1``..``cK``); scored by exact label match against ``expected_answer``. The
answer is short (a single relation), so no chain-of-thought is needed -- cheap, like
MetaQA. Record-level resume mirrors the ProofWriter runner.

  python tools/run_exp05_clutrr_predictions.py \
      --records <run>/M_B3/records.jsonl --output <run>/M_B3/predictions_<model>.jsonl \
      --model-name Qwen/Qwen3-VL-8B-Instruct --limit 30
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_LABEL_RE = re.compile(r"\bc\d+\b")
_ANSWER_RE = re.compile(r"answer\s*[:\-]?\s*\**\s*(c\d+)", re.IGNORECASE)


def extract_answer(raw: str, candidates: List[str]) -> str:
    """Pull the chosen option label (c1..cK); prefer an explicit Answer line, else last."""
    raw = str(raw)
    cands = set(candidates)
    explicit = [t for t in _ANSWER_RE.findall(raw) if t in cands]
    if explicit:
        return explicit[-1]
    tokens = [t for t in _LABEL_RE.findall(raw) if t in cands]
    if tokens:
        return tokens[-1]
    all_tokens = _LABEL_RE.findall(raw)
    return all_tokens[-1] if all_tokens else ""


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Exp05 CLUTRR prompts and score answers.")
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-name", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--backend", default="auto", choices=["auto", "hf_image_text", "internvl_chat"])
    args = parser.parse_args()

    records = read_jsonl(args.records)
    if args.limit:
        records = records[: args.limit]

    done: dict = {}
    if args.output.exists():
        for row in read_jsonl(args.output):
            done[row["record_id"]] = row
    todo = [r for r in records if r["record_id"] not in done]

    if todo:
        from cardle.cli.run_exp02_prompt_predictions import (
            HFTextPromptPredictor,
            InternVLChatPromptPredictor,
            detect_prompt_backend,
        )

        backend = args.backend if args.backend != "auto" else detect_prompt_backend(args.model_name)
        predictor_cls = InternVLChatPromptPredictor if backend == "internvl_chat" else HFTextPromptPredictor
        predictor = predictor_cls(model_name=args.model_name, max_new_tokens=args.max_new_tokens)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as fh:
            for record in todo:
                prompt = str(record.get("prompt", "")).strip()
                raw = predictor.generate(prompt) if prompt else ""
                pred = extract_answer(raw, record.get("answer_candidates", []))
                expected = str(record.get("expected_answer", ""))
                row = {
                    "record_id": record["record_id"],
                    "condition_id": record.get("condition_id", ""),
                    "model_name": args.model_name,
                    "predicted": pred,
                    "expected": expected,
                    "correct": bool(pred) and pred == expected,
                    "raw_output": raw,
                }
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                fh.flush()
                done[record["record_id"]] = row

    rows = [done[r["record_id"]] for r in records if r["record_id"] in done]
    n = len(records) or 1
    correct = sum(r["correct"] for r in rows)
    parsed = sum(bool(r["predicted"]) for r in rows)
    print(
        f"[{args.records.parent.name}] model={args.model_name} "
        f"accuracy={correct}/{n}={correct / n:.3f} parsed={parsed}/{n} "
        f"(resumed {len(rows) - len(todo)}, new {len(todo)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
