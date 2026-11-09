# Formal v2 trainval 1500 Dataset Package

This is the clean browsing entrypoint for the current experiment dataset.

Counts:

- selected core: 1500 samples
- human-reviewed gold: 500 rows
- GPT-5.4-mini calibrated silver: 1000 rows
- packaged candidate JSON files: 1500

Important files:

- `gold/human_gold_500.jsonl`: reviewed gold rows from the canonical review export.
- `silver/gpt_silver_1000.predictions.jsonl`: remaining GPT silver predictions.
- `review/review_export_1500.jsonl`: canonical 1500-row review export snapshot.
- `candidate_json_1500/`: the 1500 selected per-sample candidate JSON files.
- `manifests/selected_1500_sample_ids.txt`: all selected sample ids.
- `manifests/human_gold_500_sample_ids.txt`: gold sample ids.
- `manifests/gpt_silver_1000_sample_ids.txt`: silver sample ids.
- `manifests/selected_1500_candidate_json_paths.csv`: source and packaged paths for each candidate JSON.
- `sources/`: raw GPT prefill outputs used to build the review and silver sets.

Formal frozen outputs derived from this package:

- human-gold annotations:
  `resources/annotations/formal_gold_v2_trainval/`
- GPT-silver annotations:
  `resources/annotations/formal_silver_v2_trainval/`
- human-gold graphs:
  `artifacts/graphs/formal_gold_v2_trainval_gold500_20260511/`
- GPT-silver graphs:
  `artifacts/graphs/formal_silver_v2_trainval_gpt1000_20260511/`

Notes:

- Files here are hard-linked when possible. They are clean entrypoints, not
  independent copies with separate provenance.
- The 1500 candidate JSON files are GPT-assisted candidate annotations. The
  reviewed gold corrections live in `gold/human_gold_500.jsonl` and have been
  materialized into the formal gold annotation schema.
- Do not report all 1500 rows as human gold. The correct split is 500 human
  gold plus 1000 GPT silver.
