# Causal Graph Artifacts

Current frozen annotation graph sets:

- `formal_gold_v2_trainval_gold500_20260511/`
  - graphs generated from 500 human-reviewed gold annotations.
  - primary paper-facing graph artifacts.
- `formal_silver_v2_trainval_gpt1000_20260511/`
  - graphs generated from 1000 GPT-5.4-mini silver annotations.
  - auxiliary scale/robustness diagnostics only.

Each graph set contains:

- `flat_graphs.jsonl`
- `layered_graphs.jsonl`
- `records.jsonl`
- `manifest.json`
- `validation_summary.json`

Validation checks include graph schema, action/decision-node agreement,
primary-factor agreement, variable-state agreement, and intervention target
coverage.
