# Annotation Sets

Current frozen formal sets:

- `formal_gold_v2_trainval/`
  - set id: `formal_gold_v2_trainval_gold500_20260511`
  - type: human-reviewed gold
  - count: 500
  - final JSON files: `final/`
  - manifest: `manifest.json`
  - validation: `validation_summary.json`
- `formal_silver_v2_trainval/`
  - set id: `formal_silver_v2_trainval_gpt1000_20260511`
  - type: GPT-5.4-mini calibrated silver
  - count: 1000
  - final JSON files: `final/`
  - manifest: `manifest.json`
  - validation: `validation_summary.json`

Keep these sets separate in experiment configs and paper tables. Primary paper
metrics use the 500 human-gold rows only. The 1000 silver rows are for auxiliary
diagnostics, scale checks, and future review expansion.

