# Exp03 Result Summary

This directory contains the result-index view of Exp03. The full raw
predictions, records, per-condition summaries, and evaluation JSON files are
stored under `artifacts/results/formal_v2_trainval/current/03_exp03/runs/`.

Exp03 was not missing from the project; it was missing from the consolidated
tables layer. The generated `exp03_results.csv` bridges that gap by indexing
the available Exp03 smoke, formal30, and full gold500 evaluations in one table.

## Files

- `exp03_results.csv`: one row per run, condition, and evaluated model label.
- `exp03_summary.json`: compact inventory of indexed runs, conditions, and
  models.
- `full_gold500_run_summary.json`, `formal30_run_summary.json`, and
  `smoke_run_summary.json`: copied run-level summaries for the main Exp03
  runs.

## Indexed Runs

- `exp03_formal_v2_trainval_gold500_20260603`: 12 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_c5_baselines_20260611`: 5 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_full_20260603`: 4 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_revised_formal30_20260605`: 4 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_revised_formal30_v2_20260605`: 4 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_revised_formal30_v3_1_20260605`: 4 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_revised_formal30_v3_20260605`: 4 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_revised_full_v3_1_20260606`: 16 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_revised_smoke_20260605`: 4 condition/model evaluation rows.
- `exp03_formal_v2_trainval_gold500_smoke_20260603`: 24 condition/model evaluation rows.
