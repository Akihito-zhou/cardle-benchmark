# Formal V2 Trainval Current Results

This directory is the single entry point for the current formal-v2 trainval
results. The old split was:

- `artifacts/runs/current/`: raw execution outputs, including records,
  predictions, run summaries, logs, and evaluation JSON files.
- `artifacts/results/formal_v2_trainval/current/`: curated summary tables and
  paper-facing result files.

The current layout consolidates both layers here to avoid duplicate result
locations.

## Layout

- `01_exp01/tables/`: Exp01 normalized summaries and review tables.
- `01_exp01/runs/`: Exp01 raw run artifacts.
- `02_exp02/tables/`: Exp02 normalized, strict, hard-dependency, and repair
  summaries.
- `02_exp02/runs/`: Exp02 raw run artifacts.
- `03_exp03/tables/`: Exp03 result-index summaries.
- `03_exp03/runs/`: Exp03 raw run artifacts.
- `04_exp04/tables/`: Exp04 cross-experiment validation and human-review
  packet tables.
- `04_exp04/ui/`: Exp04 visual review UI and downloadable portable UI bundle.
- `STATUS.md`: compact human-readable status matrix.

The previous aggregate bundle was removed as redundant after raw runs and
summary tables were consolidated into the numbered experiment folders.
