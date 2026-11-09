# Artifacts

This directory contains generated outputs. Source data and reusable annotation
resources live under `resources/`; experiment outputs and review packages live
here.

Current entrypoints:

- `results/formal_v2_trainval/current/`: frozen driving result tables and the
  Exp2 run files used for offline checks.
- `results/portability_summary/current/`: the combined driving and text-domain
  package-gain table.
- `annotation_review/formal_v2_trainval/`: human-agreement and advice-review
  files.
- `../supplementary.pdf`: detailed paper tables built from these files.

Directory roles:

- `datasets/`: curated dataset packages when included in a release snapshot.
- `annotation_review/`: review plans, galleries, human-review exports, and
  promotion records.
- `perception/`: raw model prefill outputs and final merged prediction files.
- `runs/`: experiment run outputs.
- `archive/`: dated historical or intermediate outputs kept for provenance.
- `tmp/`: disposable local scratch files.

Do not treat every file under `artifacts/` as current. Prefer paths containing
`current/`, the root README, and the frozen-source paths printed below each
table in `supplementary.pdf`.
