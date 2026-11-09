# Supplementary material

The repository-root `supplementary.pdf` contains Tables S1--S8 cited by the
paper. `supplementary.tex` is its LaTeX source.

Run the following from the repository root to verify the displayed values
against the frozen result files:

```bash
python tools/verify_supplementary.py
```

The four CSV files in `source_data/` add compact values that were not already
stored as a tracked release table:

- `exp02_directed_transitions.csv` supplies the qualified changed-gate outcomes
  shown in Figure 6 and Table S5.
- `exp02_gate_full_set.csv` supplies the three hosted-model outcomes on the
  complete 180-record changed-gate set used by Table S5.
- `exp05_floor_diagnostic.csv` supplies the fixed answer-position baselines in
  Table S8.
- `exp05_baseline_tests.csv` records the paired discordant counts for the three
  no-package cells above those baselines.

Every table in the PDF prints its frozen source path. No model inference is
needed to run the verifier.
