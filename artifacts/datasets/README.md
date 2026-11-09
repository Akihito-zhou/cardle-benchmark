# Dataset Artifact Packages

This directory contains curated experiment dataset packages. These packages make
current data easy to find without moving every original source artifact.

Current package:

- `formal_v2_trainval_1500_20260511/`
  - 1500 selected samples
  - 500 human-reviewed gold rows
  - 1000 GPT-calibrated silver rows
  - 1500 selected per-sample candidate JSON files

Files inside a package may be hard-linked to their canonical source files to
avoid duplicating large JSONL outputs.
