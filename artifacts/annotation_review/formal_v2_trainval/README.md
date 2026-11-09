# Formal v2 trainval annotation review artifacts

This directory keeps the current GPT-5.4-mini 1500-sample human-review
artifacts. As of 2026-05-11, the selected 1500-sample core is split into 500
human-reviewed gold rows and 1000 GPT-calibrated silver rows. Older pilot runs,
sync100/sanity50 outputs, generic review queues, and temporary spot-check files
were removed to avoid mixing them with the current run.

## Canonical files

Keep these files in place unless the corresponding tool defaults are updated.
They are the current 1500-sample review chain, not throwaway prompt-test output.

- `human_review_plan_gpt54mini_1500.csv`
  - The 1500-sample review plan and triage metadata.
- `assisted_review_report_gpt54mini_1500.csv`
  - Assisted triage features, risk scores, and review recommendations.
- `assisted_review_summary_gpt54mini_1500.json`
  - Summary statistics for the 1500-sample assisted review run.
- `vlm_label_judge_gpt54mini_1500_calibrated.jsonl`
  - Input judge records for calibration/priority regeneration.
- `vlm_label_judge_gpt54mini_1500_calibrated_priority.jsonl`
  - Priority-bucket judge records used by the review gallery.
- `human_review_gallery_gpt54mini_1500/`
  - Local HTML review UI plus its CSV/JSON backing files. These are generated
    gallery artifacts, but the default review workflow expects this directory.
  - `human_review_export_gpt54mini_1500.jsonl` is the current human review
    export. At the time of this checkpoint, it contains 500 `correct/yes`
    human-gold rows and 1000 `todo` GPT-silver rows.
- `gold_topup68_gpt54mini_20260511/`
  - 68-row manually audited top-up packet and promotion records.
  - `human_gold500_export.jsonl` is the current 500-row human gold slice.
  - `gpt_silver1000_after_topup68.predictions.jsonl` is the current 1000-row
    GPT silver prediction set.

## Directory hygiene

- Prompt-test scratch outputs, dry runs, and obsolete batch smoke files belong
  under `artifacts/archive/`, not in this directory.
- The 2026-05-11 GPT prompt calibration scratch files were archived to
  `artifacts/archive/2026-05-11_prefill_prompt_calibration/`.
- Do not merge the JSONL/CSV files above into a single file: the review,
  judging, calibration, and gallery tools read them at separate stages.
- If a new review run supersedes this one, archive the entire
  `formal_v2_trainval/` directory as one dated snapshot instead of deleting
  individual files.

## Current review policy

- Lane 1 (`1_action_or_core_review`, 191 rows) is fully reviewed.
- Lane 2 (`2_core_factor_review`, 241 rows) is fully reviewed.
- 68 additional GPT top-up rows were manually audited and promoted.
- The intended dataset framing is 500 human-reviewed gold rows plus 1000
  GPT-calibrated silver rows. Do not describe all 1500 or 5000 rows as human
  gold unless they are actually reviewed.
- Human-feedback rules added at this checkpoint:
  - ego-controlling red/yellow traffic lights dominate crossing pedestrians and
    should produce `stop` with `traffic_light_state` as the primary factor;
  - side/roadside construction that leaves the current ego lane open remains
    contextual and should not trigger `yield` or `stop`.

## Prompt resources

Executable GPT API prompts now live under `resources/prompts/`:

- `cardle_visual_prefill_prompt_v1.md`
- `cardle_vlm_label_judge_prompt_v1.md`
- `cardle_human_review_calibration_v1.md`

The human calibration prompt includes the current reviewer priority order:
ego-controlling red/yellow lights and STOP signs first, then pedestrian conflict,
then ego-path obstacle/lead-vehicle constraints, then adjacent-lane constraints,
with non-controlling visible context kept out of primary factors.

## Main entry point

Open this file for manual review:

`human_review_gallery_gpt54mini_1500/human_review_gallery_gpt54mini_1500.html`

## Regeneration commands

Rebuild the calibrated priority judge file:

```powershell
python tools\calibrate_judge_results.py --project-root .
```

Rebuild the review gallery:

```powershell
python tools\build_human_review_gallery.py --project-root .
```

Continue or resume judging the selected subset:

```powershell
python tools\judge_vlm_labels.py --project-root . --only-triage major_conflict
```

Judge records were generated only for the 1067 `major_conflict` rows in this
checkpoint. The 433 `auto_pass` rows in lane 5 intentionally show judge status
`not run yet` unless a separate `--only-triage auto_pass` job is launched.
