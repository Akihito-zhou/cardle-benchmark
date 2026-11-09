# Formal Gold V2 Trainval Review Protocol

Last updated: 2026-05-11

This note defines the human-review path for turning the full-trainval draft
annotations into frozen `formal_gold_v2_trainval` labels. The current
paper-facing working set is the selected 1500-sample core, split into 500
human-reviewed gold rows and 1000 GPT-calibrated silver rows.

This file keeps the review and freeze procedure only; the dataset splits and
reporting rule are summarised in `DATA.md` and `NAMING.md`.

Current route: use GPT API-assisted prefill / audit for annotation support,
then human review / edit / adjudication for the 500-row gold core before
freezing. Older InternVL/formal50 outputs are not part of the current
full-trainval gold route.

This protocol corresponds to:

- `Annotation-P0`: GPT API draft annotation prefill.
- `Annotation-P1`: human review / edit / adjudication.
- `Annotation-P2`: frozen `formal_gold_v2_trainval`.

## Current Inputs

- Draft annotations:
  `resources/annotations/formal_v2_trainval/drafts/`
- Source manifest:
  `resources/annotations/formal_v2_trainval/manifest.json`
- Selection summary:
  `resources/annotations/formal_v2_trainval/selection_summary.yaml`
- Review queue:
  `artifacts/annotation_review/formal_v2_trainval/review_queue.csv`
- Review summary:
  `artifacts/annotation_review/formal_v2_trainval/review_summary.json`

Historical draft queue status:

```text
sample_count = 5000
review_status = draft_prefill for all 5000
freeze_ready_count = 0
missing_primary_factor_count = 1475
needs_human_stratum_confirmation_count = 5000
```

These annotations are not gold yet. Do not run or report full-trainval gold
metrics until reviewed annotations are frozen.

Current reviewed export status:

```text
selected_core_count = 1500
human_gold_count = 500
gpt_silver_count = 1000
canonical_review_export = artifacts/annotation_review/formal_v2_trainval/human_review_gallery_gpt54mini_1500/human_review_export_gpt54mini_1500.jsonl
human_gold500_export = artifacts/annotation_review/formal_v2_trainval/gold_topup68_gpt54mini_20260511/human_gold500_export.jsonl
gpt_silver1000_predictions = artifacts/annotation_review/formal_v2_trainval/gold_topup68_gpt54mini_20260511/gpt_silver1000_after_topup68.predictions.jsonl
```

Use the 500-row export as the source for gold materialization. Keep the 1000
silver rows separate in configs and paper text.

## Human Review Checklist

For each draft JSON file, verify the front camera triplet and update:

- `scene_type`
- `gold_action`
- all `gold_variables`
- `primary_factors`
- `contextual_factors`
- each intervention's `variable_name`, `target_value`, `action_effect`,
  `rationale_effect`, `expected_cf_action`, `expected_changed_factors`,
  `legality_rule_ids`, and `coupled_updates`
- `sampling_metadata.needs_human_stratum_confirmation`
- `annotation_metadata.annotator_id`
- `annotation_metadata.review_status`
- `annotation_metadata.adjudication_status`
- `annotation_metadata.annotation_notes` when a judgment is ambiguous

Required final metadata for a freeze-ready file:

```json
{
  "annotator_id": "00",
  "review_status": "reviewed",
  "adjudication_status": "completed",
  "policy_version": "v1_front_triplet"
}
```

If a reviewer uses a different annotator id, pass that id explicitly to the
freeze and validation commands.

## Regenerate Queue

After review batches are edited, regenerate the queue and summary:

```bash
PYTHONPATH=src conda run -n research python -m cardle.cli.main export-annotation-review-queue
```

The queue prechecks the same schema constraints that freezing will enforce.
`freeze_ready_count` should equal the intended gold sample count before freeze.

## Assisted Review Triage

The 5000 full-trainval drafts should not be manually reviewed in a flat queue.
Use rule/GPT API-assisted triage to build a smaller human-confirmed gold core
and a separate full-scale silver diagnostic set.

Generate candidates and a human review plan:

```bash
PYTHONPATH=src conda run -n research python -m cardle.cli.main generate-assisted-review-candidates \
  --overwrite \
  --target-human-gold-count 1500
```

Outputs:

- Candidate annotations:
  `resources/annotations/formal_v2_trainval/auto_reviewed_candidates/`
- Full assisted-review report:
  `artifacts/annotation_review/formal_v2_trainval/assisted_review_report.csv`
- Human gold-core review plan:
  `artifacts/annotation_review/formal_v2_trainval/human_review_plan.csv`
- Assisted-review summary:
  `artifacts/annotation_review/formal_v2_trainval/assisted_review_summary.json`

Triage categories:

- `auto_pass`: structured draft and GPT API audit agree; audit sample only.
- `minor_conflict`: non-critical disagreement such as density or unknown/none
  traffic-light uncertainty; review a stratified sample or batch-fix.
- `major_conflict`: action, primary factor, front obstacle, crossing
  pedestrian, active traffic signal, or other causal-critical disagreement;
  human review required.
- `unusable_ambiguous`: parse/model failure or ambiguous evidence; human review
  or drop.
- `pending_gpt_audit`: no GPT API audit exists yet; wait for GPT API prefill /
  audit before spending human review effort.

Current paper-facing split:

```text
Track H: human-confirmed gold core, 500 samples.
Track S: GPT-calibrated silver diagnostic set, 1000 samples from the selected 1500 core.
Track C: conflict/adjudication set for error analysis.
```

Do not promote `auto_reviewed` candidates to `reviewed` automatically.
Human-confirmed files must still be explicitly edited to
`review_status=reviewed` before freezing.

## Freeze

Freeze only after manual review and after the flat 500-row review export has
been materialized back into final annotation JSON files. The command below is
the legacy freeze path for reviewed draft JSON files; do not run it directly on
unreviewed drafts and assume it represents the current 500-row gold split.

```bash
PYTHONPATH=src conda run -n research python -m cardle.cli.main freeze-gold-annotations \
  --drafts-dir resources/annotations/formal_v2_trainval/drafts \
  --output-dir resources/annotations/formal_gold_v2_trainval \
  --source-manifest resources/annotations/formal_v2_trainval/manifest.json \
  --gold-id formal_gold_v2_trainval \
  --expected-annotator-id 00
```

Validate the frozen directory:

```bash
PYTHONPATH=src conda run -n research python -m cardle.cli.main validate-gold-annotations \
  --annotations-dir resources/annotations/formal_gold_v2_trainval/final \
  --manifest resources/annotations/formal_gold_v2_trainval/manifest.json \
  --expected-annotator-id 00
```

Only after this validation passes should Exp01 full-trainval gold metrics be
treated as paper-facing.
