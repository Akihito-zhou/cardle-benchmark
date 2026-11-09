# Exp04 Human Review Rubric

Note: the preferred paper-facing reviewer workflow is now the simplified
Exp03-only advice review in
`docs/protocols/exp04_exp03_advice_review_rubric.md`.  This mixed rubric is kept
for the 100-row diagnostic scaffold that spans Exp01, Exp02, and Exp03.

Use this rubric for:

`artifacts/results/formal_v2_trainval/current/04_exp04/tables/exp04_human_alignment_review_sheet.csv`

Fill only these columns during review:

- `human_correctness`
- `human_usefulness`
- `human_causal_faithfulness`
- `review_notes`

## Score Scale

Use `0`, `1`, or `2`.

- `2`: correct / useful / faithful.
- `1`: partially correct, useful, or faithful, but missing an important detail.
- `0`: wrong, misleading, unsupported, or not useful.

Leave a field blank only when the row cannot be judged from the provided
evidence.

## Correctness

For Exp01, judge whether the predicted graph action and action path match the
gold action and reported mismatch flags.

For Exp02, judge whether the predicted counterfactual action/effect and changed
factors match the expected intervention result.

For Exp03, judge whether the advice recommends the expected action and does not
contradict the graph facts.

## Usefulness

Judge whether the row would help a reader understand what happened.

- Exp01: useful graph/path localization.
- Exp02: useful counterfactual explanation of what changes and what stays.
- Exp03: useful natural-language driving advice.

## Causal Faithfulness

Judge whether the explanation follows the graph/intervention evidence rather
than only giving a plausible final answer.

Use `0` when the final action is correct but the cause, trace, or intervention
logic is wrong.

## Review Notes

Use short notes such as:

- `action ok, path incomplete`
- `trace wrong despite correct action`
- `advice contradicts expected action`
- `unsupported factor mentioned`
- `cannot judge from provided fields`
