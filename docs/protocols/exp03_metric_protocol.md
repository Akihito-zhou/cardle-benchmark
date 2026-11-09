# Exp03 Metric Protocol

Last updated: 2026-06-05

This note pins Exp03 advice-generation metrics to the local reference list in
`docs/references/`, rather than treating the metric design as an ad hoc choice.

## Local Literature Anchors

- `Kadir2023Evaluation` and `Nauta2022From`: XAI evaluation must separate
  plausibility, faithfulness, sensitivity, ground-truth agreement, and user
  usefulness. A fluent explanation is not automatically faithful.
- `Guidotti2022Counterfactual`: counterfactual explanations need validity,
  actionability, plausibility, stability, and causal feasibility. Validity alone
  is insufficient, especially when the output is used as advice.
- `Sima2023DriveLM`, `Nie2023Reason2Drive`, `Xu2023DriveGPT4`, and
  `Feng2023NLE-DM`: driving-language systems should be evaluated as structured
  perception/reasoning/planning/advice outputs, not only as generic captions.
- `LingoQA`, `CODA-LM`, and the XAI faithfulness/robustness entries in
  `cardle_reference_matrix.csv`: open natural-language driving answers need
  human-aligned or calibrated judging in addition to automatic string metrics.

## Metric Groups

Exp03 should report separate metric groups. A single headline score is not
defensible for this task.

1. Action validity:
   `mentioned_action` must match the graph-derived action.

2. Natural-language usability:
   `advice_text` must be a complete sentence, must be at least 8 words, must
   mention the recommended action, and must not be only `go`, `stop`, or
   `yield`.

3. Grounding and hallucination:
   primary/contextual factor F1, causal-chain completeness, unsupported-factor
   rate, and graph contradiction rate check whether advice is grounded in the
   supplied graph/state instead of invented reasons.

4. Counterfactual trace validity:
   a counterfactual sentence is correct only when it includes all trace
   contract fields: intervention variable, source value, target value, expected
   counterfactual action, and expected effect.

5. Failure localization:
   row-level diagnostics should identify the likely failing layer:
   scene state, primary factor, contextual factor, graph topology,
   counterfactual trace, advice language, action decision, or output schema.

6. Human alignment:
   a curated subset should be reviewed for correctness, usefulness, and causal
   faithfulness. Judge-model ratings are secondary and must be calibrated
   against human-reviewed rows.

## Reporting Rule

Legacy Exp03 runs where `advice_text` is only an action label are prompt/schema
failures. They may be reported as diagnostics for action-label grounding, but
they must not be described as successful natural-language advice generation.

C3 graph-plus-trace scores should be described as trace-realization scores when
the prompt provides the verified counterfactual trace. A high C3 score does not
mean the model independently discovered the trace.
