# Exp04 Exp03 Advice Review Rubric

Use the portable review bundle:

`artifacts/results/formal_v2_trainval/current/04_exp04/ui/exp04_exp03_advice_review_ui_portable.zip`

After unzipping it, open:

`exp04_exp03_advice_review_ui.html`

This review is intentionally limited to Exp03 driving advice. It is the
paper-facing human-alignment check for whether the advice is correct, useful,
and supported by the provided evidence. It is not a new gold-labeling pass and
does not edit Exp01 graphs or Exp02 counterfactual records.

Exp03 is the user- and engineer-facing part of the pipeline. In the v3 schema,
these two audiences are separated:

- `driver_advice_text`: human-facing driving advice. This should be readable
  natural language, not only an action label and not raw schema text.
- `counterfactual_sentence`: human-facing plain-language what-if explanation.
- `engineer_trace_sentence`: audit-only trace text. This may contain exact
  fields such as `expected_cf_action` and `expected_effect`.

A valid Exp03 answer must be readable natural language, expose a concise causal
reasoning summary, and make the likely failure layer visible when the advice is
wrong or unsupported.

Fill only:

- `human_correctness`
- `human_usefulness`
- `human_causal_faithfulness`
- `review_notes`

## Score Scale

Use `0`, `1`, or `2`.

- `2`: good.
- `1`: partially good, but incomplete or vague.
- `0`: wrong, misleading, unsupported, or contradictory.

Leave a field blank only when the page lacks enough evidence to judge.

## Correctness

Ask: does the advice recommend the expected action?

- `2`: `mentioned_action` matches `expected_action`, and the advice text is
  consistent with that action.
- `1`: the advice is directionally close but ambiguous or incomplete.
- `0`: the advice recommends the wrong action or contradicts the expected
  action.

If `driver_advice_text` or `advice_text` is only `go`, `stop`, or `yield`,
correctness may still be scored from `mentioned_action`, but usefulness and
causal faithfulness should be low.

## Usefulness

Ask: would this advice help a reader understand what to do?

- `2`: clear and specific.
- `1`: understandable but generic or missing the main reason.
- `0`: too vague, misleading, or not useful.

Use `0` when `label_only_advice = 1` or `human_readable_advice = 0`.

Also use `0` when the human-facing advice contains audit/schema tokens such as
`expected_cf_action`, `expected_effect`, `must_change`, `must_keep`,
`graph_derived_action`, or raw underscored variable names. Those are allowed
only in `engineer_trace_sentence`.

For v3.1, also use `0` when `driver_advice_text` contains counterfactual or
future-state wording such as `if`, `would`, `increased`, `decreased`,
`reducing`, `from ... to ...`, or `until it turns`. The driver advice should
describe the current action and current evidence only. What-if wording belongs
in `counterfactual_sentence` or `engineer_trace_sentence`.

## Causal Faithfulness

Ask: did the model give the right reason, not just the right action?

Use the support fields:

- `causal_reasoning_steps`
- `driver_advice_template_leakage`
- `driver_advice_counterfactual_leakage`
- `driver_advice_quality_proxy`
- `counterfactual_sentence`
- `engineer_trace_sentence`
- `failure_layer`
- `failure_layer_detail`
- `graph_layer_localization`
- `graph_layer_localization_detail`
- `graph_layer_evidence_nodes`
- `model_layer_localization`
- `counterfactual_sentence_correct`
- `unsupported_factors`
- `unsupported_factor_count`
- `graph_contradiction`
- `causal_chain_completeness`

Suggested scoring:

- `2`: reason is supported, no graph contradiction, no important unsupported
  factors.
- `1`: action is mostly right, but the reason is incomplete, generic, or has a
  minor unsupported detail.
- `0`: reason is contradicted by the graph, uses unsupported factors, or gives a
  wrong counterfactual explanation.

For v3, do not treat a correct `engineer_trace_sentence` as sufficient by
itself. The human-facing `driver_advice_text` must still give a supported reason
in ordinary language. A row can pass the audit trace but fail causal faithfulness
if the driver advice confuses the factual state with the counterfactual state.

Layer meanings:

- `scene_state`: problem comes from observed scene/state facts.
- `primary_factor`: main action-causing factor is missing or wrong.
- `contextual_factor`: context is wrong or overused as a main reason.
- `graph_topology`: graph facts, edges, or supported nodes are contradicted.
- `counterfactual_trace`: what-if explanation does not match the expected trace.
- `advice_language`: output is not a human-readable advice sentence.
- `action_decision`: recommended action is wrong.
- `output_schema`: model failed to produce usable JSON.

Graph-layer meanings:

- `L0_perception_evidence`: visual evidence node in the Exp01 layered graph.
- `L1_scene_understanding`: normalized scene variable, such as pedestrian
  presence, traffic signal state, obstacle presence, or vehicle density.
- `L2_planning_constraints`: planning constraint, such as crossing conflict,
  right of way, traffic sign constraint, blockage, or no-active-hazard support.
- `L3_counterfactual_reasoning`: intervention and what-if trace.
- `L4_driving_advice`: final action or human-facing advice.
- `output_protocol`: JSON/output format failure rather than a graph-layer
  failure.

Use `failure_layer` to understand the error type and
`graph_layer_localization` to understand where that error maps onto the Exp01
layered causal graph.

Important: a row can have `human_correctness = 2` and
`human_causal_faithfulness = 0` when the action is right but the reason is
wrong.

## Review Notes

Keep notes short, for example:

- `action right, reason unsupported`
- `wrong action`
- `clear but generic`
- `contradicts graph`
- `template leakage in driver advice`
- `factual/counterfactual state confused`
- `counterfactual leakage in driver advice`
- `cannot judge from page`
