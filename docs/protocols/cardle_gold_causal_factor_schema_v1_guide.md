# Gold Causal Factor Schema v1 Guide

Last updated: 2026-05-11

Machine-readable schema:
`resources/schemas/cardle_gold_causal_factor_schema_v1.yaml`

This guide explains the annotation schema used for full nuScenes trainval
`formal_gold_v2_trainval`. The schema is an evaluation standard, not a model
training target and not a claim of complete real-world causal discovery.

## Purpose

The schema exists to keep four things stable:

- the causal variables that annotators and graph builders compare against;
- the definition of primary vs contextual factors;
- the legal range of counterfactual interventions;
- the metrics used by Exp01 / Exp02 / Exp03.

Without this schema, human labels, GPT API draft labels, graph-builder outputs,
and evaluation code would drift into different variable spaces.

## Current Annotation Route

The current full-trainval route is:

```text
front-triplet images
-> GPT API-assisted draft labels / graph-state prefill for annotation
-> schema validation and conflict detection
-> 500-row human review / edit / adjudication
-> frozen formal_gold_v2_trainval gold core plus separate GPT silver set
```

GPT API output is only draft assistance. Gold labels require human confirmation.
The current selected 1500-sample core is split into 500 human-reviewed gold rows
and 1000 GPT-calibrated silver rows.
After gold freeze, InternVL3.5-2B remains the main evaluated model for Exp01 /
Exp02 / Exp03. Older mini/formal50 labels and outputs are historical pilot
evidence, not current paper evidence.

Condition naming:

- `Annotation-P*`: gold construction and review support.
- `Exp01-A*`: causal graph construction / causal-state recovery.
- `Exp02-B*`: counterfactual reasoning.
- `Exp03-C*`: natural-language advice generation.

## Core Variables

Action-relevant variables:

- `pedestrian_presence`
- `pedestrian_crossing_status`
- `traffic_light_state`
- `front_obstacle_presence`
- `adjacent_lane_blocked`

Contextual variables:

- `vehicle_density`
- `two_wheeler_presence`
- `scene_location`

Derived / graph-side variables:

- `drivable_space_risk`

The action space for the current core remains centered on:

- `go`
- `stop`
- `yield`

## Primary vs Contextual Factors

Primary factors are the smallest visible or inferable factors that directly
justify the ego action.

Examples:

- Red ego-controlling traffic light -> `traffic_light_state`
- Pedestrian crossing the ego path -> `pedestrian_crossing_status`
- Vehicle/barrier/cone blocking ego corridor -> `front_obstacle_presence`
- Clear scene with no active hazard -> `no_active_hazard`

Contextual factors explain the scene but do not by themselves force the action.
For example, pedestrians on the sidewalk may set `pedestrian_presence=true`, but
if they do not interact with the ego path, they should usually be contextual,
not primary.

## Intervention Candidates

An intervention candidate should be included only when changing the variable is
expected to change either the ego action or the causal rationale.

Each intervention should specify:

- `variable_name`
- `target_value`
- `action_effect`
- `rationale_effect`
- `expected_cf_action`
- `expected_changed_factors`
- `expected_preserved_factors`
- legality / coupling notes when relevant

Do not list every schema variable as an intervention. The intervention set is
part of the causal claim and should stay minimal.

## Review Rules

For the 1500-clip gold core:

- Review the front camera triplet, not only structured metadata.
- Use GPT API draft fields as suggestions, not labels.
- Fix missing or wrong `primary_factors`.
- Mark ambiguous cases with annotation notes instead of silently forcing a
  brittle label.
- Freeze only rows with completed human review and adjudication metadata.

## Metrics Enabled By This Schema

Exp01:

- variable accuracy
- scene type accuracy
- action accuracy / macro-F1
- primary factor F1 / exact accuracy
- intervention-variable F1
- graph completeness
- action-path F1 / exact match

Exp02:

- counterfactual action accuracy
- CEC
- ISS
- changed / preserved factor F1
- RCA
- must-change / must-keep accuracy

Exp03:

- action mention accuracy
- primary-factor mention F1
- causal chain completeness
- unsupported-factor / hallucination rate
- graph contradiction rate
