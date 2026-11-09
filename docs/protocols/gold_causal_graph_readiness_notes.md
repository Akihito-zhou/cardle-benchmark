# Gold Causal Graph Readiness Notes

Current source:
`artifacts/annotation_review/formal_v2_trainval/human_review_gallery_gpt54mini_1500/human_review_export_gpt54mini_1500.jsonl`

Status as of 2026-05-11:

- Total reviewed human-gold rows: 500
- Lane 1 action/core review: 191 / 191 complete
- Lane 2 core-factor review: 241 / 241 complete
- Manually audited GPT top-up rows: 68 / 68 promoted
- Remaining rows in the 1500 subset: 1000 GPT silver / todo
- Cleanup status: required human-gold fields and primary-factor consistency
  checks pass for the reviewed gold rows
- Frozen annotation status: complete for both gold and silver
- Frozen graph status: complete for both gold and silver

Derived files:

- 500-row human gold export:
  `artifacts/annotation_review/formal_v2_trainval/gold_topup68_gpt54mini_20260511/human_gold500_export.jsonl`
- 1000-row GPT silver prediction set:
  `artifacts/annotation_review/formal_v2_trainval/gold_topup68_gpt54mini_20260511/gpt_silver1000_after_topup68.predictions.jsonl`
- Promotion summary:
  `artifacts/annotation_review/formal_v2_trainval/gold_topup68_gpt54mini_20260511/gold_topup68_promotion_summary.json`
- Frozen 500-row human-gold annotations:
  `resources/annotations/formal_gold_v2_trainval/`
- Frozen 1000-row GPT-silver annotations:
  `resources/annotations/formal_silver_v2_trainval/`
- Frozen gold causal graphs:
  `artifacts/graphs/formal_gold_v2_trainval_gold500_20260511/`
- Frozen silver causal graphs:
  `artifacts/graphs/formal_silver_v2_trainval_gpt1000_20260511/`

Human feedback applied during the 68-row promotion:

- If an ego-controlling red/yellow traffic light and crossing pedestrians are
  both visible, the action is `stop`, the scene is
  `traffic_light_interaction`, and the primary factor is
  `traffic_light_state`. Pedestrians remain visible variables/evidence, not the
  dominant cause.
- Construction on the left/right lane, curb, shoulder, or roadside is
  contextual when the current ego lane remains open and passable. It should not
  create `yield` or `stop` unless it intrudes into or blocks the ego corridor.

500-row human-gold distribution:

- action:
  - `go`: 258
  - `stop`: 154
  - `yield`: 88
- scene type:
  - `normal_driving`: 224
  - `traffic_light_interaction`: 122
  - `frontal_obstacle_interaction`: 45
  - `pedestrian_interaction`: 44
  - `traffic_sign_interaction`: 33
  - `mixed_interaction`: 20
  - `adjacent_lane_interaction`: 12

## Readiness

The reviewed JSONL contains the core information needed for causal-graph
construction:

- ego action: `human_action`
- scene family: `human_scene_type`
- action-critical variables: `human_primary_factors`
- visual scene variables:
  - `human_pedestrian_presence`
  - `human_pedestrian_crossing_status`
  - `human_traffic_light_state`
  - `human_traffic_sign_state`
  - `human_front_obstacle_presence`
  - `human_adjacent_lane_blocked`
  - `human_vehicle_density`
  - `human_two_wheeler_presence`
- free-text human evidence: `human_notes`

The reviewed JSONL has now been materialized into the Exp01/Exp02 annotation
schema: one final annotation JSON per sample under
`resources/annotations/formal_gold_v2_trainval/final` plus a formal manifest.
The silver rows are materialized separately under
`resources/annotations/formal_silver_v2_trainval/final`.

## Cleanup Applied Before Freeze

The reviewed 500-row gold subset has been normalized for the following
consistency rules:

- No reviewed gold rows have empty required human fields.
- Green-light `go` rows with no conflict use `no_active_hazard` as the primary
  factor instead of `traffic_light_state`.
- `stop` and `yield` rows no longer use `no_active_hazard`; they point to the
  visible causal factor, such as traffic light, traffic sign, pedestrian,
  obstacle, or adjacent-lane blockage.
- `go` rows with `no_active_hazard` no longer mark ego-path
  `pedestrian_crossing_status` as `crossing` or `waiting`; visible but
  non-conflicting pedestrians remain represented by `human_pedestrian_presence`
  and the human note.
- Visible red/yellow signals that do not govern the current ego decision were
  normalized to `traffic_light_state: none` so they do not create spurious
  stop/yield causal paths.
- Ego-controlling red/yellow lights dominate crossing-pedestrian rationales:
  use `stop` and `traffic_light_state` as the primary factor.
- Side/roadside construction that does not affect the current ego lane remains
  contextual and should not trigger `yield` or `stop`.

## Exp01 Graph Logic Assessment

The layered graph structure is conceptually coherent:

1. L0 perception evidence records what is visible in the front triplet.
2. L1 scene variables normalize observations into causal variables.
3. L2 planning constraints convert action-relevant variables into constraints.
4. L3 counterfactual probes target primary causal factors.
5. L4 driving advice records `go`, `yield`, or `stop`.

Recent code updates applied for the current annotation standard:

- `traffic_sign_state` is now represented as a graph variable, planning
  constraint, action-path source, and counterfactual target.
- Perception-prefill variants preserve GPT/human-like `suggested_gold_action`
  and `primary_factors_prefill`, avoiding coarse symbolic rules that would turn
  many valid `yield` cases into `stop`.
- Layered action edges are now limited to active or primary constraints, so
  contextual variables such as low vehicle density do not create spurious action
  paths.

Current validation status:

- `resources/annotations/formal_gold_v2_trainval/validation_summary.json`:
  `ok=true`
- `resources/annotations/formal_silver_v2_trainval/validation_summary.json`:
  `ok=true`
- `artifacts/graphs/formal_gold_v2_trainval_gold500_20260511/validation_summary.json`:
  `validation_ok=true`, `validation_error_count=0`
- `artifacts/graphs/formal_silver_v2_trainval_gpt1000_20260511/validation_summary.json`:
  `validation_ok=true`, `validation_error_count=0`

Remaining work after graph freeze:

- Generate InternVL3.5-2B gold500 visual prefill for Exp01-A2/A3.
- Run Exp02 B2-B6 model predictions from the exported prompts.
- Implement and run Exp03 advice generation.
