# CARDLE Prompt Resources

This directory keeps prompt text that is called by VLM tooling.
Keeping prompts here avoids long hard-coded prompt strings in Python code and
makes prompt versions auditable.

## Files

- `cardle_visual_prefill_prompt_v1.md`
  - Original visual-prefill prompt kept as a baseline/reference.
  - Called by `src/cardle/perception/prompting.py`.
  - Produces front-triplet scene labels, core variables, primary/contextual
    factors, interventions, evidence, confidence, and uncertainty notes.

- `cardle_visual_prefill_prompt_v2.md`
  - Formal-v2 visual-variable prefill prompt used by the current Exp01 script.
  - Select explicitly with `run-vlm-prefill --prompt-template v2`; omitting
    `--prompt-template` also uses this prompt.
  - Adds `ego_path_constraint_level` as an action-boundary field while keeping
    the v1 schema fields.
  - The direct VLM `suggested_gold_action` is diagnostic under the current
    Exp01 graph-derived action contract; final A2/A3 actions are derived by
    the graph from causal variables and `ego_path_constraint_level`.

- `cardle_visual_prefill_prompt_v3.md`
  - Compact dev50 gate candidate visual-prefill prompt.
  - Select explicitly with `run-vlm-prefill --prompt-template v3`.
  - Removes the long injected calibration block and uses a compact action
    contract: first classify `ego_path_constraint_level`, then map
    `clear -> go`, `caution -> yield`, and `blocked/mandatory_stop -> stop`.
  - Kept as a compact candidate for follow-up visual-variable extraction
    diagnostics, not as a paper-facing prompt ablation.

- `cardle_vlm_label_judge_prompt_v1.md`
  - Independent label-audit prompt.
  - Called by `tools/judge_vlm_labels.py`.
  - Used to triage whether an existing model-generated label needs human review.

- `cardle_human_review_calibration_v1.md`
  - Human-review rubric distilled from the current 500-row human-gold set.
  - Injected into both the visual prefill and judge prompts.
  - Captures ego-path relevance, mandatory stop priority, pedestrian/yield/stop
    calibration, obstacle handling, traffic sign handling, and vehicle density
    policy.

## Current Calibration Checkpoint

As of 2026-05-16, prompt behavior is calibrated against a 500-row human-reviewed
gold core plus a 1000-row GPT silver set. Two recently promoted human-review
rules are especially important:

- Ego-controlling red/yellow lights have higher causal priority than crossing
  pedestrians at the same intersection. Use `stop`,
  `traffic_light_interaction`, and `traffic_light_state` as the primary factor.
- Side-lane, curbside, shoulder, or roadside construction is contextual when
  the current ego lane remains open and passable. It should not trigger
  `yield` or `stop` unless it intrudes into or blocks the ego corridor.
- The archived yield-boundary diagnostics used prompt snapshots embedded in
  their prediction files. Do not compare those results to the current
  `cardle_visual_prefill_prompt_v2.md` by filename alone; compare the prompt text
  or prompt SHA.

## Naming

Use `cardle_<purpose>_prompt_v<version>.md` for executable prompts and
`cardle_<purpose>_calibration_v<version>.md` for shared rubric/calibration text.

When a prompt changes in a way that can affect generated labels, either update
the version suffix or record the prompt SHA in generated artifacts.

## Executable Prompt IDs

Only these named prompt IDs are executable:

- `v1`: original prompt. Use only for archived reproduction or
  controlled baseline comparisons.
- `v2`: previous formal-v2 candidate prompt. It remains the default for
  backward compatibility and is the current formal Exp01 script prompt.
- `v3`: compact dev50 gate candidate. It is not cleared for a full formal run
  as a prompt ablation; use only for follow-up visual-variable diagnostics
  unless the formal script is intentionally updated.

Omitting `--prompt-template` also resolves to `v2`, but formal experiment
scripts should still pass an explicit prompt ID so the run log is unambiguous.

Archived or ambiguous names such as `original`, `baseline`, `default`, `final`,
`yield_boundary`, and `yield_boundary_balanced` are intentionally disabled. For
archived reproduction, pass an explicit prompt file path and rely on the
persisted `prompt_sha256` in generated records.
