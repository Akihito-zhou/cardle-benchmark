# Experiment Configs

Current paper-facing configs for the selected formal_v2 trainval dataset.

## Formal Matrix Naming Rule

Condition IDs must describe the experimental condition only. Model identity is
stored separately in the model column or, for Exp01 variant directories, as the
prefix before `__`.

- Exp01 shared baselines:
  - `A0_no_graph_direct_state`
  - `A1_structured_only_graph`
- Exp01 per-model conditions:
  - `{model}__A2_flat_graph`
  - `{model}__A3_layered_graph`
- Exp02 shared baselines:
  - `B0_*` rule oracle
  - `B1_*` rule engine
- Exp02 per-model prompt conditions:
  - `B2_direct_state`
  - `B3_compact_role_graph`
  - `B3_lite_role_graph`
  - `B4_natural_graph`
  - `B5_shuffled_compact_role_graph`
  - `B6_contradictory_compact_role_graph`

Every non-shared VLM model must have every non-shared condition on every
reported dataset split. Legacy Exp01 variant IDs such as
`A2_internvl35_2b_flat_graph`, `A3_internvl35_2b_layered_graph`,
`A4_qwen3vl_2b_layered_graph`, and `A5_internvl35_8b_layered_graph` are
provenance-only aliases and should not be used as paper condition names.

## Current Configs

- `exp01_formal_v2_trainval_gold500_20260511.yaml`
  - legacy primary Exp01 config for the 500-row human-reviewed gold core.
  - uses `sample_ids_file` to avoid accidentally scanning all trainval samples.
  - A1/A2/A3 use `graph_builder.action_policy: graph_boundary_v2`, so final
    `graph.suggested_action` is derived from causal variables and the
    `ego_path_constraint_level` boundary, not copied from VLM
    `suggested_gold_action`.
  - A2/A3 require:
    `artifacts/perception/vlm_prefill/formal_v2_trainval/internvl35_2b_gold500.predictions.jsonl`.
- `exp01_formal_v2_trainval_silver1000_20260511.yaml`
  - legacy diagnostic Exp01 config for the 1000-row GPT-silver set.
  - uses the same graph-derived action contract as the gold config.
  - A2/A3 require:
    `artifacts/perception/vlm_prefill/formal_v2_trainval/internvl35_2b_silver1000.predictions.jsonl`.
- `exp01_formal_v2_trainval_gold500_qwen3vl2b_20260516.yaml`
  - legacy Qwen3-VL-2B layered-only run. Use the 20260521 matrix config for
    formal comparison.
- `exp01_formal_v2_trainval_silver1000_qwen3vl2b_20260516.yaml`
  - legacy Qwen3-VL-2B layered-only silver companion. Use the 20260521 matrix
    config for formal comparison.
- `exp01_formal_v2_trainval_gold500_matrix_20260521.yaml`
  - formal Exp01 gold500 matrix with shared A0/A1 and A2/A3 for
    InternVL3.5-2B, Qwen3-VL-2B, and InternVL3.5-8B.
- `exp01_formal_v2_trainval_silver1000_matrix_20260521.yaml`
  - formal Exp01 silver1000 matrix with the same model/condition layout.
- `exp01_formal_v2_trainval_silver_extra_cap8_matrix_20260521.yaml`
  - formal Exp01 silver-extra cap8 supplement matrix, reported separately from
    gold500 and silver1000.
- `exp02_formal_v2_trainval_gold500_20260511.yaml`
  - primary Exp02 prompt/intervention config for B0-B6 over the 500-row
    human-gold core. Model prediction files under each B condition must cover
    the same B2-B6/B3-lite set for every reported VLM.
- `exp02_formal_v2_trainval_silver1000_20260511.yaml`
  - diagnostic Exp02 prompt/intervention config for B0-B6 over the 1000-row
    GPT-silver set, with the same per-model completion rule.
- `exp02_formal_v2_trainval_silver_extra_cap8_20260520.yaml`
  - Exp02 silver-extra cap8 supplement config, reported separately.

Silver rows are not included in primary gold configs. Use
`resources/annotations/formal_silver_v2_trainval/manifest.json` and
`artifacts/graphs/formal_silver_v2_trainval_gpt1000_20260511/` only for
auxiliary silver diagnostics.

The previous scaffold-only Exp01/Exp02 outputs were archived under
`artifacts/archive/2026-05-11_scaffold_only_not_model_results/`; they are not
paper results because they did not include full InternVL model inference.
