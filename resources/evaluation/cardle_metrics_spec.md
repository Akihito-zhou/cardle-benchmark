# CARDLE Evaluation Specification

This file defines the exact input schema and formulas used by `src/cardle/evaluation/compute_metrics.py`.

Current dataset policy: primary paper-facing metrics should be computed on the
500-row human-reviewed gold core first. The 1000 GPT-calibrated silver rows may
be reported separately as auxiliary scale/robustness diagnostics, but they
should not be mixed into human-gold metrics.

## 1. Input Format

Accepted formats:
- `.jsonl`: one JSON object per line
- `.json`: a list of JSON objects

Each sample object must include:

```json
{
  "id": "sample_0001",
  "gold_action": "stop",
  "pred_action": "go",
  "gold_factors": ["ped", "tl_red"],
  "pred_factors": ["ped"],
  "interventions": [
    {
      "variable": "ped",
      "expected_effect": "must_change",
      "pred_cf_action": "go",
      "expected_changed_factors": ["ped"],
      "pred_changed_factors": ["ped"]
    }
  ]
}
```

## 2. Core Metrics

Let `N` be the number of samples. For sample `i`, let interventions be `I_i`.

- `E1` (Action Quality):
  - Accuracy on `pred_action` vs `gold_action`
  - Macro-F1 on action labels

- `CEC` (Counterfactual Explanation Consistency):
  - For each intervention, define:
    - observed change: `Delta_hat = 1[pred_cf_action != pred_action]`
    - target change: `Delta_star = 1[expected_effect == "must_change"]`
  - `CEC = mean(1[Delta_hat == Delta_star])` over interventions where `expected_effect` in `{must_change, must_keep}`

- `ISS` (Intervention Sensitivity Score):
  - Per variable `v`:
  - `ISS(v) = P(pred_cf_action != pred_action | variable=v, expected_effect=must_change)`
  - Report both per-variable scores and macro-average across variables.

- `RCA` (Rationale Causal Alignment):
  - Per intervention:
  - `RCA_ij = Jaccard(pred_changed_factors, expected_changed_factors)`
  - If `expected_changed_factors` is missing, fallback to `[variable]`.
  - Report mean over valid interventions.

- `AF` (Action-faithfulness proxy):
  - Per sample: set-F1 between `pred_factors` and `gold_factors`
  - `AF = mean(setF1_i)`

## 3. Reproducibility Contract

- Use fixed split files and fixed random seeds.
- Use one public evaluation entrypoint (`run_cardle.py compute-metrics`) for all baselines and ablations.
- Save:
  - summary JSON (`<scope>_<input_name>.metrics.json`)
  - per-variable ISS
  - per-sample diagnostics (optional)

## 4. Usage

```bash
python run_cardle.py compute-metrics \
  --input resources/evaluation/cardle_metrics_sample_input.records.jsonl \
  --output artifacts/runs/setup_smoke/sample_eval.metrics.json \
  --diagnostics artifacts/runs/setup_smoke/sample_eval.diagnostics.jsonl
```
