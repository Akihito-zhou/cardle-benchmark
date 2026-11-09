# Documentation Map

Use this directory as a navigation layer, not as a place to duplicate every
experiment result. Machine-readable results live under
`artifacts/results/formal_v2_trainval/current/`.

## Directory Roles

- `protocols/`: annotation, schema, review, metric, and human-rating
  protocols that define how the gold labels and the reported scores are
  produced (Exp03/Exp04 metrics and rubrics included).

## Results

The unified result entry point is:

```text
artifacts/results/formal_v2_trainval/current/
```

Important files:

- `STATUS.md`: human-readable current result matrix.
- `01_exp01/tables/`: Exp01 VLM prefill, graph-construction, and review metrics.
- `02_exp02/tables/`: Exp02 action-accuracy metrics and diagnostic subsets.
- `02_exp02/runs/`: Exp02 records, predictions, and evaluation JSON.
- `03_exp03/tables/`: Exp03 advice-generation result index.
- `04_exp04/tables/`: Exp04 cross-experiment validation and human-rating tables.
- `05_component_controls/`: flat role-annotation and edge-ablation controls
  (see its README).

Regenerate the summary tables after new runs:

```bash
python tools/collect_formal_v2_results.py
```
