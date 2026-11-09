# CARDLE examples gallery

A small, curated set of **real** benchmark records rendered for quick
understanding. Every case is a genuine gold500 counterfactual record with a real
model prediction and the derived audit verdict — not a mock-up.

These figures are illustrative. The benchmark asset is the **structured
per-record JSON** next to each figure (`case_NN.json`, schema `cardle_case_v1`):
state, role graph, intervention, expected answer, model output, and audit. Any
record can be regenerated this way; we ship a gallery, not a figure per record.

## Categories

| Folder | What it shows |
| --- | --- |
| `correct_graph_use/` | Masked M-B3: the model changes its action *because* the role graph's gate licenses it (audit ✓). |
| `graph_ignored/` | Masked M-B3: the gate licenses a change but the model keeps the factual action (audit ✗). |
| `prior_dominated_failure/` | Anti-prior: the supplied rule disagrees with commonsense and the model follows its prior (audit ✗). |
| `corrupted_graph_following/` | Masked M-B6: the model faithfully follows a *corrupted* graph and gets the wrong answer (audit ✗). |

`gallery_manifest.json` lists the exact `record_id` and model behind each figure.

## Reproduce / extend

```bash
# regenerate the whole gallery (SVG + PNG) from the released run directories
python tools/build_examples_gallery.py

# export any record as a self-contained case JSON ...
python tools/export_cases.py --run-dir <condition_run_dir> --out data/cases/<name>

# ... then render it (SVG, plus PNG if rsvg-convert / ImageMagick is present)
python tools/render_case.py --case data/cases/<name>/<record>.json \
    --model qwen3vl_8b --output my_case.svg --png
```

## A note on camera frames

nuScenes frames are **not** redistributed. The camera row shows labelled
placeholders; `render_case.py --frames FL F FR` will reference local frame paths
for a private render, but no pixels are ever written into the committed figures.
