# CARDLE

<h3 align="center">
A Prior-Controlled Benchmark for Verifying Supplied Structure Use in Graph-Conditioned Driving VLMs
</h3>

<p align="center">
CARDLE distinguishes answering a question correctly from answering it
<em>by using the decision structure supplied in the prompt</em>.
</p>

<p align="center">
  <a href="CITATION.cff">
    <img src="https://img.shields.io/badge/Paper-WSDM%202027-blue?style=plastic" alt="Paper accepted at WSDM 2027">
  </a>
  <a href="DATA.md">
    <img src="https://img.shields.io/badge/Data-Card-8A2BE2?style=plastic" alt="Data card">
  </a>
  <a href="#quick-check-no-dataset-needed">
    <img src="https://img.shields.io/badge/Eval-No%20GPU%20Smoke-success?style=plastic" alt="No-GPU evaluation smoke test">
  </a>
  <a href="examples/">
    <img src="https://img.shields.io/badge/Examples-Case%20Gallery-blue?style=plastic" alt="Case gallery">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/Code-MIT-black?style=plastic" alt="Code license MIT">
  </a>
  <a href="DATA.md#licensing">
    <img src="https://img.shields.io/badge/Annotations-CC%20BY--NC--SA%204.0-yellow?style=plastic" alt="Annotation license CC BY-NC-SA 4.0">
  </a>
</p>

<p align="center">
  <img src="assets/cardle_figure1.png" alt="Overview of CARDLE (Figure 1 of the paper)" width="920">
</p>

> **Core claim.** A correct answer is not enough: CARDLE asks whether a model's
> answer moves as required when the factor roles and gate in the supplied
> package change, while the masked case, rules, instructions, and output format
> stay fixed. It measures behavioral use of supplied role and gate information.
> The decision program does not read graph edges, so CARDLE does not test use of
> graph connectivity, and the central test runs on reviewed symbolic states
> without camera input.

## Overview

**CARDLE** tests whether a vision-language model's (VLM) answer actually
responds to the decision information supplied in its prompt, rather than to
pretraining priors, task templates, or fluent post-hoc rationales. It measures
**supplied-structure use**, not general causal reasoning and not driving safety.

The central test replaces every record's vocabulary with neutral tokens
(**per-record masking**) and regenerates the answers with a
deterministic rule engine. This removes commonsense shortcuts and makes
structure use measurable through four paired prompts on the same fixed case:

| Paper term | Supplied information | Code condition | What it tests |
| --- | --- | --- | --- |
| **no package** | masked case only | `M_B2a` | prior-only solvability |
| **rules only** | + the action rules | `M_B2b` | how much the written rules alone explain |
| **correct package** | + reviewed graph and reading instructions | `M_B3` | whether the complete package helps |
| **changed package** | same, deciding role/gate altered | `M_B6` | whether behaviour tracks the decision logic rather than extra text |

Two component controls separate the package's parts (folder
`artifacts/results/formal_v2_trainval/current/05_component_controls/`):
**flat role annotations** (M-B3F/M-B6F) give the same role and gate content as
text lines instead of a graph object, with matched instructions, and an
**edge ablation** for advice (C2N) removes only the graph edges.

`correct package − no package` is the **package gain**, the headline quantity
(stored as `graph_necessity_gap` / `supplied_structure_gain` in the tables).
See [`NAMING.md`](NAMING.md) for the full paper ↔ code crosswalk.

Two gaps summarize the benchmark logic:

```text
Δ_gain   = Acc(correct package) - Acc(no package)
Δ_struct = Acc(correct package) - Acc(changed package)
```

The complete pipeline is instantiated in driving. The released graph-use core
is also instantiated on **MetaQA**, **ProofWriter**, and **CLUTRR**, where the
supplied objects are domain-specific inference structures. This portability
test evaluates the measurement protocol; it does not redefine every transferred
domain structure as a causal graph.

| Resource | What to use |
| --- | --- |
| Data terms and setup | [`DATA.md`](DATA.md) |
| Detailed paper results | [`supplementary.pdf`](supplementary.pdf) |
| Check supplementary values | `python tools/verify_supplementary.py` |
| Offline metric smoke test | [Quick check](#quick-check-no-dataset-needed) |
| Real qualitative cases | [`examples/`](examples/) |
| Reproduce released numbers | [Path A](#path-a--recompute-released-numbers-from-shipped-artifacts) |
| Run your own model | [Path B](#path-b--run-cardle-on-your-own-model) |
| Citation metadata | [`CITATION.cff`](CITATION.cff) |

> CARDLE measures whether models can **read and apply** an externally supplied
> structure. It does **not** claim graph-connectivity use, faithful internal
> reasoning, causal discovery, causal effect estimation, or closed-loop driving
> safety. See the paper's limitations.

---

## What CARDLE contains

Three linked experiments, a transfer test, and an audit layer:

| Stage | Question | Key conditions |
|-------|----------|----------------|
| **Exp1: Build the graph** | Can a VLM's predicted scene state yield a checkable decision graph, and does rule-targeted re-querying guide repair? | construction arms + diagnosis-guided repair |
| **Exp2: Use the package** *(central)* | After per-record masking, does the answer respond to the supplied package? | no package / rules only / correct package / changed package + controls |
| **Exp3: Verbalize the graph** | Does written advice follow the supplied graph? | C0–C3 + deliberately wrong graph |
| **Text-domain transfer** | Does the same package-gain test work off driving? | MetaQA, ProofWriter, and CLUTRR |
| **Audit** | Robustness slices, failure taxonomy, human review | unified index; 200-record two-annotator advice review |

The benchmark ships the reviewed annotations and counterfactual manifests; the
nuScenes images themselves are **not** redistributed, apart from three downscaled thumbnails in the overview figure (see `DATA.md`). The
Experiment 5 portability manifests are anonymized derivatives of public datasets
and ship without their raw sources (also `DATA.md`).

---

## Repository layout

```text
.
|-- run_cardle.py            # single CLI launcher -> cardle.cli.main
|-- pyproject.toml           # installable `cardle` package (src layout)
|-- environment.yml          # exact conda environment used in the paper
|-- LICENSE / DATA.md / CITATION.cff
|-- supplementary.pdf/.tex # detailed tables cited by the paper
|-- supplementary/         # small added source tables used by the supplement
|-- src/cardle/              # the package (see "Package map" below)
|-- configs/experiments/     # experiment configs (gold500 / silver1000 / per-model)
|-- resources/
|   |-- annotations/         # reviewed gold/silver annotations + manifests
|   |-- prompts/ schemas/ splits/ evaluation/
|-- artifacts/results/.../current/   # released result tables + eval inputs
|-- tools/                   # table/metric builders + case export/render (tools/*.py)
|-- examples/                # pre-rendered gallery of real cases (SVG/PNG + JSON)
`-- docs/                    # metric protocols, review rubrics, annotation protocols
```

### Inspect any record as a figure

The benchmark is inspectable per record without shipping a figure for every
sample. Each record exports to a self-contained JSON (`cardle_case_v1`) and
renders to an SVG/PNG (front-camera triplet, role graph, intervention, expected
vs. model answer, audit flags) with no plotting dependencies:

```bash
python tools/build_examples_gallery.py        # regenerate examples/ (real cases; see note below)
python tools/export_cases.py  --run-dir <condition_run_dir> --out data/cases/x
python tools/render_case.py   --case data/cases/x/<record>.json \
    --model qwen3vl_8b --output case.svg --png
```

See `examples/` for a curated gallery (correct graph use, graph ignored,
prior-dominated failure, changed-package following). The prior-dominated cases
come from anti-prior runs that are not shipped, so regenerating the gallery
from this release rebuilds the other three groups and drops that one; the
shipped files under `examples/` remain the reference. nuScenes frames are never
redistributed — camera panels are placeholders unless you point `--frames` at a
local nuScenes install.

---

## Installation

Python ≥ 3.10. Either install the package:

```bash
pip install -e .            # core: deterministic benchmark + metrics + tables
pip install -e ".[vlm]"     # add torch/transformers to run models over scenes
```

…or recreate the exact paper environment with conda:

```bash
conda env create -f environment.yml
conda activate research
```

The launcher works without installation (it adds `src/` to the path):

```bash
python run_cardle.py --help
```

---

## Quick check (no dataset needed)

Confirm the install with the shipped metric sample — no nuScenes, no GPU:

```bash
python run_cardle.py compute-metrics \
  --input resources/evaluation/cardle_metrics_sample_input.records.jsonl \
  --output /tmp/cardle_smoke_metrics.json
```

You should get a JSON with `E1_action_accuracy`, `CEC`, `ISS_macro`, etc.

---

## Reproducing the paper's results

There are two paths. **Path A needs no GPU and no nuScenes** and recomputes the
released numbers exactly; **Path B** runs the benchmark on a model of your
choice and needs nuScenes plus a GPU.

### Path A — recompute released numbers from shipped artifacts

The released result directories under
`artifacts/results/formal_v2_trainval/current/` carry, for each Exp02
condition, the evaluation inputs (`records.jsonl`, `predictions_<model>.jsonl`)
and the committed evaluation (`eval_<model>_normalized.json`). The evaluator is
deterministic, so re-running it reproduces the paper's metrics bit-for-bit.

Example — the correct-package result for InternVL3.5-8B (M-B3 = 0.696, the
value behind the +0.266 package gain in the paper):

```bash
RUN=artifacts/results/formal_v2_trainval/current/02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610/M_B3_compact_role_graph

python run_cardle.py evaluate-exp02-counterfactual \
  --references "$RUN/records.jsonl" \
  --predictions "$RUN/predictions_internvl35_8b.jsonl" \
  --output /tmp/repro_mb3.json \
  --prediction-field prediction

python -c "import json; print(json.load(open('/tmp/repro_mb3.json'))['counterfactual_action_accuracy'])"
# -> 0.6955128205128205  (matches the committed eval)
```

The changed-package **following** analysis (does a model obey the changed graph, or
ignore it?) re-scores the shipped `M-B6` runs with no new inference:

```bash
python tools/build_exp02_corrupt_following.py   # 3-way: follow-corrupt / world-correct / other
# Prints the split over all 180 action-changing records (e.g. Qwen3-VL-8B
# follows the changed package at 0.956; InternVL3.5-8B keeps the earlier
# answer at 0.789).
```

The paper's values (Qwen3-VL-8B 0.951, InternVL3.5-8B 0.922; Table S5) use the
subset of those records that the model first answered correctly with the
correct package (162 and 153 records). They are in
`supplementary/source_data/exp02_directed_transitions.csv` and are checked by
`python tools/verify_supplementary.py`.

The Exp04 human-review analysis recomputes directly from the shipped scored
review sheets:

```bash
python tools/build_exp04_human_alignment.py    # Exp04 IAA + human-vs-automatic
```

The released artifacts ship the per-condition run outputs for the **Exp02
headline conditions** (masked Core-312: no package, rules only, correct package, and changed package) so those tables
recompute offline. The release also includes the frozen summary files used by
`supplementary.pdf`; run `python tools/verify_supplementary.py` to check every
displayed supplementary value without model inference. The full Exp01/Exp03 table builders
(`tools/collect_formal_v2_results.py`, `tools/build_exp03_results_summary.py`)
read run outputs that are regenerated via Path B to keep the release small. All
final summary tables are shipped under
`artifacts/results/formal_v2_trainval/current/**/tables/`.

### Path B — run CARDLE on your own model

Requires nuScenes (see [`DATA.md`](DATA.md)) and, for VLM inference, the
`[vlm]` extra and a GPU.

1. **Set up data and verify:**

   ```bash
   # place nuScenes under data/raw/nuscenes (see DATA.md), then:
   python run_cardle.py generate-nuscenes-split
   python run_cardle.py verify-setup
   ```

2. **Exp02 (central) — run your model over the counterfactual prompts**, then
   score it with the same deterministic evaluator used for every model:

   ```bash
   python run_cardle.py run-exp02-prompt-predictions \
     --records "$RUN/records.jsonl" \
     --model-name <hf-model-id> \
     --output /tmp/my_predictions.jsonl

   python run_cardle.py evaluate-exp02-counterfactual \
     --references "$RUN/records.jsonl" \
     --predictions /tmp/my_predictions.jsonl \
     --output /tmp/my_eval.json \
     --prediction-field prediction
   ```

   Because the prompts and rules are byte-identical across models, your model is
   scored on exactly the contract every reported model saw.

3. **Exp01 / Exp03** are config-driven:

   ```bash
   python run_cardle.py run-exp01-graph-construction \
     --config configs/experiments/exp01_formal_v2_trainval_gold500_20260511.yaml
   # Exp03 is a three-step flow: export advice records, run a model over them,
   # then score (run-exp03-advice-generation -> run-exp03-prompt-predictions
   # -> evaluate-exp03-advice).
   python run_cardle.py run-exp03-advice-generation \
     --config configs/experiments/exp03_formal_v2_trainval_gold500_revised_full_v3_1_20260606.yaml
   ```

   Add a new VLM by writing a backend under
   `src/cardle/perception/backends/` and registering it in `factory.py`; graph
   and rule logic stay model-agnostic.

> Tip: run with `--limit 1` before launching a full job. 2B-class models fit on
> a 12–24 GB GPU; the 32B models in the paper need a larger card.

---

## Portability (Experiment 5): three transfer domains

Experiment 5 ports the package-gain battery (M-B2a no package / M-B3 correct
package / M-B6 changed package) onto three public text-reasoning datasets —
**MetaQA** (knowledge-graph QA), **ProofWriter** (closed-world deduction), and
**CLUTRR** (kinship composition) — using the same invariant core with only the
domain slots swapped. The shipped manifests are anonymized (abstract tokens, no
verbatim source text); see [`DATA.md`](DATA.md) for sources and licenses.

The released gap tables are the headline result and need no GPU:

```bash
cat artifacts/results/clutrr_kinship/current/05_exp05/tables/exp05_clutrr_masked_gap.csv
python tools/build_portability_summary.py     # combined four-domain gap table
```

To recompute the numbers, run a model over the shipped masked records and rebuild
the per-domain table (needs the `[vlm]` extra and a GPU; no raw source data
required, the records are self-contained):

```bash
RUN=artifacts/results/clutrr_kinship/current/05_exp05/runs/exp05_clutrr_kinship_core250_masked_track_20260626
for COND in M_B2a M_B3 M_B6; do
  python tools/run_exp05_clutrr_predictions.py \
    --records "$RUN/$COND/records.jsonl" \
    --output  "$RUN/$COND/predictions_<label>.jsonl" \
    --model-name <hf-model-id>
done
python tools/build_exp05_clutrr_tables.py --run-dir "$RUN"   # -> gap + McNemar
```

The same three-step recipe applies to MetaQA and ProofWriter via their
`run_exp05_<domain>_predictions.py` / `build_exp05_<domain>_tables.py`. To
regenerate the masked manifests from scratch you also need the raw source dataset
(git-ignored under `data/`); `tools/build_exp05_<domain>_subset.py` builds them.

---

## Package map (`src/cardle/`)

| Subpackage | Role |
|------------|------|
| `cli/` | subcommand implementations dispatched by `run_cardle.py` |
| `data/` | nuScenes adapter, sample loading, scene-feature derivation |
| `perception/` | VLM visual-prefill pipeline + model backends (`backends/`) |
| `graphs/` | heuristic/layered causal-graph builders + null baseline |
| `interventions/` | symbolic rule engine + counterfactual rules |
| `domains/` | domain specs (driving + MetaQA/ProofWriter/CLUTRR) for the portable graph-use core |
| `experiments/` | Exp01/Exp02 runners |
| `evaluation/` | deterministic metrics, error analysis, graph review, shared masking kernel |
| `verifiers/` | rule-based output consistency checks |
| `definitions/` | shared constants and dataclasses (schemas) |
| `annotations/` | annotation generation and gold-label management |
| `config/`, `setup/`, `utils/` | path config, setup checks, IO helpers |

Key config knobs live in `configs/experiments/*.yaml` (`dataset`,
`perception_prefill`, `graph_builder`, `intervention_engine`, `model`,
`verifier`, `variants`) and local paths in
`configs/local/project_paths.local.yaml`.

---

## Data and licensing

CARDLE is built on **nuScenes**. Per the nuScenes license, no raw sensor data are redistributed here, and the only
images are three downscaled thumbnails in the overview figure — download nuScenes yourself and point the
pipeline at `data/raw/nuscenes`. The shipped annotations are a nuScenes
derivative under **CC BY-NC-SA 4.0** (non-commercial). The Experiment 5
portability manifests are anonymized derivatives of **MetaQA/WikiMovies**
(CC BY 3.0), **ProofWriter** (CC BY 4.0), and **CLUTRR** (CC BY-NC 4.0); the raw
sources are not redistributed. Full details, including per-source attribution and
the silver-label provenance note, are in [`DATA.md`](DATA.md). Source code is MIT.

## Citation

If you use CARDLE, please cite the paper (see [`CITATION.cff`](CITATION.cff))
and the nuScenes dataset.

```bibtex
@inproceedings{zhou2027cardle,
  title     = {{CARDLE}: A Prior-Controlled Benchmark for Verifying Supplied Structure Use in Graph-Conditioned Driving {VLMs}},
  author    = {Zhou, Bin and Mine, Tsunenori and Arakawa, Yutaka},
  booktitle = {Proceedings of the 20th ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  address   = {Hong Kong},
  publisher = {ACM},
  doi       = {10.1145/3862322.3863524}
}
```
