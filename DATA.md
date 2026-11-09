# CARDLE Data Card

CARDLE is built on top of the **nuScenes** driving dataset. This document
states what data ships with the release, what does not, the licensing, and how
to obtain the parts we cannot redistribute.

## What ships in this repository

- **CARDLE annotations and manifests** under `resources/annotations/`:
  the reviewed causal-graph annotations, counterfactual manifests, gold/silver
  label sets, and split definitions. These are text/JSON artifacts derived from
  nuScenes metadata — **no images, no raw sensor data**.
- Prompts, schemas, and evaluation specs under `resources/`.
- Evaluation inputs, selected per-record Exp2 predictions and evaluations, and
  result **summary tables and manifests** under
  `artifacts/results/.../current/`. Image bundles are not shipped.

## What does NOT ship (you must obtain it separately)

- **nuScenes images and raw sensor data.** Per the nuScenes license, camera
  frames and raw data are not redistributed by this project, apart from three
  downscaled thumbnails in `assets/cardle_figure1.png` (Figure 1 of the paper),
  which remain under the nuScenes terms (CC BY-NC-SA 4.0). The front-triplet
  images used by Experiments 1, 3, and the human-review UI are NOT included.
- `data/raw/` is git-ignored and intentionally empty in the release.

## Obtaining nuScenes

1. Register and download nuScenes (trainval) from
   <https://www.nuscenes.org/nuscenes> under its own terms of use.
2. Place it under `data/raw/nuscenes/` (the directory the pipeline reads).
3. CARDLE's annotation files reference nuScenes samples by token, so once
   nuScenes is in place the deterministic benchmark (graph use, counterfactual
   reasoning, metrics) reproduces from the shipped annotations.

## Licensing

| Component | License |
|-----------|---------|
| Source code (`cardle` package, `tools/*.py`, configs, launcher) | MIT (see `LICENSE`) |
| CARDLE annotations / manifests (`resources/annotations/`) | CC BY-NC-SA 4.0 |
| nuScenes images & raw data | nuScenes terms (not redistributed here) |

The annotations are a derivative of nuScenes, which is released under
**CC BY-NC-SA 4.0** (non-commercial, share-alike). The share-alike term
requires the derived annotations to carry the same license, so CARDLE
annotations are **CC BY-NC-SA 4.0**: free for non-commercial research with
attribution, derivatives under the same terms. Full text:
<https://creativecommons.org/licenses/by-nc-sa/4.0/>.

## Portability domains (Experiment 5)

Experiment 5 ports the masked graph-necessity protocol off driving onto three
public text-reasoning datasets. As with nuScenes, **no raw third-party data is
redistributed** — only the anonymized, generated CARDLE manifests and the result
tables ship.

**What ships** (under
`artifacts/results/{metaqa_2hop,proofwriter_cwa,clutrr_kinship}/current/05_exp05/`):

- `runs/.../{M_B2a,M_B3,M_B6}/records.jsonl` — the masked evaluation inputs
  (entities/relations/attributes/persons replaced by abstract tokens
  `e#`/`r#`/`a#`/`c#`). **No verbatim source text:** the real-name decode maps are
  stripped and identifiers are hashed. 250 records × 3 conditions per domain.
- `tables/exp05_<domain>_masked_gap.{csv,json}` — per-model M-B2a / M-B3 / M-B6
  accuracy, the masked graph-necessity gap, and exact-McNemar significance.
- `portability_summary/current/tables/portability_summary.*` — the combined
  four-domain gap table.

**What does NOT ship:** the raw source datasets (MetaQA KB, ProofWriter theories,
CLUTRR stories) and the per-model prediction outputs. Obtain the sources
separately to regenerate manifests with `tools/build_exp05_<domain>_subset.py`;
`data/{kgqa,proofwriter,clutrr}` are git-ignored.

**Sources, licenses, and attribution:**

| Domain | Source | License | Cite |
|--------|--------|---------|------|
| MetaQA (KG-QA) | MetaQA / WikiMovies | CC BY 3.0 | Zhang et al. 2018; Miller et al. 2016 |
| ProofWriter (deduction) | ProofWriter | CC BY 4.0 | Tafjord et al. 2021 |
| CLUTRR (kinship) | CLUTRR | CC BY-NC 4.0 | Sinha et al. 2019 |

The shipped manifests are anonymized derivatives. CLUTRR is non-commercial
(CC BY-NC 4.0), compatible with this repo's CC BY-NC-SA 4.0 annotation license;
MetaQA (CC BY 3.0) and ProofWriter (CC BY 4.0) are permissive with attribution.
Cite the original dataset(s) if you use the corresponding manifests.

## Provenance note on silver labels

Sets under `resources/annotations/formal_silver_v2_trainval*` are
GPT-calibrated ("silver"). They are used only for deterministic-answer
replication of the gold results and are never standalone evidence; the
expected answers are produced by the deterministic rule engine, so label noise
affects scene realism, not answer correctness. See the paper's dataset and
limitations sections.

## Attribution

If you use CARDLE, please cite the paper (see `CITATION.cff`) and nuScenes.
