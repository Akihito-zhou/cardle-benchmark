# CARDLE Naming Crosswalk (paper ↔ code/artifacts)

The paper uses short, reader-facing names. The code, directory tree, configs,
and run artifacts keep their **original** identifiers (`gold500`, `silver1000`,
`formal_*`, the `B*` / `M_*` / `D*` condition folders). **Nothing in the code was
renamed** — this file is the bridge so a reader of the paper can find the exact
artifact, and a reader of the repo can find the paper term.

Rule of thumb: **paper name = role-based**; **code name = historical/dated**.

---

## 1. Dataset splits

| Paper name | Role | Size | Label grade | Code annotation directory | `annotation_set_id` / token in configs & run-dirs |
|---|---|---|---|---|---|
| **Core-500** | primary evidence (all headline results) | 500 | human-reviewed (κ=0.730) | `resources/annotations/formal_gold_v2_trainval/` | `formal_gold_v2_trainval_gold500_20260511` · token `gold500` |
| **Scale-1000** | scale / deterministic-answer replication only | 1000 | GPT-calibrated | `resources/annotations/formal_silver_v2_trainval/` | `formal_silver_v2_trainval_gpt1000_20260511` · token `silver1000` |
| **Rare-416** | rare-action corrective (repairs Scale-1000 go-dominance) | 416 | GPT-calibrated | `resources/annotations/formal_silver_v2_trainval_extra_v3_scene_cap8_20260520/` | `formal_silver_v2_trainval_extra_v3_scene_cap8_20260520` · token `silver_extra_cap8` |
| **Selected-1500** | the disjoint core = Core-500 ∪ Scale-1000 | 1500 | mixed | `resources/annotations/formal_v2_trainval/` (selection) | `formal_v2_trainval` (1500-clip selection) |

Notes:
- Core-500 and Scale-1000 are **disjoint** and together are exactly the 1500-clip
  selected core. Rare-416 is a **separate draw** (246 further trainval scenes,
  ≤8 records/scene) and is disjoint from both.
- Ego-action distribution (go/stop/yield): Core-500 = 51.6/30.8/17.6 %;
  Scale-1000 = **93.8**/4.0/2.2 % (go-dominated → never a standalone accuracy);
  Rare-416 = 16.8/27.6/**55.5** %.
- An older, uncapped variant `formal_silver_v2_trainval_extra_v3_20260520` (482
  clips) also exists.
- The published paper uses Core-500 (Core-312) and Scale-1000 (Scale-262) only.
  Rare-416 and the Selected-1500 draft pool are development data and are not
  shipped in the public release.

---

## 2. Exp02 conditions — semantic (un-masked) B-track

Run family (Core-500): `02_exp02/runs/exp02_formal_v2_trainval_gold500_hard_graph_dependency_20260524/`

| Paper | Meaning | Run-dir condition folder (code) |
|---|---|---|
| **B2a** | state only, no rules | `B2a_state_only_no_rules` |
| **B2b** | state + legality rules | `B2b_state_plus_rules` |
| **B3** | + compact role graph (the graph condition) | `B3_compact_role_graph` |
| **B6** | corrupted / contradictory graph (faithfulness probe) | `B6_contradictory_compact_role_graph` |
| **B8** | minimal pair (state fixed, graph role flipped) | `B8_minimal_pair_role_graph` |

Auxiliary conditions present in some run-dirs (e.g. silver/extra runs):
`B0_rule_oracle`, `B1_rule_engine`, `B4_natural_graph`,
`B5_shuffled_compact_role_graph`, `B3_lite_role_graph`.

---

## 3. Exp02 conditions — masked (**Track M**)

Run family (Core-500): `02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610/`
Manifest size = **312** (direction-balanced; M-B8 minimal pair = 624 = 312×2).

| Paper | Meaning | Run-dir condition folder (code) |
|---|---|---|
| **M-B2a** | masked floor (state only) | `M_B2a_state_only_no_rules` |
| **M-B2b** | masked state + rules | `M_B2b_state_plus_rules` |
| **M-B3** | masked + graph (**headline**: graph-necessity) | `M_B3_compact_role_graph` |
| **M-B6** | masked + corrupted graph (probe) | `M_B6_contradictory_compact_role_graph` |
| **M-B8** | masked minimal pair | `M_B8_minimal_pair_role_graph` |

**Masked graph-necessity gap** (headline quantity) = M-B3 − M-B2a.

---

## 4. Exp02 tracks → run-dir families (Core-500)

| Paper track | Purpose | Run-dir family |
|---|---|---|
| **Track M** (masking) | remove the prior shortcut | `..._masked_track_v2_20260610` |
| **Track A** (anti-prior) | rules contradict priors | `..._antiprior_track_20260610` (`A_B3_antiprior_masked`, `A_B3_antiprior_role_graph`) |
| **Track D** (knowledge-source) | decompose competence sources | `..._disentangle_track_20260610` (`D2_masked_state_cot`, `D3_masked_state_fewshot`) |
| semantic graph-dependency | un-masked B-track | `..._hard_graph_dependency_20260524` |
| direction balance | both-direction interventions | `..._bidirectional_20260519` |

---

## 5. Knowledge-source decomposition (**Track D**, D0–D4)

Only D2 and D3 are separate runs; D0/D1/D4 **reuse** other conditions.

| Paper | Increment over baseline | Component | Source condition |
|---|---|---|---|
| **D0** | — | masked baseline | = M-B2a (reused) |
| **D1** | D1−D0 | pretraining prior (semantic state) | semantic state condition |
| **D2** | D2−D0 | chain-of-thought | `D2_masked_state_cot` |
| **D3** | D3−D0 | in-context exemplars | `D3_masked_state_fewshot` |
| **D4** | D4−D3 | explicit causal graph | = M-B3 (reused) |

---

## 6. Experiment stages → directory roots

| Paper | Stage | Run-dir root (Core-500 family) |
|---|---|---|
| **Exp01** | causal-graph construction + localization repair | `01_exp01/runs/exp01_formal_v2_trainval_gold500_*` |
| **Exp02** | counterfactual reasoning (central) | `02_exp02/runs/exp02_formal_v2_trainval_gold500_*` |
| **Exp03** | advice generation | `03_exp03/runs/exp03_formal_v2_trainval_gold500_*` |
| **Exp04** | audit + human review | `04_exp04/` |
| Component controls | flat role annotations (M-B3F/M-B6F), advice edge ablation (C2N), Boolean masking (M-B2aB/B2bB/B3B/B6B), edge-encoded roles (M-B3E/M-B6E) | `05_component_controls/` (scripts: `tools/component_controls/`) |

Configs live in `configs/experiments/exp0?_formal_v2_trainval_gold500_*.yaml`
(silver variants use the `silver1000` token).

---

## 7. Cross-experiment metrics (Exp04)

Defined in `docs/protocols/exp04_metric_protocol.md`; built by
`tools/build_exp04_validation_tables.py`.

| Code | Name | Dimension |
|---|---|---|
| **E1** | action / decision agreement | ground-truth agreement |
| **CEC** | counterfactual explanation consistency (action ∧ effect) | counterfactual validity |
| **ISS** | must-change intervention sensitivity | sensitivity |
| **RCA** | rationale causal alignment | faithfulness |
| **AF** | factor grounding overlap | grounding / hallucination control |
| **NLU** | natural-language advice usability proxy | plausibility / usefulness |

---

---

## 8. WSDM v2 manuscript terms → code names

The submitted manuscript uses plain-language names; nothing in the code was
renamed. This section is the bridge between the two.

**Read this section first.** Sections 1–7 above were written against an earlier
draft and still use its vocabulary (`M-B2a`, "masked graph-necessity gap",
"Track A"). Where the two disagree, the manuscript uses the names below; the
code names in sections 1–7 remain correct.

### 8.1 Evaluation sets

| Manuscript | Meaning | Code / token |
|---|---|---|
| **Core-500** | 500 human-reviewed records; Exp1 + review agreement | `gold500` |
| **Core-312** | the 312-record per-record masked package test (subset of Core-500) | manifest of `..._masked_track_v2_20260610` (size 312) |
| **Scale-1000** | automatically labeled pool; targeted re-query at scale | `silver1000` |
| **Scale-262** | distribution-matched subset of Scale-1000 replicating the package test | `Scale-262` in `exp02_cluster_sensitivity.csv` |
| **Advice set (581)** | scene + one controlled change pairs | `03_exp03/tables/` |
| **Rule set (180)** | action-changing Core-312 records | `antiprior_gold500` track (n=180) |

### 8.2 The four Exp2 prompts

| Manuscript | Prompt contents | Run-dir condition folder |
|---|---|---|
| **no package** | masked case only | `M_B2a_state_only_no_rules` |
| **rules only** | masked case + action rules | `M_B2b_state_plus_rules` |
| **correct package** | rules + reviewed graph + reading instructions | `M_B3_compact_role_graph` |
| **changed package** | same, with the deciding role/gate altered | `M_B6_contradictory_compact_role_graph` |
| **role pairs** (earlier drafts: "same-scene role pairs", "minimal pairs") | scene fixed, role and gate of the changed variable flipped; only that variable's rule supplied | `M_B8_minimal_pair_role_graph` |
| **rule rewrite** (fig. "anti-prior") | one action rule replaced | `A_B3_antiprior_masked` |

Unmasked (familiar-label) counterparts drop the `M_` prefix: `B2a`, `B2b`, `B3`,
`B6`, `B8`.

### 8.3 Metric names in the released tables

| Manuscript | Definition | Column value in artifacts |
|---|---|---|
| **package gain** $\Delta_{\rm gain}$ | correct − no package | `graph_necessity_gap` (in `exp02_unified_significance.csv`) · `supplied_structure_gain` (in `exp02_cluster_sensitivity.csv`) |
| $\Delta_{\rm struct}$ | correct − changed package | `role_gate_increment` · `correct_vs_gate_flipped` |
| rules-only contribution | correct − rules only | `rules_controlled_increment` |
| graph contradiction drop | fall in contradicting responses | `contradiction_drop` |
| rule-rewrite following | agreement with the rewritten rule | `masked_vs_semantic_graph_following` |
| targeted re-query | repair vs. random / full re-ask | `targeted_vs_random` · `targeted_vs_full` |

`track` values map as: `masked_gold500` = per-record masked Core-312, `semantic_gold500` =
familiar-label Core-312, `antiprior_gold500` = rule rewrite, `disentangle_gold500`
= the step-by-step / examples comparisons, `silver1000` = Scale-1000.

The 109 rows of `exp02_unified_significance.csv` are the Benjamini--Hochberg
family referred to in the manuscript's statistics paragraph.

---

_Last updated: 2026-11-03. If you rename a paper-facing term, update this file
and `paper/figures/` together._
