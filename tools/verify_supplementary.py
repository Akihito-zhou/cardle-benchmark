#!/usr/bin/env python3
"""Verify supplementary tables against frozen CARDLE result files."""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "artifacts/results/formal_v2_trainval/current"
EXP01 = EXP / "01_exp01/tables"
EXP02 = EXP / "02_exp02/tables"
EXP03 = EXP / "03_exp03/tables"
EXP04 = EXP / "04_exp04/tables"
PORT = ROOT / "artifacts/results/portability_summary/current/tables"
SUPP = ROOT / "supplementary.tex"
if not SUPP.exists():  # private repository layout
    SUPP = ROOT / "supplementary/supplementary.tex"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def one(data: list[dict[str, str]], **query: str) -> dict[str, str]:
    found = [row for row in data if all(row.get(key) == value for key, value in query.items())]
    if len(found) != 1:
        raise AssertionError(f"expected one row for {query}, found {len(found)}")
    return found[0]


def close(actual: str | float, expected: float, tol: float = 5.1e-4) -> None:
    if not math.isclose(float(actual), expected, abs_tol=tol):
        raise AssertionError(f"{actual} != {expected}")


def require(tex: str, snippet: str) -> None:
    if snippet not in tex:
        raise AssertionError(f"supplement is missing: {snippet}")


def require_re(tex: str, pattern: str, description: str) -> None:
    if not re.search(pattern, tex, flags=re.DOTALL):
        raise AssertionError(f"supplement is missing row: {description}")


def table_block(tex: str, label: str) -> str:
    marker = f"\\label{{{label}}}"
    label_at = tex.index(marker)
    table_at = tex.rfind("\\begin{table}", 0, label_at)
    long_at = tex.rfind("\\begin{longtable}", 0, label_at)
    start = max(table_at, long_at)
    if start < 0:
        raise AssertionError(f"cannot find table start for {label}")
    environment = "longtable" if long_at > table_at else "table"
    end_marker = f"\\end{{{environment}}}"
    end = tex.index(end_marker, label_at) + len(end_marker)
    return tex[start:end]


def average_ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        stop = index + 1
        while stop < len(ordered) and ordered[stop][1] == ordered[index][1]:
            stop += 1
        rank = (index + stop - 1) / 2 + 1
        for position in range(index, stop):
            result[ordered[position][0]] = rank
        index = stop
    return result


def spearman(values_a: list[float], values_b: list[float]) -> float:
    rank_a = average_ranks(values_a)
    rank_b = average_ranks(values_b)
    mean_a = sum(rank_a) / len(rank_a)
    mean_b = sum(rank_b) / len(rank_b)
    numerator = sum((a - mean_a) * (b - mean_b) for a, b in zip(rank_a, rank_b, strict=True))
    denominator = math.sqrt(
        sum((a - mean_a) ** 2 for a in rank_a)
        * sum((b - mean_b) ** 2 for b in rank_b)
    )
    return numerator / denominator


def exact_mcnemar(model_only: int, baseline_only: int) -> float:
    discordant = model_only + baseline_only
    return min(
        1.0,
        2
        * sum(math.comb(discordant, k) for k in range(min(model_only, baseline_only) + 1))
        / (2**discordant),
    )


def main() -> int:
    tex = SUPP.read_text(encoding="utf-8")

    agreement = rows(ROOT / "artifacts/annotation_review/formal_v2_trainval/gold500_agreement_human_human_overlap100.csv")
    action = one(agreement, variable="gold_action")
    factors = one(agreement, variable="primary_factors")
    close(action["percent_agreement"], 0.84)
    close(action["cohen_kappa"], 0.7301)
    close(action["krippendorff_alpha"], 0.7308)
    close(factors["cohen_kappa"], 0.6166)
    repair_files = list(EXP02.glob("exp02_format_repair_*gold500_masked_track_v2*.json"))
    main_repair_files = [path for path in repair_files if "M_B8" not in path.name]
    repair_counts = [
        int(json.loads(path.read_text(encoding="utf-8")).get("format_repaired_count", 0))
        for path in main_repair_files
    ]
    masking_audit = json.loads(
        (
            EXP
            / "02_exp02/runs/exp02_formal_v2_trainval_gold500_masked_track_v2_20260610/masking_audit.json"
        ).read_text(encoding="utf-8")
    )
    assert masking_audit["passed"] is True
    assert {
        masking_audit["leak_error_count"],
        masking_audit["consistency_error_count"],
        masking_audit["rule_engine_mismatch_count"],
    } == {0}
    assert {
        condition["record_count"]
        for name, condition in masking_audit["conditions"].items()
        if name != "M_B8_minimal_pair_role_graph"
    } == {312}
    assert sum(repair_counts) == 145
    assert max(repair_counts) == 32
    table = table_block(tex, "tab:s1")
    require(table, "Action & 100 & 0.840 & 0.730 & 0.731")
    require(table, "Primary-factor set & 100 & 0.740 & 0.617 & 0.617")
    require(table, "Core-312 prompt audit: 312 records; 0 leakage, consistency, or rule-program mismatches")
    require(table, "145 affected outputs; maximum 32/312")

    repair_checks = [
        ("exp01_repair_experiment_internvl35_8b_comparisons.csv", 0.1856, 0.0898, 0.0195),
        ("exp01_repair_experiment_silver1000_internvl35_8b_comparisons.csv", 0.1515, 0.0202, 0.0023),
    ]
    table = table_block(tex, "tab:s2")
    repair_sets = [
        ("Core-500", "exp01_repair_experiment_internvl35_8b_arms.csv", repair_checks[0]),
        ("Scale-1000", "exp01_repair_experiment_silver1000_internvl35_8b_arms.csv", repair_checks[1]),
    ]
    for set_name, arms_name, (comparison_name, targeted, random, p_value) in repair_sets:
        comparison = one(rows(EXP01 / comparison_name), comparison="targeted_vs_random")
        close(comparison["targeted_recovery"], targeted)
        close(comparison["other_recovery"], random)
        close(comparison["mcnemar_exact_p"], p_value)
        arms = rows(EXP01 / arms_name)
        target = one(arms, arm="targeted")
        random_row = one(arms, arm="random")
        require_re(
            table,
            rf"{set_name}.*?Targeted & {target['n_errors']} & {target['recovered']} & {target['recovery_rate']} & \[{target['recovery_wilson_low']}, {target['recovery_wilson_high']}\] & {target['net_accuracy']} & {comparison['mcnemar_exact_p']}",
            f"{set_name} targeted repair",
        )
        require_re(
            table,
            rf"Random\s*& {random_row['n_errors']} & {random_row['recovered']}\s*& {random_row['recovery_rate']} & \[{random_row['recovery_wilson_low']}, {random_row['recovery_wilson_high']}\] & {random_row['net_accuracy']}",
            f"{set_name} random repair",
        )

    scale = rows(EXP02 / "exp02_silver_mtrack_deltas.csv")
    scale_scene = rows(EXP02 / "exp02_cluster_sensitivity.csv")
    table = table_block(tex, "tab:s3")
    for model, display, gain, scene_p_text in (
        ("qwen3vl_8b", "Qwen3-VL-8B", 0.5878, "$<0.001$"),
        ("varco2_14b", "VARCO-14B", 0.5420, "$<0.001$"),
        ("internvl35_8b", "InternVL3.5-8B", 0.2748, "$0.001$"),
    ):
        row = one(scale, model=model)
        scene = one(
            scale_scene,
            dataset="Scale-262",
            model=model,
            contrast="supplied_structure_gain",
        )
        close(row["delta"], gain)
        assert float(scene["scene_cluster_ci_low"]) > 0
        if model == "internvl35_8b":
            close(scene["scene_cluster_sign_flip_p"], 0.000505, 5e-7)
        else:
            assert float(scene["scene_cluster_sign_flip_p"]) < 0.0005
        scene_ci = (
            f"[{float(scene['scene_cluster_ci_low']):.4f}, "
            f"{float(scene['scene_cluster_ci_high']):.4f}]"
        )
        require(
            table,
            f"{display} & {row['baseline_accuracy']} & {row['condition_accuracy']} & {row['delta']} & [{row['bootstrap_ci_low']}, {row['bootstrap_ci_high']}] & $<0.001$ & {scene_ci} & {scene_p_text}",
        )

    controls = rows(EXP02 / "exp02_disentangle_track_decomposition.csv")
    significance = rows(EXP02 / "exp02_unified_significance.csv")
    table = table_block(tex, "tab:s4")
    control_models = {
        "gemma3_12b": "Gemma-3-12B",
        "internvl35_2b": "InternVL3.5-2B",
        "internvl35_8b": "InternVL3.5-8B",
        "llava_ov_7b": "LLaVA-OV-7B",
        "qwen3vl_2b": "Qwen3-VL-2B",
        "qwen3vl_32b": "Qwen3-VL-32B",
        "qwen3vl_8b": "Qwen3-VL-8B",
        "varco2_14b": "VARCO-14B",
    }
    comparisons = ("semantic_contrast", "cot_contrast", "exemplar_increment", "graph_vs_exemplar_cot")
    for model, display in control_models.items():
        pieces = []
        for comparison in comparisons:
            result = one(controls, model=model, delta_name=comparison)
            q_row = one(
                significance,
                experiment="exp02",
                track="disentangle_gold500",
                comparison=comparison,
                model=model,
            )
            q_value = float(q_row["bh_q_value"])
            q_text = "$<.001$" if q_value < 0.001 else f"{q_value:.4f}".lstrip("0")
            pieces.extend((f"{float(result['delta']):.4f}", q_text))
        require(table, f"{display} & " + " & ".join(pieces))

    transitions = rows(ROOT / "supplementary/source_data/exp02_directed_transitions.csv")
    hosted_gate = rows(ROOT / "supplementary/source_data/exp02_gate_full_set.csv")
    full_gate = rows(ROOT / "artifacts/results/exp02_corrupt_following/current/tables/exp02_corrupt_following.csv")
    familiar = rows(EXP02 / "exp02_hard_v2_track_pair_consistency.csv")
    masked = rows(EXP02 / "exp02_masked_track_pair_consistency.csv")
    table = table_block(tex, "tab:s5")
    joint = {
        row["model"]: f"{float(row['joint_differing']):.4f}"
        for row in rows(ROOT / "artifacts/results/paper_diagnostics/current/exp02_joint_target_following.csv")
    }
    for transition in transitions:
        model = transition["model_key"]
        familiar_value = one(familiar, model=model)["pair_consistent_rate"] if any(row["model"] == model for row in familiar) else ""
        masked_value = one(masked, model=model)["pair_consistent_rate"] if any(row["model"] == model for row in masked) else ""
        if transition["n_b3_correct_must_change"] == "0":
            gate_values = ["--", "--", "--"]
        else:
            gate_values = [f"{float(transition[key]):.4f}" for key in ("follow_corrupt_rate", "world_correct_rate", "other_rate")]
        pieces = [transition["n_b3_correct_must_change"], *gate_values]
        pieces.extend((f"{float(familiar_value):.4f}" if familiar_value else "--", f"{float(masked_value):.4f}" if masked_value else "--"))
        pieces.append(joint[transition["model"]])
        require(table, f"{transition['model']} & " + " & ".join(pieces))
    assert all(
        int(row["n_action_changing"]) == 180
        and float(row["follow_changed_rate"]) == 1.0
        and float(row["keep_earlier_rate"]) == 0.0
        and float(row["other_rate"]) == 0.0
        for row in hosted_gate
    )
    for row in hosted_gate:
        display = row["model"].replace("Claude-Sonnet-4.6", "Claude Sonnet 4.6").replace("Gemini-3.1-Pro", "Gemini 3.1 Pro")
        require(
            table,
            f"{display} & {row['n_action_changing']} & {row['follow_changed_rate']} & {row['keep_earlier_rate']} & {row['other_rate']} & -- & -- & {joint[display]}",
        )
    deltas = {row["model"]: float(row["delta"]) for row in rows(EXP02 / "exp02_masked_track_deltas.csv") if row["delta_name"] == "graph_necessity_gap"}
    open_keys = ["qwen3vl_32b", "qwen3vl_8b", "varco2_14b", "gemma3_12b", "internvl35_2b", "internvl35_8b", "llava_ov_7b", "qwen3vl_2b"]
    full_rates = {row["model_key"]: float(row["follow_corrupt_act"]) for row in full_gate}
    open_rho = spearman([deltas[key] for key in open_keys], [full_rates[key] for key in open_keys])
    all_rho = spearman(
        [deltas[key] for key in open_keys] + [deltas[row["model_key"]] for row in hosted_gate],
        [full_rates[key] for key in open_keys] + [float(row["follow_changed_rate"]) for row in hosted_gate],
    )
    close(open_rho, 0.81, 0.005)
    close(all_rho, 0.87, 0.005)
    require(table, "$0.81$")
    require(table, "$0.87$")

    advice = rows(EXP03 / "exp03_multimodel_advice.csv")
    table = table_block(tex, "tab:s6")
    for model in ("internvl35_8b", "qwen3vl_8b", "varco2_14b", "qwen3vl_2b"):
        display = one(advice, model=model, condition="C0")["model_label"]
        for index, condition in enumerate(("C0", "C1", "C2", "C3")):
            row = one(advice, model=model, condition=condition)
            prefix = f"{display} & {condition}" if index == 0 else f"& {condition}"
            require(
                table,
                prefix + " & " + " & ".join(row[key] for key in ("advice_action_consistency", "primary_factor_f1", "causal_chain_completeness", "graph_contradiction_rate")),
            )
    wrong = one(rows(EXP03 / "exp03_c5_corrupted_graph.csv"), group="overall")
    close(wrong["faithfulness_to_input"], 0.9845)
    close(wrong["world_correctness"], 0.0086)
    require(table, "Wrong graph, InternVL3.5-8B} & 0.9845")
    require(table, "[0.9708, 0.9918]")
    require(table, "0.0086")

    human = json.loads((EXP04 / "exp04_exp03_human_alignment_50x4.json").read_text(encoding="utf-8"))
    assert human["n_paired_records"] == 200
    assert [round(item["quadratic_weighted_kappa"], 3) for item in human["iaa"]] == [0.892, 0.821, 0.696]
    close(human["human_vs_automatic"]["human_correctness_vs_auto_consistency"]["point_biserial_r"], 0.865)
    close(human["human_vs_automatic"]["human_faithfulness_vs_graph_contradiction"]["point_biserial_r"], -0.6495)
    close(human["human_vs_automatic"]["human_faithfulness_vs_chain_completeness"]["spearman_r"], -0.1021)
    table = table_block(tex, "tab:s7")
    dimension_rows = [
        ("Correctness", "human_correctness_mean", human["iaa"][0]),
        ("Usefulness", "human_usefulness_mean", human["iaa"][1]),
        ("Graph agreement", "human_causal_faithfulness_mean", human["iaa"][2]),
    ]
    for label, mean_key, iaa in dimension_rows:
        means = [one(human["per_condition"], condition=condition)[mean_key] for condition in (
            "C0_direct_scene_advice", "C1_structured_state_advice", "C2_graph_conditioned_advice", "C3_graph_trace_advice"
        )]
        require(table, f"{label} & " + " & ".join(f"{value:.2f}" for value in means) + f" & {iaa['quadratic_weighted_kappa']:.3f}")
    require(table, "0.865")
    require(table, "-0.6495")
    require(table, "-0.1021")
    human_sample = rows(EXP04 / "exp04_exp03_advice_review_sheet_50x4_master.csv")
    assert len(human_sample) == 200
    selected_actions: dict[str, str] = {}
    for row in human_sample:
        selected_actions.setdefault(row["record_id"], row["expected_action"])
    assert len(selected_actions) == 50
    assert {
        action: sum(value == action for value in selected_actions.values())
        for action in ("go", "stop", "yield")
    } == {"go": 17, "stop": 17, "yield": 16}
    assert len({row["scene_type"] for row in human_sample}) == 7
    assert len({row["intervention_variable"] for row in human_sample}) == 7
    c3 = [row for row in human_sample if row["condition"] == "C3_graph_trace_advice"]
    assert len(c3) == 50
    assert {row["failure_layer"] == "none" for row in c3} == {False, True}
    require(table, "17 go, 17 stop, and 16 yield actions")
    require(table, "all seven scene types and all seven change variables")
    require(table, "C3 includes both successful and failure cases")

    portability = [row for row in rows(PORT / "portability_summary.csv") if row["domain"] != "Driving"]
    assert len(portability) == 21
    assert sum(row["sig"] != "n.s." for row in portability) == 20
    assert sum(row["model"] in {"GPT-5.4", "Claude-Sonnet-4.6", "Gemini-3.1-Pro"} and row["sig"] != "n.s." for row in portability) == 9
    table = table_block(tex, "tab:s8")
    for row in portability:
        p_text = "$<.001$" if float(row["mcnemar_p"]) < 0.001 else f"{float(row['mcnemar_p']):.6f}".lstrip("0")
        significance = "no" if row["sig"] == "n.s." else "yes"
        display = row["model"].replace("Claude-Sonnet-4.6", "Claude Sonnet 4.6").replace("Gemini-3.1-Pro", "Gemini 3.1 Pro")
        require(
            table,
            f"{display} & {float(row['M_B2a']):.3f}".replace(" 0.", " .")
            + f" & {float(row['M_B3']):.3f} & {float(row['gap']):.3f}".replace(" 0.", " .").replace(" -0.", " -.")
            + f" & {p_text} & {significance}",
        )
    # Frozen discordant counts for the three no-package cells above the
    # position baseline: Qwen/PW 52:51, Sonnet/PW 40:29, VARCO/CLUTRR 62:50.
    # They are recorded in supplementary/source_data/exp05_baseline_tests.csv.
    baseline_tests = rows(ROOT / "supplementary/source_data/exp05_baseline_tests.csv")
    expected_tests = {
        ("ProofWriter", "Qwen3-VL-8B"): (52, 51, 1.0),
        ("ProofWriter", "Claude-Sonnet-4.6"): (40, 29, 0.2284),
        ("CLUTRR", "VARCO-14B"): (62, 50, 0.2986),
    }
    for (domain, model), (model_only, baseline_only, p_value) in expected_tests.items():
        row = one(baseline_tests, domain=domain, model=model)
        assert (int(row["model_only_correct"]), int(row["baseline_only_correct"])) == (model_only, baseline_only)
        close(exact_mcnemar(model_only, baseline_only), p_value)
        close(row["exact_mcnemar_p"], p_value)
    for token in ("0.272", "0.304", "0.280", "0.2284", "0.2986"):
        require(tex, token)

    # Table S9: component controls, from the scene-level control table.
    controls = rows(EXP / "05_component_controls/tables/component_control_scene_level.csv")
    table = table_block(tex, "tab:s9")
    names = {"qwen3vl_8b": "Qwen3-VL-8B", "varco2_14b": "VARCO-14B", "qwen3vl_32b": "Qwen3-VL-32B", "gemma3_12b": "Gemma-3-12B",
             "internvl35_8b": "InternVL3.5-8B", "internvl35_2b": "InternVL3.5-2B", "qwen3vl_2b": "Qwen3-VL-2B", "llava_ov_7b": "LLaVA-OV-7B"}

    def control_row(contrast: str, model: str) -> dict[str, str]:
        return one(controls, contrast=contrast, model=model)

    def cell(row: dict[str, str], key: str = "control", star: bool = True) -> str:
        return f"{float(row[key]):.3f}" + ("$^{*}$" if star and float(row["scene_sign_flip_p"]) < 0.05 else "")

    def signed(row: dict[str, str]) -> str:
        return f"{float(row['delta']):+.3f}" + ("$^{*}$" if float(row["scene_sign_flip_p"]) < 0.05 else "")

    for model, name in names.items():
        flat, edge, follow_flat, follow_edge = (control_row(c, model) for c in ("flat_vs_correct", "edge_vs_correct", "follow_flat", "follow_edge"))
        gain, literal = (control_row(c, model) for c in ("boolean_gain", "boolean_vs_correct"))
        require(table, f"{name} & {cell(flat, 'source', False)} & {cell(flat)} & {cell(edge)} & {cell(follow_flat, 'source', False)} & {cell(follow_flat)} & {cell(follow_edge)} \\\\")
        require(table, f"{name} & {cell(gain, 'source', False)} & {cell(gain, 'control', False)} & {signed(gain)} & {signed(literal)} \\\\")
    for model in ("internvl35_8b", "qwen3vl_8b", "varco2_14b", "qwen3vl_2b"):
        agr, contra, path = (control_row(c, model) for c in ("Agr", "Contra", "PathCov"))
        require(table, f"{names[model]} & {cell(agr, 'source', False)} & {cell(agr)} & {cell(contra, 'source', False)} & {cell(contra)} & {cell(path, 'source', False)} & {cell(path)} \\\\")

    labels = rows(EXP / "05_component_controls/tables/package_label_scene_level.csv")
    for model, name in names.items():
        follow = one(labels, contrast="follow_neutral_vs_labelled", model=model)
        accuracy = one(labels, contrast="accuracy_labelled_vs_correct", model=model)
        require(table, f"{name} & {cell(follow, 'source', False)} & {cell(follow)} & {cell(accuracy, 'source', False)} & {cell(accuracy)} \\\\")

    table_labels = set(re.findall(r"\\label\{(tab:s\d+)\}", tex))
    if table_labels != {f"tab:s{index}" for index in range(1, 10)}:
        raise AssertionError(f"unexpected supplementary table labels: {sorted(table_labels)}")

    print("supplementary verification passed: Tables S1--S9 match frozen artifacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
