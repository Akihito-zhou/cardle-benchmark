"""Unified CLI dispatcher for local CARDLE development workflows."""

from __future__ import annotations

import argparse
import sys

from . import (
    analyze_exp01_errors,
    compute_metrics,
    enrich_annotation_structured_prior,
    evaluate_vlm_prefill,
    evaluate_exp02_counterfactual,
    evaluate_exp03_advice,
    export_annotation_review_queue,
    export_layered_graph_review,
    freeze_gold_annotations,
    generate_assisted_review_candidates,
    generate_formal_annotation_subset,
    generate_nuscenes_split,
    generate_pilot_annotation_subset,
    run_exp01_graph_construction,
    run_exp02_counterfactual_intervention,
    run_exp02_prompt_predictions,
    run_exp03_advice_generation,
    run_exp03_prompt_predictions,
    run_vlm_prefill,
    validate_gold_annotations,
    verify_setup,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the shared top-level parser with subcommands."""

    parser = argparse.ArgumentParser(
        description="Run local CARDLE setup, evaluation, and experiment commands."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for module in (
        analyze_exp01_errors,
        compute_metrics,
        enrich_annotation_structured_prior,
        evaluate_vlm_prefill,
        evaluate_exp02_counterfactual,
        evaluate_exp03_advice,
        export_annotation_review_queue,
        export_layered_graph_review,
        freeze_gold_annotations,
        generate_assisted_review_candidates,
        generate_formal_annotation_subset,
        generate_nuscenes_split,
        generate_pilot_annotation_subset,
        run_exp01_graph_construction,
        run_exp02_counterfactual_intervention,
        run_exp02_prompt_predictions,
        run_exp03_advice_generation,
        run_exp03_prompt_predictions,
        run_vlm_prefill,
        validate_gold_annotations,
        verify_setup,
    ):
        module.register_subparser(subparsers)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected command module."""

    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
