"""Shared smoke-test logic for verifying local dataset and evaluator setup."""

from __future__ import annotations

import sys
from pathlib import Path

from cardle.evaluation.compute_metrics import run_metric_evaluation
from cardle.utils.io_utils import read_yaml, resolve_path, write_json


def verify_local_setup(
    project_root: Path,
    config_path: Path,
    split_file: Path,
) -> dict:
    """Verify that the local research environment can load data and run metrics."""

    config = read_yaml(config_path)
    dataset_cfg = config.get("dataset", {})
    artifacts_cfg = config.get("artifacts", {})
    resources_cfg = config.get("resources", {})

    dataroot = resolve_path(project_root, dataset_cfg["nuscenes_root"])
    version = dataset_cfg.get("nuscenes_version", "v1.0-mini")
    setup_smoke_dir = resolve_path(
        project_root,
        artifacts_cfg.get("setup_smoke_dir", "artifacts/runs/setup_smoke"),
    )
    evaluation_dir = resolve_path(
        project_root,
        resources_cfg.get("evaluation_dir", "resources/evaluation"),
    )

    required_paths = [
        dataroot,
        dataroot / version,
        dataroot / "samples",
        dataroot / "sweeps",
        dataroot / "maps",
        split_file,
        evaluation_dir / "cardle_metrics_sample_input.records.jsonl",
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required setup paths:\n- " + "\n- ".join(missing))

    setup_smoke_dir.mkdir(parents=True, exist_ok=True)
    try:
        from nuscenes.nuscenes import NuScenes
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "verify-setup needs nuscenes-devkit. Install the project environment "
            "or run this check inside the research Docker image."
        ) from exc

    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=False)

    metrics_output = setup_smoke_dir / "sample_eval.metrics.json"
    diagnostics_output = setup_smoke_dir / "sample_eval.diagnostics.jsonl"
    run_metric_evaluation(
        input_path=evaluation_dir / "cardle_metrics_sample_input.records.jsonl",
        output_path=metrics_output,
        diagnostics_path=diagnostics_output,
    )

    summary = {
        "environment": {"python": sys.version.split()[0]},
        "dataset": {
            "version": version,
            "root": str(dataroot),
            "scene_count": len(nusc.scene),
            "sample_count": len(nusc.sample),
            "sample_data_count": len(nusc.sample_data),
            "sample_annotation_count": len(nusc.sample_annotation),
            "map_count": len(nusc.map),
        },
        "artifacts": {
            "split_file": str(split_file),
            "metrics_output": str(metrics_output),
            "diagnostics_output": str(diagnostics_output),
        },
    }
    write_json(setup_smoke_dir / "summary.json", summary)
    return summary
