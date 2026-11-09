"""Helpers for consistent generated artifact names."""

from __future__ import annotations


def format_artifact_name(
    template: str,
    *,
    experiment_id: str = "",
    variant_id: str = "",
    label_set: str = "",
    backend: str = "",
    model_slug: str = "",
    run_tag: str = "",
) -> str:
    """Format a configured artifact filename template."""

    return template.format(
        experiment_id=experiment_id,
        variant_id=variant_id,
        label_set=label_set,
        backend=backend,
        model_slug=model_slug,
        run_tag=run_tag,
    )
