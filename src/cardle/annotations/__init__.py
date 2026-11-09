"""Utilities for preparing and freezing gold annotations."""

__all__ = [
    "freeze_reviewed_gold_annotations",
    "generate_formal_annotation_subset",
    "generate_pilot_annotation_subset",
    "validate_gold_directory",
]


def __getattr__(name: str):
    if name == "generate_pilot_annotation_subset":
        from .pilot_generation import generate_pilot_annotation_subset

        return generate_pilot_annotation_subset
    if name == "generate_formal_annotation_subset":
        from .formal_generation import generate_formal_annotation_subset

        return generate_formal_annotation_subset
    if name in {"freeze_reviewed_gold_annotations", "validate_gold_directory"}:
        from .gold_management import freeze_reviewed_gold_annotations, validate_gold_directory

        return {
            "freeze_reviewed_gold_annotations": freeze_reviewed_gold_annotations,
            "validate_gold_directory": validate_gold_directory,
        }[name]
    raise AttributeError(name)
