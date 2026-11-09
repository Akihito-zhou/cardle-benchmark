"""Shared helpers for package CLI commands."""

from __future__ import annotations

from pathlib import Path


def add_project_root_argument(parser) -> None:
    """Allow commands to override the inferred repository root when needed."""

    parser.add_argument(
        "--project-root",
        default="",
        help="Optional repository root override. Defaults to the current checkout.",
    )


def resolve_project_root(project_root_value: str) -> Path:
    """Resolve the repository root used by package CLI commands."""

    if project_root_value:
        return Path(project_root_value).resolve()
    return Path(__file__).resolve().parents[3]
