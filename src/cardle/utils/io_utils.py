"""Small IO helpers shared across the project."""

from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
from typing import Iterable, List

import yaml


PORTABLE_PROJECT_PATH_ANCHORS = (
    "data/raw/",
    "resources/",
    "artifacts/",
    "configs/",
    "docs/",
    "src/",
    "paper/",
)


def ensure_parent(path: Path) -> None:
    """Create the parent directory for a file path if needed."""

    path.parent.mkdir(parents=True, exist_ok=True)


def resolve_path(root: Path, value: str | Path) -> Path:
    """Resolve a path relative to a project root when needed.

    Some frozen artifacts record absolute paths from the machine that created
    them. If such a path points inside the project, resolve it against the
    current project root so the same artifact works on servers and containers.
    """

    path_value = str(value)
    relative_fragment = project_relative_fragment(path_value)
    if relative_fragment:
        return root / relative_fragment

    path = Path(value)
    return path if path.is_absolute() else root / path


def project_relative_fragment(value: str | Path) -> Path | None:
    """Return the project-relative portion of a frozen absolute path."""

    normalized = str(value).replace("\\", "/")
    for anchor in PORTABLE_PROJECT_PATH_ANCHORS:
        if anchor in normalized:
            return Path(normalized[normalized.index(anchor) :])
    return None


def portable_path_name(value: str | Path) -> str:
    """Return a file name for POSIX or Windows-style path strings."""

    raw = str(value)
    if "\\" in raw or ":" in raw:
        return PureWindowsPath(raw).name
    return Path(raw).name


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> List[object]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_json(path: Path, payload: object) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, record: object) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: Iterable[object]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}


def write_yaml(path: Path, payload: object) -> None:
    ensure_parent(path)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
