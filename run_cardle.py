#!/usr/bin/env python3
"""Single local launcher that bootstraps the `src/` layout.

All real command logic lives under `src/cardle/cli/`. This file exists only so
the repository can be used without first installing the package in editable
mode. Keeping one launcher is much cleaner than keeping many top-level scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_python_path(project_root: Path) -> None:
    """Add `src/` to `sys.path` so the local package can be imported."""

    src_root = project_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))


def main() -> int:
    project_root = Path(__file__).resolve().parent
    _bootstrap_python_path(project_root)

    from cardle.cli.main import main as cli_main

    return int(cli_main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
