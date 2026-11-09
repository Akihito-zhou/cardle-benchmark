"""Allow `python -m cardle ...` after the package is installed."""

from __future__ import annotations

from cardle.cli.main import main


if __name__ == "__main__":
    raise SystemExit(main())
