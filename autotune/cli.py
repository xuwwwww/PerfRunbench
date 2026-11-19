"""Compatibility entry point for ``python -m autotune.cli``."""

from perfrunbench.cli import build_parser, main

__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
