#!/usr/bin/env python3
"""CLI entrypoint for `python -m beats`."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
