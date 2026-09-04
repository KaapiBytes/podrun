#!/usr/bin/env python3
"""Entry point. Runs on stock macOS Python 3.9+ -- no install, no venv, no deps.

    python3 run.py run --dry-run
    python3 run.py run
"""
import sys

if sys.version_info < (3, 9):
    sys.exit("podrun needs Python 3.9+ (macOS ships 3.9 at /usr/bin/python3).")

from podrun.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
