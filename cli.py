#!/usr/bin/env python3
"""Launcher — run the CLI from the project root."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

CLI_DIR = Path(__file__).resolve().parent / "CLI"
sys.path.insert(0, str(CLI_DIR))

if __name__ == "__main__":
    runpy.run_path(str(CLI_DIR / "cli.py"), run_name="__main__")
