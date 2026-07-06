"""Thin wrapper — delegates to log_guard.cli."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from log_guard.cli import main

if __name__ == "__main__":
    main()
