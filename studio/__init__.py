"""Shared bootstrap for Studio. Keep optional graphics libraries local."""

import sys
from pathlib import Path

vendor = Path(__file__).resolve().parents[1] / ".venv-studio"
if vendor.is_dir():
    sys.path.insert(0, str(vendor))
