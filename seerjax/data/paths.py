"""Local paths for static configuration and external rule snapshots."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
JAX_DATA = Path(os.environ.get("SEER_JAX_DATA") or _data / "seerjax").resolve()
