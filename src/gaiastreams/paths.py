"""Project paths."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """$GAIA_DR_DATA, else data.nosync/ (kept out of iCloud sync on macOS), else data/."""
    env = os.environ.get("GAIA_DR_DATA")
    if env:
        return Path(env)
    nosync = ROOT / "data.nosync"
    return nosync if nosync.is_dir() else ROOT / "data"


DATA = data_dir()
RAW = DATA / "raw"
