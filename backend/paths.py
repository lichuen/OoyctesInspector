from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Directory containing bundled read-only assets (e.g., frontend/dist)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


def get_user_data_root() -> Path:
    """Writable directory for projects, slides, and the global ML model."""
    env_override = os.environ.get("OOCYTELAB_DATA_DIR")
    if env_override:
        root = Path(env_override).expanduser().resolve()
    elif is_frozen():
        root = Path(sys.executable).resolve().parent / "data"
    else:
        root = Path(__file__).resolve().parent.parent / "data"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_frontend_dist_dir() -> Path:
    return get_bundle_root() / "frontend" / "dist"
