"""
src/nta/config.py
-----------------
This module is responsible for loading and providing the project's configuration.

What it does:
  - Finds the project root automatically, no matter where you run your script from.
  - Reads config/config.yaml once and caches the result so the file isn't opened
    repeatedly during a long session.
  - Gives you a simple get_path() helper that turns a short key (like "models_dir")
    into a full, absolute directory path and creates the directory if it doesn't
    exist yet -- so you never have to worry about "FileNotFoundError: directory
    missing" errors in other modules.

Why this matters:
  Every other module in this project imports from here instead of hard-coding paths
  or reading YAML themselves. This single source of truth makes it easy to change
  a directory name or add a new setting in one place and have it apply everywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Project root detection
# ---------------------------------------------------------------------------
# This file lives at  <project_root>/src/nta/config.py
# Going up three levels (.parent × 3) gives us the project root reliably,
# regardless of the current working directory.
_HERE = Path(__file__).resolve()          # .../src/nta/config.py
_PROJECT_ROOT = _HERE.parent.parent.parent  # .../network-traffic-analyzer/

_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"

# Module-level cache: populated on first call to get_config().
_config_cache: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config() -> dict[str, Any]:
    """
    Read config/config.yaml from disk and return it as a plain Python dictionary.

    Raises:
        FileNotFoundError: If config.yaml cannot be found at the expected location.
        yaml.YAMLError:    If the file exists but contains invalid YAML.
    """
    if not _CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found at: {_CONFIG_PATH}\n"
            "Make sure you are running from inside the 'network-traffic-analyzer' "
            "project directory, or that the file has not been deleted."
        )

    with _CONFIG_PATH.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(
            f"Expected config.yaml to contain a YAML mapping (dict), "
            f"but got {type(config).__name__}. Please check the file."
        )

    return config


def get_config() -> dict[str, Any]:
    """
    Return the configuration dictionary, loading it from disk on the first call
    and returning the cached copy on every subsequent call.

    This is the function you should call in all other modules:
        from nta.config import get_config
        cfg = get_config()
        label_col = cfg["data"]["label_column"]
    """
    global _config_cache
    if _config_cache is None:
        _config_cache = load_config()
    return _config_cache


def get_path(key: str) -> Path:
    """
    Look up a directory path by its short key name (e.g. "models_dir") from the
    "paths" section of config.yaml, resolve it to an absolute path relative to the
    project root, create the directory if it does not exist, and return it.

    Args:
        key: One of the keys under the 'paths' section in config.yaml
             (e.g. "raw_data_dir", "models_dir", "logs_dir").

    Returns:
        An absolute pathlib.Path that is guaranteed to exist on disk.

    Raises:
        KeyError: If the key is not found in the 'paths' section.
    """
    cfg = get_config()

    paths_section: dict[str, str] = cfg.get("paths", {})
    if key not in paths_section:
        available = ", ".join(paths_section.keys()) if paths_section else "(none)"
        raise KeyError(
            f"Path key '{key}' not found in the 'paths' section of config.yaml.\n"
            f"Available keys: {available}"
        )

    relative = Path(paths_section[key])
    # If the value is already absolute (unusual but valid), use it as-is.
    absolute = relative if relative.is_absolute() else _PROJECT_ROOT / relative

    # Create the directory tree if it doesn't already exist.
    # exist_ok=True means no error if it already exists.
    absolute.mkdir(parents=True, exist_ok=True)

    return absolute


def get_project_root() -> Path:
    """Return the absolute path of the project root directory."""
    return _PROJECT_ROOT
