"""
tests/test_smoke.py
-------------------
Fast smoke tests that verify the project scaffold is wired up correctly.

What it does:
  Runs four quick checks using pytest:
    (a) The 'nta' package can be imported.
    (b) get_config() returns a dict with the expected top-level sections.
    (c) get_path("models_dir") resolves and creates a real directory on disk.
    (d) Calling get_logger("test") twice does NOT add duplicate handlers.

Why these tests matter:
  These tests do not test any ML logic — that comes in later milestones.
  What they DO verify is that all the wiring we set up in M0 is correct:
  the package is discoverable, the config file is readable and well-formed,
  the path helper works, and the logger is idempotent. If these pass,
  every future module can safely build on top of this scaffold.

Run with:
  pytest -v
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Make sure src/ is on the path when running pytest from the project root,
# in case the package hasn't been installed with pip install -e .
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # tests/
_SRC = _HERE.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


# ---------------------------------------------------------------------------
# (a) The 'nta' package can be imported
# ---------------------------------------------------------------------------
def test_nta_importable() -> None:
    """'import nta' should work after pip install -e . or with src/ on sys.path."""
    import nta  # noqa: F401 — we just need the import to succeed

    assert hasattr(nta, "__version__"), (
        "nta.__version__ is missing from __init__.py"
    )


# ---------------------------------------------------------------------------
# (b) get_config() returns a dict with required top-level keys
# ---------------------------------------------------------------------------
def test_get_config_has_required_sections() -> None:
    """Config dict must contain the four top-level sections defined in TASK 3."""
    from nta.config import get_config

    cfg = get_config()

    assert isinstance(cfg, dict), f"get_config() should return dict, got {type(cfg)}"

    required_sections = {"paths", "data", "training", "dashboard", "logging"}
    missing = required_sections - cfg.keys()
    assert not missing, (
        f"config.yaml is missing these top-level sections: {missing}"
    )


# ---------------------------------------------------------------------------
# (c) get_path("models_dir") returns an existing directory
# ---------------------------------------------------------------------------
def test_get_path_models_dir_exists() -> None:
    """get_path('models_dir') must return a Path that points to a real directory."""
    from nta.config import get_path

    p = get_path("models_dir")

    assert isinstance(p, Path), f"get_path() should return pathlib.Path, got {type(p)}"
    assert p.is_dir(), (
        f"get_path('models_dir') returned {p}, but that directory does not exist. "
        "get_path() should create it automatically."
    )


# ---------------------------------------------------------------------------
# (d) Calling get_logger("test") twice does NOT add duplicate handlers
# ---------------------------------------------------------------------------
def test_get_logger_no_duplicate_handlers() -> None:
    """get_logger() must be idempotent: two calls must not double the handlers."""
    from nta.logger import get_logger

    logger_first  = get_logger("test_duplicate_check")
    handler_count_after_first = len(logger_first.handlers)

    logger_second = get_logger("test_duplicate_check")
    handler_count_after_second = len(logger_second.handlers)

    assert logger_first is logger_second, (
        "Both calls should return the exact same Logger object."
    )
    assert handler_count_after_first == handler_count_after_second, (
        f"Handler count changed from {handler_count_after_first} to "
        f"{handler_count_after_second} on the second call — duplicate handlers detected!"
    )
    # There should be at least one handler (the console handler).
    assert handler_count_after_first >= 1, (
        "Logger has no handlers at all — get_logger() did not set any up."
    )
