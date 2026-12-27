"""Backward-compatibility test runner for photo_curator.

Re-exports the test suites from tests/ so that legacy invocations of
`pytest test_album_selector.py` continue to run all unit tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on sys.path
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tests import (
    test_audit_lock,
    test_cli,
    test_image_scoring,
    test_optional_backends,
    test_regressions,
    test_reliability,
    test_scoring,
    test_selection,
    test_storage,
)

__all__: list[str] = []

# Re-export every test and fixture, so new ones never have to be listed here.
for _module in (
    test_audit_lock,
    test_cli,
    test_image_scoring,
    test_optional_backends,
    test_regressions,
    test_reliability,
    test_scoring,
    test_selection,
    test_storage,
):
    for _name, _value in vars(_module).items():
        _defined_here = getattr(_value, "__module__", None) == _module.__name__
        _is_fixture = type(_value).__name__ == "FixtureFunctionDefinition"
        if _is_fixture or (_defined_here and _name.startswith(("test_", "Test"))):
            if globals().get(_name, _value) is not _value:
                raise RuntimeError(f"Duplicate test name across modules: {_name}")
            globals()[_name] = _value
            __all__.append(_name)
