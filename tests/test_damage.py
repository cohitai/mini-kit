import importlib.util
from pathlib import Path

import pytest

from app.snapshot.damage import severity

spec = importlib.util.spec_from_file_location(
    "damage_eval", Path(__file__).resolve().parent.parent / "scripts" / "damage_eval.py"
)


def test_severity_bands():
    assert severity(0.0) == "none"
    assert severity(0.005) == "minor"
    assert severity(0.1) == "major"


def test_auroc():
    pytest.importorskip("numpy")  # the eval script needs the cv extra; CI installs base only
    pytest.importorskip("PIL")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert mod.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert mod.auroc([0.3], [1]) is None
