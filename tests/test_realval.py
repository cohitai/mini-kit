"""The real-review validation quarter: stable, about a quarter, never in the training questions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import realval  # noqa: E402


def test_split_is_stable_and_about_a_quarter():
    ids = [f"review{i:05d}" for i in range(4000)]
    share = sum(map(realval.is_val, ids)) / len(ids)
    assert 0.22 < share < 0.28
    assert [realval.is_val(i) for i in ids[:50]] == [realval.is_val(i) for i in ids[:50]]
