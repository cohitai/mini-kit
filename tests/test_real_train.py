"""v7's real-review questions: the leakage guard against the sealed set."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import make_real_train as mrt  # noqa: E402


def test_overlap_catches_near_copies_of_sealed_messages():
    sealed = [mrt.grams("o produto chegou quebrado e ninguem responde aos meus emails")]
    near = mrt.grams("Olá, o produto chegou quebrado e ninguem responde aos meus emails!!")
    other = mrt.grams("comprei duas cadeiras e so recebi uma, quero o reembolso da outra")
    assert mrt.overlap(near, sealed) >= 0.5
    assert mrt.overlap(other, sealed) < 0.5
    assert mrt.overlap(set(), sealed) == 0.0  # too short for a 4-gram: no false match


@pytest.mark.skipif(not mrt.ms.CASES.exists(), reason="the sealed cases are not published")
def test_sealed_set_is_loaded_with_orders_and_customers():
    orders, customers, gram_sets, texts = mrt.sealed()
    assert len(orders) == len(gram_sets) == 295
    assert customers and texts
