"""The real-review validation split: a fixed quarter of the real-review questions (v7's data,
scripts/make_real_train.py) that is NEVER trained on.

Why: the seed experiment (14 Dec) showed ~20 points of seed noise on real customers that the dev
set cannot see, and choosing a seed or recipe by its sealed score would tune on the test set.
This split is the honest middle ground: real phrasing, labelled the same way as the sealed set,
free to inspect and to choose on. The sealed set stays for the final, untouched number.

The split is by review id hash, so it never moves as questions are added.
"""

from __future__ import annotations

import hashlib

VAL_SHARE = 0.25


def is_val(review_id: str) -> bool:
    h = int(hashlib.sha1(f"realval:{review_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < VAL_SHARE
