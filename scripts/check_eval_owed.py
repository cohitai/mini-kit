"""CI: is there a committed eval result for what the model is told now?

Compares app.fingerprint (prompt EN/PT, gate note, tool definitions) with the fingerprint in the
newest evals/results/<timestamp>.json. Different -> exit 1: run `make eval` and commit the result.
Results from before fingerprints existed pass with a warning (enforced from the next run on).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.fingerprint import model_inputs_fingerprint  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    runs = sorted((ROOT / "evals" / "results").glob("2*.json"))  # dev evals, newest last
    now = model_inputs_fingerprint()
    if not runs:
        print("no eval results committed yet")
        return 0
    newest = runs[-1]
    stored = json.loads(newest.read_text()).get("summary", {}).get("model_inputs")
    if stored is None:
        print(f"::warning::{newest.name} has no model_inputs fingerprint (older run); "
              f"current is {now}. The next `make eval` result enforces it.")  # fmt: skip
        return 0
    if stored != now:
        print(
            "::error::The prompt, gate note or tools changed since the last eval "
            f"({newest.name}: {stored}, now {now}). Run `make eval` and commit the result."
        )
        return 1
    print(f"eval up to date: {newest.name} matches {now}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
