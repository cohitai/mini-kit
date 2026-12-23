"""Digest for the admin page on a server: the eval history (evals/results/ is not shipped) and
which commit is being deployed. deploy/azure/push.sh runs it before copying data/demo/.

    uv run python scripts/eval_summaries.py      -> data/demo/evals.json, data/demo/version.json
"""

import json
import subprocess
from datetime import UTC, datetime

from app.admin import ROOT, eval_history
from app.demo import DEMO_DIR


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    hist = eval_history(ROOT / "evals" / "results")
    (DEMO_DIR / "evals.json").write_text(json.dumps(hist, indent=1) + "\n")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    version = {
        "commit": git("rev-parse", "--short", "HEAD") + ("+changes" if dirty else ""),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "subject": git("log", "-1", "--format=%s")[:120],
        "deployed_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (DEMO_DIR / "version.json").write_text(json.dumps(version, indent=1) + "\n")
    print(
        f"evals.json: {len(hist['agent'])} agent evals, {len(hist['damage'])} damage runs; "
        f"version {version['commit']}"
    )


if __name__ == "__main__":
    main()
