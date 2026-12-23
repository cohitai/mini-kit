"""Turn-by-turn view of scenario cases: which check failed, tools, citations, answer.

    uv run --extra rag python scripts/eval_turns.py sc-late-arrival-000 sc-canceled
An argument without the -NNN suffix runs the first customer of that scenario.
"""

from __future__ import annotations

import sys

from run_eval import load_cases, run_case

CHECKS = ("tool_ok", "grounded", "escalate_ok", "cite_ok", "date_ok", "mentions_ok")


def main() -> None:
    cases = {c["id"]: c for c in load_cases()}
    for arg in sys.argv[1:]:
        cid = arg if arg in cases else f"{arg}-000"
        if cid not in cases:
            print(f"{arg}: no such case (run `make cases`?)")
            continue
        out = run_case(cases[cid])
        for n, t in enumerate(out.get("turns", [out]), 1):
            bad = [k for k in CHECKS if t.get(k) is False]
            mark = "ok " if t["resolved"] else "BAD"
            print(f"{cid} T{n} {mark} {bad} tools={t['tools_used']} cites={t['citations']}")
            if bad:
                print("    " + t["answer"][:300].replace("\n", " "))
        print()


if __name__ == "__main__":
    main()
