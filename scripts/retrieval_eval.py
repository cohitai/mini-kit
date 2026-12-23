"""Retrieval eval: does the right help-center article come back for a customer question?

Questions live in evals/retrieval/questions.jsonl ({"question", "relevant": [article ids]}).
Chunks are ranked, then collapsed to articles (an article ranks by its best chunk), and scored
with recall@1, recall@5 and MRR@10. They are a test set: never train the reranker on them.

Methods:
  bm25         lexical baseline, no model needed
  dense        EMBED_MODEL, in memory (same exact cosine ranking pgvector does without an index)
  dense-instr  dense with the bge query instruction (EMBED_QUERY_INSTRUCTION=true)
  pgvector     the app's search_help_center over the indexed DB (needs `make index`)
  rerank       dense top-20 reranked by a cross-encoder (--rerank-model)

Writes evals/results/retrieval-<timestamp>.json (commit it) unless --no-write.
Usage: uv run --extra rag python scripts/retrieval_eval.py [--methods bm25,dense] [--no-write]
"""

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.kb import Chunk, load_chunks

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "evals" / "retrieval" / "questions.jsonl"
DEPTH = 20  # chunks retrieved per question before collapsing to articles

Ranker = Callable[[str], list[str]]  # question -> article ids, best first


def load_questions(path: Path = QUESTIONS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def to_articles(chunk_article_ids: list[str]) -> list[str]:
    """Collapse a ranked chunk list to a ranked article list (first occurrence wins)."""
    return list(dict.fromkeys(chunk_article_ids))


def first_hit(ranked: list[str], relevant: list[str]) -> int | None:
    """1-based rank of the first relevant article, or None."""
    return next((i + 1 for i, a in enumerate(ranked) if a in relevant), None)


def metrics(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {
        "n": n,
        "recall@1": round(sum(r == 1 for r in ranks) / n, 4),
        "recall@5": round(sum(r is not None and r <= 5 for r in ranks) / n, 4),
        "mrr@10": round(sum(1 / r for r in ranks if r is not None and r <= 10) / n, 4),
    }


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25_ranker(chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> Ranker:
    docs = [_tokens(c.text) for c in chunks]
    avg = sum(map(len, docs)) / len(docs)
    df = Counter(t for d in docs for t in set(d))
    idf = {t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    tfs = [Counter(d) for d in docs]

    def rank(q: str) -> list[str]:
        terms = [t for t in _tokens(q) if t in idf]
        scores = [
            sum(
                idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg)) for t in terms
            )
            for d, tf in zip(docs, tfs, strict=True)
        ]
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:DEPTH]
        return to_articles([chunks[i].article_id for i in order])

    return rank


def dense_ranker(chunks: list[Chunk], instruction: bool) -> Ranker:
    import numpy as np

    from app.tools.rag import embed, embed_query

    mat = np.array(embed([c.text for c in chunks]))

    def rank(q: str) -> list[str]:
        scores = mat @ np.array(embed_query(q, instruction=instruction))
        order = np.argsort(-scores)[:DEPTH]
        return to_articles([chunks[i].article_id for i in order])

    return rank


def pgvector_ranker() -> Ranker:
    from app.tools.rag import search_help_center

    def rank(q: str) -> list[str]:
        rows = search_help_center(q, k=DEPTH)["results"]
        return to_articles([r["article_id"] for r in rows])

    return rank


def rerank_ranker(chunks: list[Chunk], model: str, instruction: bool) -> Ranker:
    import numpy as np
    from sentence_transformers import CrossEncoder

    from app.tools.rag import embed, embed_query

    mat = np.array(embed([c.text for c in chunks]))
    ce = CrossEncoder(model)

    def rank(q: str) -> list[str]:
        cand = np.argsort(-(mat @ np.array(embed_query(q, instruction=instruction))))[:DEPTH]
        scores = ce.predict([(q, chunks[i].text) for i in cand])
        order = [cand[i] for i in np.argsort(-scores)]
        return to_articles([chunks[i].article_id for i in order])

    return rank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="bm25,dense,dense-instr")
    ap.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    from app.config import get_settings

    s = get_settings()
    chunks = load_chunks()
    questions = load_questions()
    builders: dict[str, Callable[[], Ranker]] = {
        "bm25": lambda: bm25_ranker(chunks),
        "dense": lambda: dense_ranker(chunks, instruction=False),
        "dense-instr": lambda: dense_ranker(chunks, instruction=True),
        "pgvector": pgvector_ranker,
        "rerank": lambda: rerank_ranker(chunks, args.rerank_model, s.embed_query_instruction),
    }

    summary: dict[str, Any] = {}
    misses: dict[str, list[dict[str, Any]]] = {}
    for name in args.methods.split(","):
        rank = builders[name]()
        ranks, missed = [], []
        for q in questions:
            ranked = rank(q["question"])
            r = first_hit(ranked, q["relevant"])
            ranks.append(r)
            if r != 1:
                missed.append({"id": q["id"], "rank": r, "top3": ranked[:3], **q})
        summary[name] = metrics(ranks)
        misses[name] = missed
        print(f"{name:12s} {summary[name]}")

    if not args.no_write:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = ROOT / "evals" / "results" / f"retrieval-{stamp}.json"
        meta = {
            "embed_model": s.embed_model,
            "rerank_model": args.rerank_model if "rerank" in summary else None,
            "articles": len({c.article_id for c in chunks}),
            "chunks": len(chunks),
        }
        out.write_text(
            json.dumps({"meta": meta, "summary": summary, "misses": misses}, indent=2) + "\n"
        )
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
