"""Help-center search over pgvector. Embeddings need the `rag` extra (Day 2)."""

from functools import lru_cache
from typing import Any

from app.config import get_settings
from app.db import fetch_all

# The query instruction the bge-*-v1.5 embedders were trained with.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_SEARCH = """
SELECT article_id, title, chunk_idx, content, 1 - (embedding <=> %(q)s::vector) AS score
FROM kb_chunks
ORDER BY embedding <=> %(q)s::vector
LIMIT %(k)s
"""


@lru_cache
def _embedder() -> Any:
    from sentence_transformers import SentenceTransformer  # optional dependency

    return SentenceTransformer(get_settings().embed_model)


def embed(texts: list[str]) -> list[list[float]]:
    vecs = _embedder().encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vecs]


def embed_query(query: str, instruction: bool | None = None) -> list[float]:
    if instruction is None:
        instruction = get_settings().embed_query_instruction
    return embed([(QUERY_INSTRUCTION if instruction else "") + query])[0]


def search_help_center(query: str, k: int | None = None) -> dict[str, Any]:
    k = k or get_settings().rag_top_k
    vec = embed_query(query)
    rows = fetch_all(_SEARCH, {"q": str(vec), "k": k})
    return {
        "results": [
            {
                "article_id": r["article_id"],
                "title": r["title"],
                "content": r["content"],
                "score": round(float(r["score"]), 4),
            }
            for r in rows
        ]
    }
