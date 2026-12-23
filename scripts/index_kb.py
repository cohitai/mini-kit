"""Embed help-center articles (kb/articles/*.md) into pgvector.

Each article has front matter with `id` and `title`; the body is split on `## ` headings
(see app/kb.py). Re-running replaces the table.
Usage: uv run --extra rag python scripts/index_kb.py
"""

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from app.config import get_settings
from app.kb import load_chunks
from app.tools.rag import embed


def main() -> None:
    s = get_settings()
    chunks = load_chunks()
    vecs = embed([c.text for c in chunks])

    with psycopg.connect(s.dsn(readonly=False)) as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        cur.execute("DROP TABLE IF EXISTS kb_chunks")
        cur.execute(
            sql.SQL(
                "CREATE TABLE kb_chunks (article_id text, title text, chunk_idx int, "
                "content text, embedding vector({}), PRIMARY KEY (article_id, chunk_idx))"
            ).format(sql.Literal(s.embed_dim))
        )
        with cur.copy("COPY kb_chunks FROM STDIN") as copy:
            for c, vec in zip(chunks, vecs, strict=True):
                copy.write_row((c.article_id, c.title, c.idx, c.content, str(vec)))
        cur.execute(
            sql.SQL("GRANT SELECT ON kb_chunks TO {}").format(sql.Identifier(s.pg_readonly_user))
        )
    n_articles = len({c.article_id for c in chunks})
    print(f"indexed {n_articles} articles, {len(chunks)} chunks")


if __name__ == "__main__":
    main()
