"""Help-center articles on disk (kb/articles/*.md): front matter + sections split on `## `."""

import re
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "kb" / "articles"
CITATION = re.compile(r"\[kb:([a-z0-9-]+)\]")


@dataclass(frozen=True)
class Chunk:
    article_id: str
    title: str
    idx: int
    content: str

    @property
    def text(self) -> str:
        """What gets embedded: the title gives every section its article's context."""
        return f"{self.title}\n{self.content}"


def parse(path: Path) -> tuple[dict[str, str], list[str]]:
    _, front, body = path.read_text().split("---", 2)
    meta = dict(line.split(":", 1) for line in front.strip().splitlines())
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    sections = [c.strip() for c in ("\n" + body).split("\n## ") if c.strip()]
    return meta, sections


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        meta, sections = parse(path)
        chunks += [Chunk(meta["id"], meta["title"], i, s) for i, s in enumerate(sections)]
    return chunks
