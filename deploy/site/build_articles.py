"""Render deploy/site/writing/*.md into standalone pages in the personal site's style.

    uv run --with markdown python deploy/site/build_articles.py

The .html files are committed next to their .md, so publishing needs no Python.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

HERE = Path(__file__).parent
SITE = "https://www.itaicohenai.com"

PAGE = (HERE / "article.tmpl").read_text()  # str.format template: {{ }} are literal braces

KICKERS = {
    "damage": "Mini-kit · computer vision · December 2026",
    "models": "Mini-kit · fine-tuning · December 2026",
}


def render(md_path: Path) -> str:
    text = md_path.read_text()
    title = re.search(r"^# (.+)$", text, re.M).group(1)
    lede_md = text.split("\n\n")[1]
    lede = html.escape(re.sub(r"[*`]", "", lede_md), quote=True)
    body = markdown.markdown(text, extensions=["tables"])
    body = body.replace("<table>", '<div class="table"><table>')
    body = body.replace("</table>", "</table></div>")
    return PAGE.format(
        title=html.escape(title),
        lede=lede,
        url=f"{SITE}/writing/{md_path.stem}.html",
        kicker=KICKERS.get(md_path.stem, ""),
        body=body,
    )


def main() -> None:
    for md_path in sorted((HERE / "writing").glob("*.md")):
        out = md_path.with_suffix(".html")
        out.write_text(render(md_path))
        print(f"wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
