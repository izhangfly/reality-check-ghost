"""Markdown -> HTML for the docs pages. Raw HTML in the source is NOT rendered (html=False)."""
from __future__ import annotations

import re

from markdown_it import MarkdownIt

_md = MarkdownIt("commonmark", {"html": False, "typographer": False}).enable(["table", "strikethrough"])


def _slug(text: str, seen: dict[str, int]) -> str:
    s = re.sub(r"[^\w\s-]", "", text.lower(), flags=re.UNICODE).strip()
    s = re.sub(r"[\s_]+", "-", s) or "section"
    n = seen.get(s, 0)
    seen[s] = n + 1
    return s if n == 0 else f"{s}-{n}"


def render(markdown: str) -> tuple[str, list[tuple[int, str, str]]]:
    """Returns (html, toc) where toc is [(level, text, anchor)] for h1..h3."""
    tokens = _md.parse(markdown or "")
    toc: list[tuple[int, str, str]] = []
    seen: dict[str, int] = {}
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and i + 1 < len(tokens):
            text = tokens[i + 1].content
            anchor = _slug(text, seen)
            tok.attrSet("id", anchor)
            level = int(tok.tag[1])
            if level <= 3:
                toc.append((level, re.sub(r"[`*_]", "", text), anchor))
    html = _md.renderer.render(tokens, _md.options, {})
    html = html.replace("<table>", '<div class="tablewrap"><table>').replace("</table>", "</table></div>")
    return html, toc
