r"""Render a local preview of the SIPTA blog post.

Run from the project root:

    uv run python docs/blog/isipta/make_preview.py

This only approximates the SIPTA site (Hugo, MathJax with \( \) and \[ \] delimiters,
Fira Sans): shortcodes are replaced by plain HTML and math is passed through untouched.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re

from markdown_it import MarkdownIt

POST = Path(__file__).parent / "probly"
FONT_URL = "https://fonts.googleapis.com/css2?family=Fira+Sans:ital,wght@0,400;0,700;1,400;1,700&display=swap"
source = (POST / "index.md").read_text()
_, front, body = source.split("---", 2)
title = re.search(r'title: "(.*)"', front).group(1)
authors = ", ".join(re.findall(r"^  - (.*)$", front, re.MULTILINE))
date = re.search(r"^date: (\S+)", front, re.MULTILINE).group(1)

# Keep math away from the markdown parser, like Hugo's passthrough extension does.
math: list[str] = []


def stash(match: re.Match[str]) -> str:
    """Replace a math span by a placeholder."""
    math.append(match.group(0))
    return f"@@MATH{len(math) - 1}@@"


body = re.sub(r"\\\[.*?\\\]", stash, body, flags=re.DOTALL)
body = re.sub(r"\\\(.*?\\\)", stash, body, flags=re.DOTALL)

body = re.sub(
    r'\{\{< figure src="(.*?)" caption="(.*?)" >\}\}',
    r'<figure><img src="\1" alt=""><figcaption><p>\2</p></figcaption></figure>',
    body,
)
body = re.sub(r'\{\{< blog-author image="(.*?)" >\}\}', '<h2>About the authors</h2><div class="author">', body)
body = body.replace("{{< /blog-author >}}", "</div>")

html = MarkdownIt("commonmark", {"html": True}).enable("table").render(body)
html = re.sub(r"@@MATH(\d+)@@", lambda m: math[int(m.group(1))].replace("&", "&amp;").replace("<", "&lt;"), html)

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link href="{FONT_URL}" rel="stylesheet">
<script>MathJax = {{tex: {{displayMath: [["\\\\[", "\\\\]"]], inlineMath: [["\\\\(", "\\\\)"]]}}}};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
<style>
  body {{ font-family: "Fira Sans", sans-serif; background: #fff; color: #222; line-height: 1.55; margin: 0; }}
  main {{ max-width: 760px; margin: 0 auto; padding: 24px 16px 64px; }}
  img {{ max-width: 100%; }} figure {{ margin: 1.5em 0; text-align: center; }}
  figcaption {{ font-size: 0.9em; color: #555; }} pre {{ background: #f4f4f4; padding: 12px; overflow-x: auto; }}
  code {{ font-size: 0.92em; }} table {{ border-collapse: collapse; font-size: 0.92em; }}
  th, td {{ border-bottom: 1px solid #ddd; padding: 4px 10px; }} .date {{ color: #555; }}
</style></head>
<body><main><h1>{title}</h1><p class="date">Posted on {date} by {authors}</p>
{html}</main></body></html>"""
(POST / "preview.html").write_text(page)
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger(__name__).info("wrote %s", POST / "preview.html")
