r"""Render a local preview of the SIPTA blog post.

Run from the project root. For a live preview that follows the draft while editing:

    uv run python docs/blog/isipta/make_preview.py --serve

Then open http://localhost:8765/preview.html. The page is rendered from ``index.md`` on
every request and reloads itself in the browser whenever the post or one of its images
is saved. Without ``--serve`` the script writes ``preview.html`` once and exits.

The page mirrors the article column of sipta.org: the text rules are copied from the
site's stylesheet, and shortcodes are replaced by the HTML that the site produces for them.
The site's header, navigation, and footer are left out. Math is passed through untouched
to MathJax with \( \) and \[ \] delimiters, as on the site.
"""

from __future__ import annotations

import argparse
from datetime import date as calendar_date
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import logging
from pathlib import Path
import re

from markdown_it import MarkdownIt

POST = Path(__file__).parent / "probly"
FONT_URL = (
    "https://fonts.googleapis.com/css2"
    "?family=Fira+Sans:ital,wght@0,400;0,700;1,400;1,700&family=Open+Sans:wght@700;800&display=swap"
)

# Text rules of sipta.org, copied from its stylesheet. The page grid is replaced by one centered column.
SIPTA_CSS = """
  *, *:before, *:after { box-sizing: border-box; }
  body { margin: 0; background-color: #f4f4f4; color: #454545; font-size: 16px;
         font-family: "Fira Sans", sans-serif; line-height: 1.6; }
  h1, h2, h3, h4, h5, h6 { line-height: 1.2; font-family: "Open Sans", sans-serif; }
  h1 { margin-block-start: .83em; margin-block-end: .415em; font-size: 1.5em; color: #191970; }
  h2 { margin-block-start: 1em; margin-block-end: .5em; font-size: 1.17em; color: #000; }
  h3 { margin-block-start: 1.33em; margin-block-end: .665em; font-size: 1em; color: #000; }
  main { display: block; max-width: 700px; min-height: 100vh; margin: 0 auto; overflow: auto;
         background-color: #fefefe; padding-left: 1em; padding-right: 1em; }
  main img { max-width: 100%; }
  img[src$="#center"] { display: block; margin: auto; }
  a { color: brown; } a:hover { color: #454545; }
  p { margin: 0 0 1em; }
  pre, code { font-family: monospace, monospace; font-size: 1em; }
  .author { overflow: auto; }
  .blog-author { margin: .5em 1em 1em 0; float: left; width: 30%; }
  .blog-float-right { margin: .5em 0 1em 1em; float: right; }
"""

# Not from sipta.org: how the preview marks an author photo that does not exist yet.
PREVIEW_CSS = """
  .missing-photo { aspect-ratio: 1; display: flex; align-items: center; justify-content: center; text-align: center;
                   border: 1px dashed #999; color: #999; font-size: 13px; line-height: 1.3; }
"""
logger = logging.getLogger(__name__)

# Added to served pages only: asks the server once per second whether anything changed.
RELOAD_SCRIPT = """<script>
(() => {
  let seen = null;
  setInterval(async () => {
    try {
      const version = await (await fetch("/__version", {cache: "no-store"})).text();
      if (seen !== null && version !== seen) location.reload();
      seen = version;
    } catch (error) { /* the server is not running */ }
  }, 1000);
})();
</script>"""


def figure(match: re.Match[str]) -> str:
    """Render a figure shortcode like Hugo does, with optional width and class."""
    options = dict(re.findall(r'(\w+)="(.*?)"', match.group(1)))
    css_class = f' class="{options["class"]}"' if "class" in options else ""
    width = f' width="{options["width"]}"' if "width" in options else ""
    caption = f"<figcaption><p>{options['caption']}</p></figcaption>" if options.get("caption") else ""
    # The image's modification time is appended so that the browser never shows a cached old version.
    name, _, fragment = options["src"].partition("#")
    version = int((POST / name).stat().st_mtime) if (POST / name).exists() else 0
    src = f"{name}?v={version}" + (f"#{fragment}" if fragment else "")
    return f'<figure{css_class}><img src="{src}" alt=""{width}>{caption}</figure>'


def front_matter_value(pattern: str, front: str) -> str:
    """Return the first group of a pattern in the front matter."""
    match = re.search(pattern, front, re.MULTILINE)
    if match is None:
        msg = f"front matter has no match for {pattern!r}"
        raise ValueError(msg)
    return match.group(1)


def author(match: re.Match[str]) -> str:
    """Render the opening blog-author shortcode like the site does: a div with a floated photo."""
    image = match.group(1)
    if (POST / image).is_file():
        photo = f'<img src="{image}" class="blog-author" alt="">'
    else:
        # Preview only: mark the slot of a photo that is not in the post folder yet.
        photo = f'<div class="blog-author missing-photo">photo missing:<br>{image}</div>'
    return f'<div class="author">{photo}\n\n'


def render() -> str:
    """Return the preview page for the current state of ``index.md``."""
    source = (POST / "index.md").read_text()
    _, front, body = source.split("---", 2)
    title = front_matter_value(r'title: "(.*)"', front)
    authors = ", ".join(re.findall(r"^  - (.*)$", front, re.MULTILINE))
    day = calendar_date.fromisoformat(front_matter_value(r"^date: (\S+)", front))
    posted = f"{day:%B} {day.day}, {day.year}"

    # Keep math away from the markdown parser, like Hugo's passthrough extension does.
    math: list[str] = []

    def stash(match: re.Match[str]) -> str:
        math.append(match.group(0))
        return f"@@MATH{len(math) - 1}@@"

    body = re.sub(r"\\\[.*?\\\]", stash, body, flags=re.DOTALL)
    body = re.sub(r"\\\(.*?\\\)", stash, body, flags=re.DOTALL)

    body = re.sub(r"\{\{< figure (.*?) >\}\}", figure, body)
    body = re.sub(r'\{\{< blog-author image="(.*?)" >\}\}', author, body)
    body = body.replace("{{< /blog-author >}}", "\n\n</div>")

    html = MarkdownIt("commonmark", {"html": True}).enable("table").render(body)
    html = re.sub(r"@@MATH(\d+)@@", lambda m: math[int(m.group(1))].replace("&", "&amp;").replace("<", "&lt;"), html)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link href="{FONT_URL}" rel="stylesheet">
<script>MathJax = {{tex: {{displayMath: [["\\\\[", "\\\\]"]], inlineMath: [["\\\\(", "\\\\)"]]}}}};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>{SIPTA_CSS}{PREVIEW_CSS}</style></head>
<body><main><h1>{title}</h1>
<p class="date">Posted on {posted} by {authors}<br>[ <a href="https://sipta.org/blog/">go back to blog</a> ]</p>
{html}</main></body></html>"""


def build() -> Path:
    """Write ``preview.html`` next to the post and return its path."""
    path = POST / "preview.html"
    path.write_text(render())
    return path


def source_version() -> str:
    """Newest modification time among the post and its images."""
    files = [POST / "index.md", *POST.glob("*.png"), *POST.glob("*.jpg")]
    return str(max(file.stat().st_mtime_ns for file in files))


class PreviewHandler(SimpleHTTPRequestHandler):
    """Serve the post folder, rendering the preview page fresh on every request."""

    def do_GET(self) -> None:  # name required by http.server
        """Answer the version check and the preview page, and serve files otherwise."""
        path = self.path.split("?")[0]
        if path == "/__version":
            self.send_text(source_version(), "text/plain")
        elif path in {"/", "/preview.html"}:
            try:
                page = render()
            except Exception as error:  # noqa: BLE001  # a half-saved draft must not stop the server
                page = (
                    f"<!doctype html><html><body><pre>The draft could not be rendered:\n{error!r}</pre></body></html>"
                )
            self.send_text(page.replace("</body>", RELOAD_SCRIPT + "</body>"), "text/html")
        else:
            super().do_GET()

    def send_text(self, text: str, content_type: str) -> None:
        """Send a text response that the browser must not cache."""
        data = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002  # signature of http.server
        """Keep the terminal quiet: the page asks for its version once per second."""


def serve(port: int) -> None:
    """Serve the live preview until interrupted."""
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(PreviewHandler, directory=str(POST)))
    logger.info("live preview at http://localhost:%d/preview.html (Ctrl+C to stop)", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render a local preview of the SIPTA blog post.")
    parser.add_argument("--serve", action="store_true", help="serve a live preview that follows the draft")
    parser.add_argument("--port", type=int, default=8765, help="port of the live preview (default: 8765)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.serve:
        serve(args.port)
    else:
        logger.info("wrote %s", build())
