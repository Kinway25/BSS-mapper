"""Collect matplotlib figures and console output into a self-contained HTML report."""

import base64
import html
import io
import json
import sys
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

# Instead of opening one window per plot, figures (and the console output printed
# between them) are collected into a single self-contained HTML file. The report
# is opened by plot_results / plot_clinical_results; helper plotting functions
# called outside a report fall back to plt.show().

_ACTIVE_REPORT = None

_REPORT_CSS = """
:root { --bg: #ffffff; --fg: #1f2328; --muted: #59636e; --card: #f6f8fa; --border: #d1d9e0; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --card: #151b23; --border: #3d444d; }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px; background: var(--bg); color: var(--fg);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; }
h1 { font-size: 1.5rem; margin: 0 0 4px; }
.meta { color: var(--muted); margin-bottom: 20px; }
.note { margin: 0 0 16px; }
.note a { color: inherit; }
nav ol { columns: 2; margin: 0 0 24px; padding-left: 20px; }
nav a { color: inherit; }
figure { margin: 0 0 24px; padding: 12px; background: var(--card); border: 1px solid var(--border);
         border-radius: 8px; text-align: center; }
figure img, figure svg { max-width: 100%; height: auto; }
figcaption { color: #59636e; margin-top: 6px; font-size: 0.9rem; }
pre { background: var(--card); border: 1px solid var(--border); border-radius: 8px;
      padding: 10px 12px; overflow-x: auto; font-size: 0.85rem; margin: 0 0 24px; }
details { margin-bottom: 24px; }
summary { cursor: pointer; color: var(--muted); }
"""

# Appended for reports that are always dark (e.g. to match BrainDeer screenshots).
_BLACK_CSS = """
:root { --bg: #000000; --fg: #e6edf3; --muted: #9198a1; --card: #151b23; --border: #3d444d; }
figure { background: none; border: none; padding: 0; }
"""


def _png_width(png: bytes) -> int:
    """Width in pixels from a PNG's IHDR chunk."""
    return int.from_bytes(png[16:20], "big")


class _HTMLReport:
    """Collects matplotlib figures and console text, and writes them as HTML."""

    def __init__(self, title, params=None, black_background=False, show_captions=True):
        self.title = title
        self.params = params
        self.black_background = black_background
        self.show_captions = show_captions
        # ("text", str), ("note", html),
        # ("figure", (caption, base64_png, show_caption, anchor, width_px)) or
        # ("svg", (caption, svg_markup, show_caption, anchor, None));
        # anchor None: fig<n>; width_px None: natural size
        self.blocks = []
        self.extra_html = []  # e.g. scripts used by SVG figures, added once each
        self._log = io.StringIO()

    def write(self, text):
        self._log.write(text)

    def flush(self):
        pass

    def _flush_log(self):
        text = self._log.getvalue()
        if text.strip():
            self.blocks.append(("text", text.rstrip()))
        self._log = io.StringIO()

    def add_html(self, snippet):
        """Add HTML (e.g. a script) once to the end of the report."""
        if snippet not in self.extra_html:
            self.extra_html.append(snippet)

    def add_note(self, markup):
        """Add a paragraph of (trusted) HTML at the current position, e.g. a link."""
        self._flush_log()
        self.blocks.append(("note", markup))

    def add_figure(self, fig, svg=False):
        """Add a figure as PNG, or as inline SVG (keeps links, e.g. Collection.set_urls)."""
        self._flush_log()
        buf = io.BytesIO()
        # at least 120 dpi; figures created with a higher dpi keep it
        dpi = max(120, fig.dpi)
        fig.savefig(buf, format="svg" if svg else "png", dpi=dpi, bbox_inches="tight")
        caption = next(
            (ax.get_title() for ax in fig.axes if ax.get_title().strip()),
            fig._suptitle.get_text() if fig._suptitle is not None else "",
        )
        n_figures = sum(kind == "figure" for kind, _ in self.blocks) + 1
        caption = caption.strip() or f"Figure {n_figures}"
        if svg:
            markup = buf.getvalue().decode("utf-8")
            markup = markup[markup.index("<svg") :]  # drop the XML prolog
            # SVG sizes are in pt, i.e. already physical
            self.blocks.append(("svg", (caption, markup, self.show_captions, None, None)))
            return
        self.blocks.append(
            (
                "figure",
                (
                    caption,
                    base64.b64encode(buf.getvalue()).decode("ascii"),
                    self.show_captions,
                    None,
                    # display at 96 px per inch, whatever the dpi (sharper if higher)
                    round(_png_width(buf.getvalue()) * 96 / dpi),
                ),
            )
        )

    def add_image(self, path, caption="", anchor=None):
        """Embed an existing PNG file (e.g. a BrainDeer screenshot).

        The caption only names it in the table of contents: screenshots carry
        their own title, so none is drawn below the image. ``anchor`` sets the
        figure's HTML id (default ``fig<n>``), e.g. for links to it.
        """
        self._flush_log()
        png = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        self.blocks.append(
            ("figure", (caption or Path(path).stem, png, False, anchor, None))
        )

    def save(self, path):
        self._flush_log()
        toc, body = [], []
        n_figures = 0
        for kind, content in self.blocks:
            if kind == "text":
                body.append(f"<pre>{html.escape(content)}</pre>")
            elif kind == "note":
                body.append(f"<p class='note'>{content}</p>")
            else:
                n_figures += 1
                caption, image, show_caption, anchor, width = content
                anchor = anchor or f"fig{n_figures}"
                toc.append(f'<li><a href="#{anchor}">{html.escape(caption)}</a></li>')
                if kind == "svg":
                    figure = f'<figure id="{anchor}" class="bss-links">{image}'
                else:
                    figure = (
                        f'<figure id="{anchor}"><img alt="{html.escape(caption)}" '
                        + (f'style="width: {width}px" ' if width else "")
                        + f'src="data:image/png;base64,{image}">'
                    )
                body.append(
                    figure
                    + (
                        f"<figcaption>{n_figures}. {html.escape(caption)}</figcaption>"
                        if show_caption
                        else ""
                    )
                    + "</figure>"
                )
        params_block = ""
        if self.params is not None:
            params_json = json.dumps(self.params, indent=2, default=str)
            params_block = (
                "<details><summary>Parameters</summary>"
                f"<pre>{html.escape(params_json)}</pre></details>"
            )
        css = _REPORT_CSS + (_BLACK_CSS if self.black_background else "")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        document = (
            "<!doctype html>\n<html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{html.escape(self.title)}</title><style>{css}</style>"
            f"</head><body><main><h1>{html.escape(self.title)}</h1>"
            f"<div class='meta'>Generated {timestamp} · {n_figures} figures</div>"
            f"{params_block}<nav><ol>{''.join(toc)}</ol></nav>{''.join(body)}"
            f"</main>{''.join(self.extra_html)}</body></html>\n"
        )
        Path(path).write_text(document, encoding="utf-8")


class _Tee:
    """Writes to the console and to the active report."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextmanager
def html_report(path, title, params=None, black_background=False, show_captions=True):
    """
    Collect all figures shown inside the ``with`` block into an HTML file at ``path``.

    ``black_background`` forces a black page (regardless of the browser's color
    scheme); ``show_captions=False`` omits the caption below each figure (the
    figures are still listed by title in the table of contents).
    """
    global _ACTIVE_REPORT
    report = _HTMLReport(title, params, black_background, show_captions)
    previous, _ACTIVE_REPORT = _ACTIVE_REPORT, report
    try:
        with redirect_stdout(_Tee(sys.stdout, report)):
            yield report
    finally:
        _ACTIVE_REPORT = previous
        plt.close("all")
        report.save(path)
        print(f"Plot report saved to {Path(path).resolve()}")


def active_report():
    """The report collecting figures, or None outside ``html_report``."""
    return _ACTIVE_REPORT


def show(svg=False):
    """Add open figures to the active HTML report (or show them if there is none).

    ``svg=True`` embeds them as inline SVG instead of PNG (keeps links).
    """
    if _ACTIVE_REPORT is None:
        plt.show()
        return
    for number in plt.get_fignums():
        fig = plt.figure(number)
        _ACTIVE_REPORT.add_figure(fig, svg=svg)
        plt.close(fig)
