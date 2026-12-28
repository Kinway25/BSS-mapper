"""Clickable data points: show a recording's BrainDeer screenshot from a plot.

``bss_mapper.braindeer.screenshot_recording_fields`` writes one screenshot per
recording to ``braindeer_recording_fields_<name>/``, together with

* ``recordings_<name>.csv``: the recordings (one row per frame), and
* ``index.json``: which screenshot (``"figure"``) belongs to which frame.

The screenshots are embedded in the HTML report (:mod:`bss_mapper.report`) anyway.
This module matches the points of a plot to these embedded screenshots and turns
the plot into an SVG in which each point links to its screenshot's figure in the
same report. A click on a point shows the screenshot in an overlay (Esc or a click
on the overlay closes it); without JavaScript, the link jumps to the figure.
The report stays self-contained, so this works in any browser on any system.

Recordings are matched by ``ID``, ``Hemi`` and the contact coordinates
(``C1_*``, ``C2_*``), as these define the recording field (``channel`` labels
like "02" do not survive a round trip through CSV as numbers).
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

_COORDS = ["C1_X", "C1_Y", "C1_Z", "C2_X", "C2_Y", "C2_Z"]
_DECIMALS = 3  # coordinates are matched to 1 µm

# Added once to a report with clickable points (see add_screenshot_links).
LIGHTBOX_HTML = """
<style>
.bss-links svg a use { pointer-events: all; cursor: pointer; }
.bss-links svg a:hover use { stroke: #ffffff; stroke-width: 1.5px; }
#bss-lightbox { display: none; position: fixed; inset: 0; z-index: 10;
  background: rgba(0, 0, 0, 0.9); padding: 16px; cursor: zoom-out;
  flex-direction: column; align-items: center; justify-content: center; }
#bss-lightbox.open { display: flex; }
#bss-lightbox img { max-width: 100%; max-height: calc(100% - 40px); object-fit: contain; }
#bss-lightbox div { color: #e6edf3; margin-top: 8px; font-size: 0.9rem; }
</style>
<div id="bss-lightbox" role="dialog" aria-modal="true">
  <img alt=""><div></div>
</div>
<script>
(function () {
  const XLINK = "http://www.w3.org/1999/xlink";
  const box = document.getElementById("bss-lightbox");
  const img = box.querySelector("img");
  const caption = box.querySelector("div");
  function close() { box.classList.remove("open"); img.removeAttribute("src"); }
  document.querySelectorAll(".bss-links svg a").forEach(function (link) {
    const href = link.getAttributeNS(XLINK, "href") || link.getAttribute("href");
    const figure = document.getElementById(href.slice(1));  // "#<anchor>"
    const shot = figure && figure.querySelector("img");
    if (!shot) return;
    link.removeAttribute("target");  // matplotlib adds target="_blank"
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = shot.alt;
    link.prepend(title);
    link.addEventListener("click", function (event) {
      event.preventDefault();
      img.src = shot.src;
      caption.textContent = shot.alt;
      box.classList.add("open");
    });
  });
  box.addEventListener("click", close);
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") close();
  });
})();
</script>
"""


def _match_keys(table: pd.DataFrame) -> list[tuple]:
    coords = table[_COORDS].to_numpy(float).round(_DECIMALS) + 0.0  # no -0.0
    return [
        (str(lead_id), str(hemi).lower(), *map(float, row))
        for lead_id, hemi, row in zip(table["ID"], table["Hemi"], coords)
    ]


def load_screenshot_index(screenshot_dirs: Sequence[str | Path]) -> dict[tuple, Path]:
    """Map recording keys (ID, Hemi, coordinates) to their screenshot files.

    Earlier folders take precedence. Folders without ``index.json`` or the
    ``recordings_*.csv`` table (e.g. an interrupted BrainDeer run) are skipped.
    """
    index: dict[tuple, Path] = {}
    for folder in map(Path, screenshot_dirs):
        index_file = folder / "index.json"
        tables = sorted(folder.glob("recordings_*.csv"))
        if not index_file.is_file() or len(tables) != 1:
            print(
                f"Screenshot links: skipping {folder} (no index.json or recordings table).",
                file=sys.stderr,
            )
            continue
        recordings = pd.read_csv(tables[0], dtype={"ID": str, "channel": str})
        frames = json.loads(index_file.read_text()).get("frames", [])
        keys = _match_keys(recordings)
        for entry in frames:
            screenshot = folder / entry["figure"]
            if entry.get("ok", True) and screenshot.is_file():
                index.setdefault(keys[entry["frame"]], screenshot)
    return index


def match_screenshots(
    recordings: pd.DataFrame, screenshot_dirs: Sequence[str | Path]
) -> list[Path | None]:
    """The screenshot of each recording (row order kept), None if there is none."""
    if not set(_COORDS + ["ID", "Hemi"]).issubset(recordings.columns):
        return [None] * len(recordings)
    index = load_screenshot_index(screenshot_dirs)
    return [index.get(key) for key in _match_keys(recordings)]


def image_anchor(k: int) -> str:
    """HTML id of the ``k``-th embedded image of a report (see ``image_links``)."""
    return f"braindeer-{k + 1}"


def image_links(
    recordings: pd.DataFrame, images: Sequence[tuple[str | Path, str]]
) -> list[str | None] | None:
    """Link each recording to its screenshot among the report's ``images``.

    ``images`` are the ``(png_path, caption)`` pairs embedded in the report; the
    ``k``-th gets the HTML id ``image_anchor(k)``. Recording-field screenshots
    are recognized via the ``index.json`` of their folder. Returns ``"#<id>"``
    per recording (None without a screenshot), or None if no recording has one.
    """
    anchor_of = {
        Path(path).resolve(): image_anchor(k)
        for k, (path, _) in enumerate(images)
        if Path(path).is_file()
    }
    folders = sorted({path.parent for path in anchor_of if (path.parent / "index.json").is_file()})
    if not folders:
        return None
    screenshots = match_screenshots(recordings, folders)
    links = [
        f"#{anchor_of[path.resolve()]}" if path is not None and path.resolve() in anchor_of else None
        for path in screenshots
    ]
    found = sum(link is not None for link in links)
    if not found:
        return None
    return links


def add_screenshot_links(ax, x, y, urls: Sequence[str | None], size: float = 60) -> None:
    """Overlay invisible, clickable markers at (x, y) linking to ``urls`` (e.g. ``image_links``).

    The links only exist in SVG output (see :func:`bss_mapper.report.show` with
    ``svg=True``); in PNG output the overlay is invisible.
    """
    overlay = ax.scatter(
        np.asarray(x, float), np.asarray(y, float), s=size, alpha=0, zorder=10, label="_links"
    )
    overlay.set_urls(list(urls))
