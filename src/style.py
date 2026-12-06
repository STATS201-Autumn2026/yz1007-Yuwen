"""Colours and fonts shared by the method map, the figures and the poster.

The palette and type follow the STATS 201 A0 poster master (Nunito, dark slate text,
DKU blue and green). Nunito is an open font (SIL Open Font License 1.1); static
weights are fetched once from a pinned Fontsource release and cached in assets/fonts/,
which git ignores. If the download fails, DejaVu Sans is used instead.
"""
from pathlib import Path
import urllib.request

from matplotlib import font_manager as fm

INK = "#183447"        # body and title text
MUTED = "#395361"      # secondary text
BLUE = "#003A81"       # section headings, top bar
GREEN = "#006F3F"      # alternate headings, arrows
RULE = "#AAC3BB"       # horizontal rules
PANEL = "#ECF4F2"      # figure panel and node fill
STROKE = "#628381"     # node outline
RED = "#B03A2E"        # reference lines (true planted bias)

FONT_URL = "https://cdn.jsdelivr.net/fontsource/fonts/nunito@5.2.5/latin-{w}-normal.ttf"
WEIGHTS = {"regular": 400, "bold": 700, "black": 800}


def fonts(root):
    """Return {'regular', 'bold', 'black'} -> FontProperties, downloading Nunito if needed."""
    folder = Path(root) / "assets" / "fonts"
    folder.mkdir(parents=True, exist_ok=True)
    props = {}
    for name, w in WEIGHTS.items():
        path = folder / f"Nunito-{w}.ttf"
        if not path.exists():
            try:
                urllib.request.urlretrieve(FONT_URL.format(w=w), path)
            except Exception as exc:  # offline: fall back to the matplotlib default
                print(f"Nunito {w} unavailable ({exc}); using DejaVu Sans.")
                props[name] = fm.FontProperties(family="DejaVu Sans",
                                                weight="bold" if w >= 700 else "normal")
                continue
        fm.fontManager.addfont(str(path))
        props[name] = fm.FontProperties(fname=str(path))
    return props
