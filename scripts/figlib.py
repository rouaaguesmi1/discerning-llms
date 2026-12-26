"""What all figures of this project share: a list with descriptions and captions, and building blocks for diagrams.

A figure is a function that returns a ``Drawing``. The decorator puts it on the list:

    @figure("kv-cache", chapter="2", caption="Count the filled cells …")
    def kv_cache() -> Drawing:
        ...

The title and the description of the drawing are part of the file, so screen readers find them everywhere. The caption says what to
look at. Notebooks, documents and the website take all three from ``figures/figures.json``. ``make_figures.py`` writes the files.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.visualization import Drawing  # noqa: E402
from discerning_llms.visualization.charts import WIDTH, heading  # noqa: E402
from discerning_llms.visualization.svg import wrap  # noqa: E402, F401
from discerning_llms.visualization.theme import text_width  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
FOLDER = ROOT / "figures"
FIGURES: dict[str, "Figure"] = {}


class NotRecorded(Exception):
    """The figure needs a result that nobody has recorded yet."""


@dataclass(frozen=True)
class Figure:
    """One entry of the list."""

    key: str
    chapter: str
    caption: str
    draw: Callable[[], Drawing]
    data: tuple[str, ...] = field(default=())                 # files with the numbers it shows, relative to the repository


def figure(key: str, *, chapter: str, caption: str, data: Sequence[str] = ()) -> Callable:
    """Put a drawing function on the list. ``caption`` tells the reader what to look at."""
    def register(function: Callable[[], Drawing]) -> Callable[[], Drawing]:
        if key in FIGURES:
            raise ValueError(f"two figures are called {key}")
        FIGURES[key] = Figure(key, chapter, caption, function, tuple(data))
        return function
    return register


def recorded(name: str) -> dict:
    """A result file. Figures show recorded numbers or numbers that are calculated in the script, nothing else."""
    path = RESULTS / f"{name}.json"
    if not path.is_file():
        raise NotRecorded(f"experiments/results/{name}.json does not exist yet")
    return json.loads(path.read_text(encoding="utf-8"))


# -- building blocks -------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Box:
    """A place in a diagram that arrows can start from or lead to."""

    x: float
    y: float
    w: float
    h: float

    @property
    def left(self) -> tuple[float, float]:
        return self.x, self.y + self.h / 2

    @property
    def right(self) -> tuple[float, float]:
        return self.x + self.w, self.y + self.h / 2

    @property
    def top(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y

    @property
    def bottom(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h


def sheet(title: str, note: str, description: str, **options) -> tuple[Drawing, float]:
    """An empty drawing with title and note, and the first free line below them."""
    drawing = Drawing(WIDTH, 0, title, description)
    return drawing, heading(drawing, note, **options)


def card(drawing: Drawing, x: float, y: float, w: float, h: float, name: str, words: str = "", *, fill: str = "raise",
         stroke: str | None = "line", size: float = 13.5, small: float = 12, mono: bool = False) -> Box:
    """A box with a name, and optionally a few smaller words below it."""
    drawing.rect(x, y, w, h, fill=fill, stroke=stroke, width=1.2)
    y_text = drawing.paragraph(x + 11, y + 21, name, w - 20, size, leading=1.3, bold=True)
    if words:
        drawing.paragraph(x + 11, y_text + 1, words, w - 20, small, leading=1.4, color="mute", mono=mono)
    return Box(x, y, w, h)


def label(drawing: Drawing, x: float, y: float, words: str, size: float = 12, *, anchor: str = "middle", color: str = "mute", **style) -> None:
    """Small words next to an arrow, on a patch of background so that no line runs through them."""
    width = text_width(words, size)
    left = x - {"start": 0, "middle": width / 2, "end": width}[anchor]
    drawing.rect(left - 4, y - size * 0.95, width + 8, size * 1.35, fill="surface", radius=2)
    drawing.text(x, y, words, size, anchor=anchor, color=color, **style)


def arc(drawing: Drawing, x1: float, x2: float, y: float, height: float, *, color: str = "mute", width: float = 1.6) -> float:
    """A bow from (x1, y) to (x2, y) with a head at its end. A negative height goes below the line. Returns the y of its long side."""
    up, right = (1 if height > 0 else -1), (1 if x2 > x1 else -1)
    far, r, head = y - height, min(abs(height), abs(x2 - x1) / 2, 10), 7
    drawing.path(f"M{x1:.1f} {y:.1f}V{far + up * r:.1f}Q{x1:.1f} {far:.1f} {x1 + right * r:.1f} {far:.1f}H{x2 - right * r:.1f}Q{x2:.1f} {far:.1f} {x2:.1f} {far + up * r:.1f}V{y - up * head:.1f}",
                 stroke=color, width=width)
    drawing.path(f"M{x2:.1f} {y:.1f}l-3.6 {-up * head}h7.2Z", fill=color, stroke=None)
    return far
