"""Drawing with SVG: text that is measured before it is placed, boxes, arrows, and nothing else to install.

A ``Drawing`` shows itself in a notebook and can be saved as a file. It follows the reader's light or dark theme and carries a
title and a description for screen readers.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from html import escape
from pathlib import Path

from .theme import css, text_width

Point = tuple[float, float]


def number(value: float) -> str:
    """Coordinates with one decimal are precise enough and keep files small."""
    return f"{value:.1f}".rstrip("0").rstrip(".") if value else "0"


def visible(token: str) -> str:
    """Show the spaces and line breaks that a token contains."""
    return token.replace(" ", "␣").replace("\n", "⏎")


def wrap(words: str, width: float, size: float, mono: bool = False) -> list[str]:
    """Break text into lines of at most ``width`` pixels. A line break in the text stays."""
    lines = []
    for part in words.split("\n"):
        line = ""
        for word in part.split(" "):
            longer = f"{line} {word}" if line else word
            if line and text_width(longer, size, mono) > width:
                lines.append(line)
                longer = word
            line = longer
        lines.append(line)
    return lines


class Drawing:
    """A picture in pixels, with the origin at the top left. Colors are names from ``theme``."""

    def __init__(self, width: float, height: float, title: str, description: str = "") -> None:
        self.width, self.height, self.title, self.description = width, height, title, description
        self.parts: list[str] = []
        self.colors: set[str] = {"fi-surface"}

    # -- basic shapes ------------------------------------------------------------------------------------------------------
    def _paint(self, fill: str | None, stroke: str | None = None, width: float = 1.0, dash: str = "") -> str:
        classes = [f"fi-{fill}" if fill else "none"] + ([f"st-{stroke}"] if stroke else [])
        self.colors.update(name for name in classes if name != "none")
        lines = (f' stroke-width="{number(width)}"' + (f' stroke-dasharray="{dash}"' if dash else "")) if stroke else ""
        return f'class="{" ".join(classes)}"{lines}'

    def text(self, x: float, y: float, words: str, size: float = 14, *, color: str = "ink", bold: bool = False, mono: bool = False,
             anchor: str = "start", squeeze: float | None = None) -> float:
        """One line of text with its baseline at ``y``. Returns its width. ``squeeze`` limits the width by shrinking the letters."""
        width = text_width(words, size, mono)
        if squeeze is not None and width > squeeze:
            size, width = size * squeeze / width, squeeze
        self.colors.add(f"fi-{color}")
        classes = " ".join([f"fi-{color}", *(["bold"] if bold else []), *(["mono"] if mono else [])])
        fitted = f' textLength="{number(width)}" lengthAdjust="spacingAndGlyphs"' if len(words) > 1 else ""
        where = "" if anchor == "start" else f' text-anchor="{anchor}"'
        self.parts.append(f'<text x="{number(x)}" y="{number(y)}" class="{classes}" font-size="{number(size)}"{where}{fitted}>'
                          f"{escape(words, quote=False)}</text>")
        return width

    def paragraph(self, x: float, y: float, words: str, width: float, size: float = 14, *, leading: float = 1.45, anchor: str = "start",
                  **style) -> float:
        """Text in lines of at most ``width`` pixels. Returns the baseline for whatever comes next."""
        for line in wrap(words, width, size, style.get("mono", False)):
            self.text(x, y, line, size, anchor=anchor, **style)
            y += size * leading
        return y

    def rect(self, x: float, y: float, w: float, h: float, *, fill: str | None = "raise", stroke: str | None = None, width: float = 1.0,
             radius: float = 3) -> None:
        self.parts.append(f'<rect x="{number(x)}" y="{number(y)}" width="{number(max(0, w))}" height="{number(max(0, h))}" '
                          f'rx="{number(radius)}" {self._paint(fill, stroke, width)}/>')

    def circle(self, x: float, y: float, r: float, *, fill: str | None = "s1", stroke: str | None = "surface", width: float = 2) -> None:
        self.parts.append(f'<circle cx="{number(x)}" cy="{number(y)}" r="{number(r)}" {self._paint(fill, stroke, width)}/>')

    def path(self, data: str, *, fill: str | None = None, stroke: str | None = "ink", width: float = 1.5, dash: str = "",
             opacity: float = 1) -> None:
        see_through = f' opacity="{opacity:g}"' if opacity < 1 else ""
        self.parts.append(f'<path d="{data}" {self._paint(fill, stroke, width, dash)}{see_through} stroke-linejoin="round" '
                          'stroke-linecap="round"/>')

    def line(self, points: Sequence[Point], *, color: str = "mute", width: float = 1.5, dash: str = "") -> None:
        self.path("M" + "L".join(f"{number(x)} {number(y)}" for x, y in points), stroke=color, width=width, dash=dash)

    # -- things made of shapes ---------------------------------------------------------------------------------------------
    def arrow(self, *points: Point, color: str = "mute", width: float = 1.5, dash: str = "", head: float = 7) -> None:
        """A line through the points with a head at the end. It stops at the last point exactly."""
        (x0, y0), (x1, y1) = points[-2:]
        angle = math.atan2(y1 - y0, x1 - x0)
        base = x1 - head * math.cos(angle), y1 - head * math.sin(angle)
        self.line([*points[:-1], base], color=color, width=width, dash=dash)
        side = head * 0.5
        corners = [(x1, y1), (base[0] - side * math.sin(angle), base[1] + side * math.cos(angle)),
                   (base[0] + side * math.sin(angle), base[1] - side * math.cos(angle))]
        self.path("M" + "L".join(f"{number(x)} {number(y)}" for x, y in corners) + "Z", fill=color, stroke=None)

    def verdict(self, x: float, y: float, right: bool, size: float = 14) -> None:
        """A tick or a cross in a circle, centered at (x, y). The sign carries the meaning, the color only helps."""
        name, s = ("right" if right else "wrong"), size / 14
        self.circle(x, y, 7 * s, fill=f"t-{name}", stroke=name, width=1.2 * s)
        shape = ([(-3, 0.3), (-0.9, 2.6), (3.2, -2.4)],) if right else ([(-2.5, -2.5), (2.5, 2.5)], [(2.5, -2.5), (-2.5, 2.5)])
        for stroke in shape:
            self.line([(x + dx * s, y + dy * s) for dx, dy in stroke], color=name, width=1.7 * s)

    def label_box(self, x: float, y: float, w: float, h: float, words: str, size: float = 14, *, fill: str = "raise",
                  stroke: str | None = "line", color: str = "ink", bold: bool = False, mono: bool = False, radius: float = 3) -> None:
        """A box with text in its middle, broken into lines where needed."""
        self.rect(x, y, w, h, fill=fill, stroke=stroke, radius=radius)
        lines = wrap(words, w - 12, size, mono)
        top = y + h / 2 - (len(lines) - 1) * size * 0.65 + size * 0.35
        for i, line in enumerate(lines):
            self.text(x + w / 2, top + i * size * 1.3, line, size, color=color, bold=bold, mono=mono, anchor="middle", squeeze=w - 8)

    def tokens(self, x: float, y: float, words: Sequence[str], *, size: float = 13, height: float = 28, gap: float = 3,
               fills: Sequence[str] | str = "raise", strokes: Sequence[str | None] | str | None = "line", pad: float = 7,
               colors: Sequence[str] | str = "ink", limit: float | None = None) -> list[tuple[float, float, float]]:
        """A row of tokens in boxes, which continues on the next line at ``limit``. Returns (x, y, width) of each box."""
        places, left = [], x
        pick = lambda value, i: value if value is None or isinstance(value, str) else value[i]                  # noqa: E731
        for i, word in enumerate(words):
            shown = visible(word)
            w = text_width(shown, size, True) + 2 * pad
            if limit is not None and x + w > limit and x > left:
                x, y = left, y + height + 10
            self.rect(x, y, w, height, fill=pick(fills, i), stroke=pick(strokes, i))
            self.text(x + w / 2, y + height / 2 + size * 0.35, shown, size, mono=True, anchor="middle", color=pick(colors, i))
            places.append((x, y, w))
            x += w + gap
        return places

    # -- output ------------------------------------------------------------------------------------------------------------
    def svg(self, style: bool = True) -> str:
        """The finished picture. ``style=False`` leaves out the colors, for pages that define the same names themselves."""
        described = f"<desc>{escape(self.description, quote=False)}</desc>" if self.description else ""
        rules = f"<style>{css(self.colors)}</style>" if style else ""
        w, h = number(self.width), number(self.height)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" class="dl" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
                f"<title>{escape(self.title, quote=False)}</title>{described}{rules}"
                f'<rect width="{w}" height="{h}" rx="6" class="fi-surface"/>{"".join(self.parts)}</svg>')

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg() + "\n", encoding="utf-8", newline="\n")
        return path

    def _repr_svg_(self) -> str:
        return self.svg()

    def __repr__(self) -> str:
        return f"<Drawing: {self.title}>"
