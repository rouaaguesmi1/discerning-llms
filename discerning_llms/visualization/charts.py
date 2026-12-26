"""Charts for measured numbers. One vertical scale per chart, at most three data colors, and uncertainty where there is any.

``readings`` is the form used for results: every accuracy is a reading on a graduated scale, with its 95% interval, so that a
difference smaller than the uncertainty also looks small.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .svg import Drawing, number, visible
from .theme import RAMP, SERIES, text_width

WIDTH = 720.0
Format = Callable[[float], str]


def percent(value: float) -> str:
    return f"{value:.0%}" if abs(value * 100 - round(value * 100)) < 0.05 else f"{value:.1%}"


def plain(value: float) -> str:
    """Short and exact enough to read: 1,200 or 0.25 or 2e-05."""
    if value == 0 or 0.001 <= abs(value) < 1e9:
        return f"{value:,.0f}" if abs(value - round(value)) < 1e-9 or abs(value) >= 1000 else f"{value:.3g}"
    return f"{value:.1e}".replace("e+0", "e").replace("e-0", "e-").replace(".0e", "e")


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round numbers between ``low`` and ``high``, about ``count`` of them."""
    if high <= low:
        return [low]
    rough = (high - low) / count
    unit = 10.0 ** math.floor(math.log10(rough))
    step = min((m * unit for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - rough))
    first = math.ceil(low / step - 1e-9)
    return [round(i * step, 12) for i in range(first, math.floor(high / step + 1e-9) + 1)]


@dataclass(frozen=True)
class Scale:
    """Turns a value into a position in pixels."""

    low: float
    high: float
    begin: float
    end: float
    log: bool = False

    def __call__(self, value: float) -> float:
        low, high, value = (math.log(v) for v in (self.low, self.high, value)) if self.log else (self.low, self.high, value)
        return self.begin + (self.end - self.begin) * ((value - low) / (high - low) if high != low else 0.5)


class Plot:
    """An area with two scales, a quiet grid and labelled axes. The methods add marks to it."""

    def __init__(self, drawing: Drawing, x: float, y: float, w: float, h: float, x_range: tuple[float, float],
                 y_range: tuple[float, float], *, x_label: str = "", y_label: str = "", title: str = "", x_format: Format = plain,
                 y_format: Format = plain, x_ticks: Sequence[float] | None = None, y_ticks: Sequence[float] | None = None,
                 x_log: bool = False, x_names: Mapping[float, str] | None = None) -> None:
        self.drawing, self.area = drawing, (x, y, w, h)
        self.x = Scale(*x_range, x, x + w, x_log)
        self.y = Scale(*y_range, y + h, y)
        for tick in nice_ticks(*y_range, count=max(2, round(h / 50))) if y_ticks is None else y_ticks:
            level = self.y(tick)
            drawing.line([(x, level), (x + w, level)], color="axis" if tick == 0 else "grid", width=1)
            drawing.text(x - 7, level + 4, y_format(tick), 12, color="mute", anchor="end")
        if 0 not in (y_ticks or [0]) or y_range[0] > 0:
            drawing.line([(x, y + h), (x + w, y + h)], color="axis", width=1)
        names = x_names or {}
        for tick in (names or (nice_ticks(*x_range, count=max(2, round(w / 90))) if x_ticks is None else x_ticks)):
            drawing.text(self.x(tick), y + h + 17, names.get(tick) or x_format(tick), 12, color="mute", anchor="middle")
        if title:
            drawing.text(x, y - 10, title, 13, bold=True, squeeze=w)
        if y_label:
            drawing.text(x, y - (28 if title else 10), y_label, 12, color="mute")
        if x_label:
            drawing.text(x + w, y + h + 35, x_label, 12, color="mute", anchor="end")

    def _points(self, xs: Sequence[float], ys: Sequence[float | None]) -> list[tuple[float, float]]:
        return [(self.x(a), self.y(b)) for a, b in zip(xs, ys) if b is not None and math.isfinite(b)]

    def line(self, xs: Sequence[float], ys: Sequence[float | None], color: str = "s1", *, width: float = 2, end: bool = True) -> None:
        points = self._points(xs, ys)
        if len(points) > 1:
            self.drawing.line(points, color=color, width=width)
        if end and points:
            self.drawing.circle(*points[-1], 4, fill=color)

    def band(self, xs: Sequence[float], low: Sequence[float], high: Sequence[float], color: str = "s1") -> None:
        """The area between two lines, as a light wash: an interval or a spread."""
        upper, lower = self._points(xs, high), self._points(xs, low)
        outline = "M" + "L".join(f"{number(a)} {number(b)}" for a, b in upper + lower[::-1]) + "Z"
        self.drawing.path(outline, fill=color, stroke=None, opacity=0.14)

    def dots(self, xs: Sequence[float], ys: Sequence[float | None], color: str = "s1", r: float = 4.5) -> None:
        for point in self._points(xs, ys):
            self.drawing.circle(*point, r, fill=color)

    def columns(self, xs: Sequence[float], ys: Sequence[float], color: str | Sequence[str] = "s1", *, thickness: float = 24,
                values: Format | None = None) -> None:
        """Bars that grow from zero, up or down, with a rounded end where the value is."""
        zero = self.y(max(0.0, self.y.low))
        for i, (a, b) in enumerate(zip(xs, ys)):
            center, tip, fill = self.x(a), self.y(b), color if isinstance(color, str) else color[i]
            r = min(4.0, abs(tip - zero), thickness / 2) * (1 if tip < zero else -1)
            left, right = number(center - thickness / 2), number(center + thickness / 2)
            inner_left, inner_right = number(center - thickness / 2 + abs(r)), number(center + thickness / 2 - abs(r))
            self.drawing.path(f"M{left} {number(zero)}V{number(tip + r)}Q{left} {number(tip)} {inner_left} {number(tip)}H{inner_right}"
                              f"Q{right} {number(tip)} {right} {number(tip + r)}V{number(zero)}Z", fill=fill, stroke=None)
            if values is not None:
                self.drawing.text(center, tip - 6 if b >= 0 else tip + 15, values(b), 12, anchor="middle")

    def reference(self, value: float, name: str, *, vertical: bool = False, above: bool = True, left: bool = False) -> None:
        """A dashed line for something to compare with: a limit, chance level, the book's number. ``left`` moves the name to the start."""
        x, y, w, h = self.area
        if vertical:
            at = self.x(value)
            self.drawing.line([(at, y), (at, y + h)], color="mute", dash="6 4")
            self.drawing.text(at + 5, y + 12, name, 12, color="mute")
        else:
            at = self.y(value)
            self.drawing.line([(x, at), (x + w, at)], color="mute", dash="6 4")
            self.drawing.text(x + 4 if left else x + w, at - 5 if above else at + 14, name, 12, color="mute", anchor="start" if left else "end")


def heading(drawing: Drawing, note: str, legend: Mapping[str, str] | None = None, *, marks: Mapping[str, str] | None = None) -> float:
    """Title, one sentence on what to look at, and a legend. Returns the first free y below.

    ``legend`` maps names to colors and shows short lines. ``marks`` maps names to sources and shows the marks of ``readings``.
    """
    drawing.text(24, 32, drawing.title, 16, bold=True, squeeze=drawing.width - 48)
    y = drawing.paragraph(24, 53, note, drawing.width - 48, 13, color="mute") if note else 50.0
    if legend or marks:
        x = 24.0
        for name, look in (legend or marks).items():
            wide = 22 + text_width(name, 13)
            if x > 24 and x + wide > drawing.width - 24:
                x, y = 24.0, y + 20
            if marks:
                source_mark(drawing, look, x + 7, y)
            else:
                drawing.line([(x, y), (x + 16, y)], color=look, width=3)
            drawing.text(x + 22, y + 4.5, name, 13)
            x += wide + 24
        y += 20
    return y


def _range(values: Sequence[float], zero: bool) -> tuple[float, float]:
    low, high = min(values), max(values)
    if zero:
        low, high = min(0.0, low), max(0.0, high)
    space = (high - low or abs(high) or 1.0) * 0.06
    return low if zero and low == 0 else low - space, high + space


def line_chart(series: Mapping[str, tuple[Sequence[float], Sequence[float | None]]], title: str, note: str = "", *, x_label: str = "",
               y_label: str = "", bands: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
               reference: tuple[float, str] | None = None, y_range: tuple[float, float] | None = None, zero: bool = True,
               x_format: Format = plain, y_format: Format = plain, x_ticks: Sequence[float] | None = None, x_log: bool = False,
               highlight: str | None = None, height: float = 230, width: float = WIDTH, description: str = "") -> Drawing:
    """Lines over one x axis. With ``highlight``, one line is the subject and any number of others are gray context."""
    if highlight is None and len(series) > len(SERIES):
        raise ValueError("more than three lines need small multiples, or one highlight and gray context")
    colors = {name: (("s2" if name == highlight else "axis") if highlight else SERIES[i]) for i, name in enumerate(series)}
    everything = [v for _, ys in series.values() for v in ys if v is not None and math.isfinite(v)]
    everything += [v for pair in (bands or {}).values() for part in pair for v in part]
    everything += [reference[0]] if reference else []
    span = [x for xs, _ in series.values() for x in xs]
    drawing = Drawing(width, 0, title, description or note)
    shown = {} if len(series) == 1 else {highlight: "s2", "the others": "axis"} if highlight else colors
    top = heading(drawing, note, shown) + (26 if y_label else 10)
    plot = Plot(drawing, 74, top, width - 74 - 30, height, (min(span), max(span)), y_range or _range(everything, zero), x_label=x_label,
                y_label=y_label, x_format=x_format, y_format=y_format, x_ticks=x_ticks, x_log=x_log)
    for name, (low, high) in (bands or {}).items():
        plot.band(series[name][0], low, high, colors[name])
    if reference:
        plot.reference(*reference)
    for name, (xs, ys) in sorted(series.items(), key=lambda item: item[0] == highlight):
        plot.line(xs, ys, colors[name], width=2 if highlight in (None, name) else 1.5, end=highlight in (None, name))
    drawing.height = top + height + (50 if x_label else 34)
    return drawing


@dataclass(frozen=True)
class Reading:
    """One measured value. ``source`` decides the mark: our own run, the book, or the book's published code or models."""

    label: str
    value: float
    low: float | None = None
    high: float | None = None
    source: str = "ours"
    detail: str = ""


MARKS = {"ours": ("s2", "our run, with its 95% interval"), "book": ("ink", "the book's number"),
         "upstream": ("s1", "published by the book's author elsewhere")}


def source_mark(drawing: Drawing, source: str, x: float, y: float) -> None:
    """The mark of one source. The book's number is a pointer, like a set value on an instrument, so both stay visible."""
    color = MARKS[source][0]
    if source != "book":
        drawing.circle(x, y, 5, fill=color)
        return
    drawing.line([(x, y - 9), (x, y + 10)], color=color, width=1.4)
    drawing.path(f"M{number(x - 4.5)} {number(y - 12)}h9l-4.5 7Z", fill=color, stroke=None)


def readings(rows: Sequence[Reading], title: str, note: str = "", *, domain: tuple[float, float] | None = None, unit: Format = percent,
             width: float = WIDTH, name_width: float = 250, description: str = "", ticks: Sequence[float] | None = None) -> Drawing:
    """Results as readings on one graduated scale. Rows with the same label share a line, so book and run are easy to compare."""
    names = list(dict.fromkeys(row.label for row in rows))
    drawing = Drawing(width, 0, title, description or note)
    sources = {MARKS[source][1]: source for source in MARKS if any(row.source == source for row in rows)}
    top = heading(drawing, note, marks=sources if len(sources) > 1 else None) + 22
    values = [v for row in rows for v in (row.value, row.low, row.high) if v is not None]
    low, high = domain or _range(values, zero=True)
    left, right, pitch = name_width + 24, width - 64, 34
    scale, bottom = Scale(low, high, left, right), top + len(names) * pitch
    major = list(ticks) if ticks is not None else nice_ticks(low, high, 6)
    drawing.line([(left, top), (right, top)], color="axis", width=1)                      # the ruler with its graduation
    if len(major) > 1:
        step = (major[1] - major[0]) / 5
        for i in range(math.ceil((low - major[0]) / step - 1e-9), math.floor((high - major[0]) / step + 1e-9) + 1):
            at = scale(major[0] + i * step)
            drawing.line([(at, top), (at, top - (9 if i % 5 == 0 else 5))], color="axis", width=1)
    for tick in major:
        drawing.line([(scale(tick), top), (scale(tick), bottom)], color="grid", width=1)
        drawing.text(scale(tick), top - 14, unit(tick), 12, color="mute", anchor="middle")
    for i, name in enumerate(names):
        y = top + (i + 0.5) * pitch
        drawing.text(24, y + 5, name, 13.5, squeeze=name_width - 14)
        same = sorted((row for row in rows if row.label == name), key=lambda row: row.source == "book")      # pointer on top
        for row in same:
            if row.low is not None and row.high is not None:
                a, b, color = scale(max(low, row.low)), scale(min(high, row.high)), MARKS[row.source][0]
                drawing.line([(a, y), (b, y)], color=color, width=2)
                for end in (a, b):
                    drawing.line([(end, y - 5), (end, y + 5)], color=color, width=2)
            source_mark(drawing, row.source, scale(row.value), y)
        last = max(same, key=lambda row: row.source == "ours")
        ends = max(scale(v) for row in same for v in (row.value, row.high) if v is not None and v <= high)
        drawing.text(ends + 11, y + 4.5, last.detail or unit(last.value), 13)
    drawing.height = bottom + 16
    return drawing


def bars(labels: Sequence[str], values: Sequence[float], title: str, note: str = "", *, unit: Format = plain, highlight: int | None = None,
         width: float = WIDTH, name_width: float = 210, mono: bool = False, top_value: float | None = None,
         description: str = "") -> Drawing:
    """Horizontal bars with their value at the end. One color, because length already shows the size."""
    drawing = Drawing(width, 0, title, description or note)
    y, left = heading(drawing, note) + 6, name_width + 24
    limit = top_value or max([*values, 1e-12])
    room = width - left - 34 - max(text_width(unit(v), 13) for v in values)
    for i, (label, value) in enumerate(zip(labels, values)):
        long, r = max(1.0, room * value / limit), 4.0
        r = min(r, long)
        drawing.text(left - 10, y + 13, visible(label) if mono else label, 13, anchor="end", mono=mono, squeeze=name_width - 8)
        drawing.path(f"M{number(left)} {number(y)}h{number(long - r)}q{number(r)} 0 {number(r)} {number(r)}v{number(18 - 2 * r)}q0 "
                     f"{number(r)} {number(-r)} {number(r)}h{number(r - long)}Z", fill="axis" if highlight not in (None, i) else "s1",
                     stroke=None)
        drawing.text(left + long + 8, y + 13.5, unit(value), 13)
        y += 27
    drawing.height = y + 12
    return drawing


def panels(count: int, title: str, note: str = "", *, columns: int = 3, panel_height: float = 150, width: float = WIDTH,
           legend: Mapping[str, str] | None = None, description: str = "", gap: tuple[float, float] = (58, 66),
           ) -> tuple[Drawing, list[tuple[float, float, float, float]]]:
    """A drawing with ``count`` equal areas for small multiples. Pass each area to ``Plot``."""
    drawing = Drawing(width, 0, title, description or note)
    top = heading(drawing, note, legend) + 34
    w = (width - 24 - 34 - columns * gap[0] + 16) / columns
    areas = [(34 + 24 + (i % columns) * (w + gap[0]), top + (i // columns) * (panel_height + gap[1]), w, panel_height) for i in range(count)]
    drawing.height = top + math.ceil(count / columns) * (panel_height + gap[1]) - 14
    return drawing, areas


def shade(value: float, low: float = 0.0, high: float = 1.0) -> str:
    """The step of the one-color ramp for a value: pale is small, strong is large."""
    share = (value - low) / (high - low) if high > low else 0.0
    return RAMP[min(len(RAMP) - 1, max(0, int(share * len(RAMP))))]
