"""Views made for one purpose: scored tokens, distributions, runs over several seeds, and the training dashboard."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .charts import WIDTH, Plot, _range, heading, panels, percent, plain, shade
from .svg import Drawing, wrap
from .theme import text_width

# What a training run can show: (field, second field, panel title, format). A panel appears when the run recorded its field.
PANELS = (
    ("reward", "correct", "Reward", plain),
    ("silent", None, "Groups without signal", percent),
    ("format", None, "Format reward", plain),
    ("tokens", None, "Tokens per answer", plain),
    ("entropy", None, "Entropy in nats", plain),
    ("gradient", None, "Gradient norm", plain),
    ("ratio", None, "Mean policy ratio", plain),
    ("clipped", None, "Share outside the clip", percent),
    ("drift", None, "KL from start, estimate", plain),
    ("kl_loss", None, "KL term of the loss", plain),
)
SOURCES = {"ours": "Recorded by us", "upstream": "Published by the book's author, not our run"}


def token_scores(tokens: Sequence[str], values: Sequence[float], title: str, note: str = "", *, most: float | None = None,
                 fmt=plain, strong: str = "low", width: float = WIDTH) -> Drawing:
    """Tokens with a number under each one. The strongest color marks the lowest values (or the highest, ``strong="high"``)."""
    drawing = Drawing(width, 0, title, note)
    y, x, size = heading(drawing, note) + 6, 24.0, 13
    sizes = [abs(v) if strong == "low" else v for v in values]
    limit = most or max([*sizes, 1e-9])
    for token, value, magnitude in zip(tokens, values, sizes):
        step = shade(min(magnitude, limit), 0, limit)
        words = fmt(value)
        words = words if words.strip("-0.") else words.lstrip("-")                      # "-0.00" is just 0.00
        shown = token.replace(" ", "␣").replace("\n", "⏎")
        w = max(text_width(shown, size, True) + 14, text_width(words, 11) + 8)
        if x + w > width - 24:
            x, y = 24.0, y + 58
        drawing.rect(x, y, w, 28, fill=step)
        drawing.text(x + w / 2, y + 18.5, shown, size, mono=True, anchor="middle", color="on-strong" if step in ("r4", "r5") else "ink")
        drawing.text(x + w / 2, y + 43, words, 11, color="mute", anchor="middle")
        x += w + 4
    drawing.height = y + 62
    return drawing


def grid(values: Sequence[Sequence[float | None]], rows: Sequence[str], columns: Sequence[str], title: str, note: str = "", *,
         most: float | None = None, fmt=plain, mono: bool = True, x_label: str = "", y_label: str = "") -> Drawing:
    """Numbers in cells, darker when they are larger. ``None`` leaves a cell empty, such as a token that attention must not see.

    ``mono`` is for columns named after tokens: it shows their spaces. Other names are broken into lines where needed.
    """
    drawing = Drawing(WIDTH, 0, title, note)
    top, size = heading(drawing, note) + 8, 13
    limit = most or max([abs(v) for row in values for v in row if v is not None] + [1e-9])
    left = 24 + max(text_width(name, size) for name in rows) + 14
    width = min(84.0, (WIDTH - 24 - left) / len(columns))
    shown = [[name.replace(" ", "␣").replace("\n", "⏎")] if mono else wrap(name, width - 6, size) for name in columns]
    if y_label:
        drawing.text(24, top + 14, y_label, 11, color="mute")
    if x_label:
        drawing.text(left, top - 2, x_label, 11, color="mute")
        top += 14
    top += 16 * (max(map(len, shown)) - 1)
    for j, lines in enumerate(shown):
        for k, line in enumerate(reversed(lines)):
            drawing.text(left + (j + 0.5) * width, top + 14 - 16 * k, line, size, mono=mono, anchor="middle", squeeze=None if mono else width - 5)
    for i, (name, row) in enumerate(zip(rows, values)):
        y = top + 24 + i * 30
        drawing.text(left - 12, y + 19, name, size, anchor="end")
        for j, value in enumerate(row):
            if value is None:
                continue
            step = shade(min(abs(value), limit), 0, limit)
            drawing.rect(left + j * width + 1.5, y, width - 3, 27, fill=step)
            if width >= 34:
                drawing.text(left + (j + 0.5) * width, y + 18, fmt(value), 11.5, anchor="middle", color="on-strong" if step in ("r4", "r5") else "ink")
    drawing.height = top + 24 + len(rows) * 30 + 16
    return drawing


def timeline(schedules: Mapping[str, Sequence[Sequence[tuple[float, float]]]], title: str, note: str = "", *, x_label: str = "steps",
             fmt=plain) -> Drawing:
    """Places of a batch over time. Every bar is one answer from (begin, end), and a pale track is a place that waits."""
    drawing = Drawing(WIDTH, 0, title, note)
    y, left, right = heading(drawing, note) + 12, 24.0, WIDTH - 24.0
    ends = {name: max(end for place in places for _, end in place) for name, places in schedules.items()}
    scale = (right - left) / max(ends.values())
    for name, places in schedules.items():
        drawing.text(left, y + 14, f"{name}: {fmt(ends[name])} {x_label}", 13, bold=True)
        y += 24
        for place in places:
            drawing.rect(left, y, ends[name] * scale, 13, fill="r0")
            for begin, end in place:
                drawing.rect(left + begin * scale, y, max((end - begin) * scale - 1.5, 1), 13, fill="s1")
            y += 17
        y += 14
    drawing.height = y + 4
    return drawing


def distributions(rows: Mapping[str, Sequence[float]], names: Sequence[str], title: str, note: str = "", *, columns: int = 3,
                  kept: Mapping[str, Sequence[bool]] | None = None, top: float = 1.0, panel_height: float = 140) -> Drawing:
    """The same tokens under several distributions. ``kept`` grays out tokens that a filter removed."""
    legend = {"can be drawn": "s1", "removed": "axis"} if kept else None
    drawing, areas = panels(len(rows), title, note, columns=min(columns, len(rows)), panel_height=panel_height, legend=legend)
    for (name, values), area in zip(rows.items(), areas):
        plot = Plot(drawing, *area, (-0.6, len(names) - 0.4), (0, top), title=name, y_format=percent, x_names=dict(enumerate(names)))
        colors = ["s1" if kept is None or name not in kept or kept[name][i] else "axis" for i in range(len(names))]
        plot.columns(range(len(names)), values, colors, thickness=min(24, area[2] / len(names) * 0.62))
    return drawing


def over_seeds(seeds: Sequence[Mapping[str, Sequence[float | None]]], field: str) -> dict[str, list[float]]:
    """Mean, lowest and highest value over several runs at every recorded step."""
    result = {"step": [], "mean": [], "low": [], "high": []}
    for i, step in enumerate(seeds[0]["step"]):
        values = [run[field][i] for run in seeds if run[field][i] is not None]
        if values:
            for name, value in (("step", step), ("mean", sum(values) / len(values)), ("low", min(values)), ("high", max(values))):
                result[name].append(value)
    return result


def against_baseline(results: Mapping[str, Mapping], field: str, title: str, note: str = "", *, baseline: str = "baseline", fmt=plain,
                     columns: int = 3, y_range: tuple[float, float] | None = None, panel_height: float = 120,
                     reference: tuple[float, str] | None = None) -> Drawing:
    """One panel per variant with the same scales, and the baseline in gray in each of them. The band spans all seeds."""
    curves = {name: over_seeds(result["seeds"], field) for name, result in results.items()}
    others = [name for name in curves if name != baseline]
    everything = [v for curve in curves.values() for part in ("low", "high") for v in curve[part]] + ([reference[0]] if reference else [])
    legend = {"this variant": "s1", **({baseline: "axis"} if baseline in curves else {})}
    drawing, areas = panels(len(others), title, note, columns=columns, panel_height=panel_height, legend=legend)
    for name, area in zip(others, areas):
        plot = Plot(drawing, *area, (0, max(curves[name]["step"])), y_range or _range(everything, zero=True), title=name, y_format=fmt)
        if reference:
            plot.reference(*reference)
        if baseline in curves:
            plot.line(curves[baseline]["step"], curves[baseline]["mean"], "axis", end=False)
        plot.band(curves[name]["step"], curves[name]["low"], curves[name]["high"])
        plot.line(curves[name]["step"], curves[name]["mean"])
    return drawing


def dashboard(columns: Mapping[str, Sequence[float | None]], title: str, *, source: str, accuracy: Mapping[str, Sequence[float]] | None = None,
              vocab_size: int | None = None, note: str = "") -> Drawing:
    """Everything one training run recorded, side by side. No single curve can tell whether training works.

    ``source`` is "ours" or "upstream" and always appears, so nobody mistakes published numbers for our own.
    """
    shown = [panel for panel in PANELS if any(v is not None for v in columns.get(panel[0], ()))
             and (panel[0] != "kl_loss" or any(columns["kl_loss"]))]                     # a run without this term logs zeros
    drawing, areas = panels(len(shown) + (accuracy is not None), title, " ".join(p for p in (SOURCES[source] + ".", note) if p), columns=3,
                            panel_height=112)
    steps = columns["step"]
    span = 0, max([*steps, *(accuracy or {"step": [0]})["step"]])
    if accuracy is not None:
        plot = Plot(drawing, *areas.pop(0), span, (0, max(0.6, *accuracy["value"])), title="Held-out accuracy", y_format=percent)
        plot.line(accuracy["step"], accuracy["value"], "s2")
    for (field, second, name, fmt), area in zip(shown, areas):
        lines = [columns[f] for f in (field, second) if f and f in columns]
        known = [v for line in lines for v in line if v is not None and math.isfinite(v)]
        high = [math.log(vocab_size)] if field == "entropy" and vocab_size and max(known) > 0.5 * math.log(vocab_size) else []
        plot = Plot(drawing, *area, span, (0, 1) if fmt is percent else _range([*known, *high], zero=True), title=name, y_format=fmt)
        if high:
            plot.reference(high[0], "pure chance", above=False)
        for line, color in zip(lines, ("s1", "axis")):        # gray behind the reward: the share of right answers
            plot.line(steps, line, color)
    return drawing
