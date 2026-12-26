"""Tables that read well in a notebook and in a terminal."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from html import escape

from .charts import plain


def shown(value) -> str:
    """One cell as text. True and False become signs, numbers become short."""
    if isinstance(value, bool):
        return "✓" if value else "✗"
    if isinstance(value, float):
        return plain(value)
    return "" if value is None else str(value)


class Table:
    """Rows of values. ``mono`` names columns with code or model output, ``formats`` holds functions for single columns."""

    def __init__(self, columns: Sequence[str], rows: Iterable[Sequence], *, title: str = "", note: str = "", mono: Sequence[str] = (),
                 formats: Mapping[str, object] | None = None, widest: int = 60) -> None:
        formats = formats or {}
        self.columns, self.title, self.note, self.mono, self.widest = tuple(columns), title, note, set(mono), widest
        self.values = [tuple(row) for row in rows]
        self.rows = [[formats[name](value) if name in formats and value is not None else shown(value)
                      for name, value in zip(self.columns, row)] for row in self.values]
        self.right = {i for i in range(len(self.columns))
                      if self.values and all(isinstance(row[i], (int, float)) and not isinstance(row[i], bool) or row[i] is None
                                             for row in self.values)}

    def _repr_html_(self) -> str:
        side = lambda i: "right" if i in self.right else "left"                                                # noqa: E731

        def cell(i: int, text: str) -> str:
            text = escape(text, quote=False).replace("\n", "<br>")
            inner = f"<code>{text}</code>" if self.columns[i] in self.mono and text else text
            return f'<td style="text-align:{side(i)};vertical-align:top;max-width:34em">{inner}</td>'

        head = "".join(f'<th style="text-align:{side(i)}">{escape(name)}</th>' for i, name in enumerate(self.columns))
        body = "".join("<tr>" + "".join(cell(i, text) for i, text in enumerate(row)) + "</tr>" for row in self.rows)
        title = f"<p><strong>{escape(self.title)}</strong></p>" if self.title else ""
        note = f"<p>{escape(self.note)}</p>" if self.note else ""
        return f"{title}<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{note}"

    def __repr__(self) -> str:
        cut = lambda text: (t if len(t := text.replace("\n", "⏎")) <= self.widest else t[:self.widest - 1] + "…")    # noqa: E731
        rows = [list(self.columns)] + [[cut(text) for text in row] for row in self.rows]
        widths = [max(len(row[i]) for row in rows) for i in range(len(self.columns))]
        lines = ["  ".join(text.rjust(w) if i in self.right else text.ljust(w) for i, (text, w) in enumerate(zip(row, widths))).rstrip()
                 for row in rows]
        return "\n".join(([self.title] if self.title else []) + [lines[0], "  ".join("-" * w for w in widths), *lines[1:]]
                         + ([self.note] if self.note else []))
