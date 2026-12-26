"""Look at verifier decisions one by one.

A score says how often the grader was satisfied. Only the single decisions show whether it was right. For every answer this
view shows the raw response, the extracted answer, its normalized form, the reference, the decision and the reason.
"""
from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .normalization import steps
from .verifiers import GRADERS, Verdict, verify


@dataclass(frozen=True)
class Inspection:
    """One response with the verdicts of both graders."""

    name: str
    response: str
    verdicts: dict[str, Verdict]

    @property
    def disagree(self) -> bool:
        return len({verdict.correct for verdict in self.verdicts.values()}) > 1


def inspect(name: str, response: str, reference: str, fallback: str = "number_then_full") -> Inspection:
    """Grade one response with every grader."""
    return Inspection(name, response, {g: verify(response, reference, grader=g, fallback=fallback) for g in GRADERS})


def as_text(item: Inspection, *, width: int = 100) -> str:
    """The six stages of one decision, for a terminal or a notebook."""
    raw = " ".join(item.response.split())
    raw = raw if len(raw) <= width else raw[:width // 2 - 2] + " … " + raw[-width // 2 + 2:]
    book, careful = item.verdicts["book"], item.verdicts["careful"]
    lines = [f"── {item.name} " + "─" * max(0, 60 - len(item.name)),
             f"1 raw response   {raw!r}",
             f"2 extracted      {book.extracted!r} (from: {book.how})",
             f"3 normalized     book {book.normalized!r} · careful {careful.normalized!r}",
             f"4 reference      {book.reference!r} (book reads {book.reference_normalized!r})"]
    if changed := steps(book.extracted):
        lines.insert(3, "                 rules: " + " → ".join(name for name, _ in changed))
    for name, verdict in item.verdicts.items():
        lines.append(f"5 {name:<14} {'correct' if verdict.correct else 'wrong':<8} 6 reason: {verdict.reason}"
                     + ("   (undecided)" if verdict.undecided else ""))
    return "\n".join(lines)


_STYLE = """
:root{color-scheme:light dark;--ink:light-dark(#1d2521,#e6ebe8);--soft:light-dark(#5a655f,#9fb0a7);
--paper:light-dark(#fbfaf6,#141917);--line:light-dark(#d9d6cc,#313a36);--good:light-dark(#1c6b43,#74cf9f);
--bad:light-dark(#a3341f,#f0957f);--open:light-dark(#7a5a00,#e2c063)}
*{box-sizing:border-box}body{margin:0;padding:2rem clamp(1rem,4vw,3rem);background:var(--paper);color:var(--ink);
font:16px/1.5 system-ui,sans-serif}h1{font-size:1.5rem;margin:0 0 .25rem}p{color:var(--soft);max-width:70ch;margin:.25rem 0 1rem}
code,pre{font:.86rem/1.45 ui-monospace,Consolas,monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:.5rem 0}
article{border-top:1px solid var(--line);padding:1rem 0}h2{font-size:1rem;margin:0 0 .5rem}
dl{display:grid;grid-template-columns:9rem 1fr;gap:.2rem 1rem;margin:0}dt{color:var(--soft)}dd{margin:0;overflow-wrap:anywhere}
.good{color:var(--good)}.bad{color:var(--bad)}.open{color:var(--open)}label{margin-right:1rem}
@media(max-width:36rem){dl{grid-template-columns:1fr}dt{margin-top:.4rem}}
"""
_SCRIPT = """
const box=document.getElementById('filters'),all=[...document.querySelectorAll('article')],count=document.getElementById('count');
function update(){const kind=new FormData(box).get('kind');let n=0;
for(const a of all){a.hidden=!(kind==='all'||a.classList.contains(kind));n+=!a.hidden}count.textContent=n+' of '+all.length+' answers'}
box.addEventListener('change',update);update();
"""


def as_page(items: Sequence[Inspection], title: str = "Verifier inspection") -> str:
    """A self-contained page with filters for wrong, undecided and disputed decisions."""
    articles = []
    for item in items:
        book = item.verdicts["book"]
        kinds = ["correct" if book.correct else "wrong"] + ["disputed"] * item.disagree \
            + ["undecided"] * any(v.undecided for v in item.verdicts.values())
        rows = [("Extracted", f"<code>{html.escape(book.extracted[:300]) or '(nothing)'}</code> from: {book.how}"),
                ("Normalized", f"<code>{html.escape(book.normalized[:300])}</code>"),
                ("Reference", f"<code>{html.escape(book.reference)}</code>")]
        for name, verdict in item.verdicts.items():
            look = "good" if verdict.correct else "open" if verdict.undecided else "bad"
            word = "correct" if verdict.correct else "undecided, counted as wrong" if verdict.undecided else "wrong"
            rows.append((f"Grader: {name}", f"<strong class={look}>{word}</strong> · {html.escape(verdict.reason)}"))
        body = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in rows)
        articles.append(f"<article class='{' '.join(kinds)}'><h2>{html.escape(item.name)}</h2><dl>{body}</dl>"
                        f"<details><summary>Raw response</summary><pre>{html.escape(item.response)}</pre></details></article>")
    filters = "".join(f"<label><input type=radio name=kind value={value}{' checked' * (value == 'all')}> {label}</label>"
                      for value, label in (("all", "All"), ("wrong", "Wrong"), ("undecided", "Undecided"),
                                           ("disputed", "Graders disagree")))
    return (f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{_STYLE}</style><h1>{html.escape(title)}</h1>"
            f"<p>Every decision of the verifier, from the raw response to the reason. The filters follow the book's grader.</p>"
            f"<form id=filters>{filters}<span id=count role=status></span></form>{''.join(articles)}<script>{_SCRIPT}</script></html>")


def write_page(items: Iterable[Inspection], path: Path, title: str = "Verifier inspection") -> Path:
    """Save the page. It quotes full responses, so keep it with the run and out of Git."""
    path.write_text(as_page(list(items), title), encoding="utf-8", newline="\n")
    return path
