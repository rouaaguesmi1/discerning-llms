"""Make the glossary, the reading list, the Anki cards and the data of the website from the knowledge base.

    python scripts/build_study_assets.py            write the four files
    python scripts/build_study_assets.py --check    only compare, and fail when a file is out of date

- ``docs/GLOSSARY.md``: every concept in alphabetical order, with formulas that GitHub draws
- ``docs/RESOURCES.md``: videos, articles, papers, code and data by chapter, from ``study/resources.json``
- ``study/flashcards.csv``: every question for Anki. Import it again after an update: the cards keep their IDs, so Anki changes the
  text and leaves your progress alone.
- ``site/kb.json``: concepts, questions, chapters, resources and the search index for the website

The texts live in ``study/content/``. Change them there, never in the generated files.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from study import kb, quiz, search                            # noqa: E402
from study.formulas import html_text, in_text, mathml         # noqa: E402


# --- Glossary ----------------------------------------------------------------------------------------------------------------------

def slug(heading: str) -> str:
    """The anchor that GitHub gives to a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def anchors() -> dict[str, str]:
    """The anchor of every concept in the glossary: from its term, or its ID where two terms give the same anchor."""
    slugs = {concept.id: slug(concept.term) for concept in kb.concepts()}
    taken = list(slugs.values())
    return {identity: anchor if taken.count(anchor) == 1 else identity for identity, anchor in slugs.items()}


def _entry(concept: kb.Concept, anchors: dict[str, str]) -> str:
    chapter = kb.CHAPTERS[concept.chapter]
    path, name = kb.code_link(concept.code) if concept.code else ("", "")
    own_anchor = "" if anchors[concept.id] == slug(concept.term) else f'<a id="{concept.id}"></a>\n\n'
    parts = [f"{own_anchor}### {concept.term}", f"**{concept.short}**", concept.explain]
    if concept.formula:
        parts.append(f"$$\n{concept.formula}\n$$")
    parts += [f"*Why it matters.* {concept.why}", f"*A common mistake.* {concept.myth}", f"*When it goes wrong.* {concept.fails}"]
    place = f"section {concept.section} of the book" if concept.origin == "book" else f"not in the book, it fits section {concept.section}"
    facts = [f"Also called {', '.join(concept.also)}." if concept.also else "", f"Where: {place}, [notebook {chapter.notebook.split('_')[0]}](../notebooks/{chapter.notebook}.ipynb)"
             + (f", code [`{name}`](../{path})." if path else ".")]
    related = ", ".join(f"[{kb.by_id()[other].term}](#{anchors[other]})" for other in concept.see)
    parts.append(" ".join(fact for fact in facts if fact) + (f" See also {related}." if related else ""))
    return "\n\n".join(part for part in parts if part.strip() and not part.endswith("* "))


def glossary() -> str:
    concepts = sorted(kb.concepts(), key=lambda c: (c.term.lower().lstrip("<"), c.id))
    places = anchors()
    letters: dict[str, list[kb.Concept]] = {}
    for concept in concepts:
        letters.setdefault(concept.term[0].upper(), []).append(concept)
    ours = sum(c.origin == "ours" for c in concepts)
    head = [
        "<!-- Made by scripts/build_study_assets.py from study/content/. Change the texts there. -->",
        "# Glossary",
        f"{len(concepts)} ideas in alphabetical order. The explanations are our own words. {len(concepts) - ours} ideas come from *Build a Reasoning Model (From Scratch)* by "
        f"Sebastian Raschka, with the section where you find them. {ours} go beyond the book and say so.",
        "You can also ask in the terminal: `python study/search.py \"why is the loss negative\"`.",
        "  ".join(f"[{letter}](#{letter.lower()})" for letter in letters),
        "## By chapter",
        "\n".join(f"- **{chapter.name}, {chapter.title}**: " + ", ".join(f"[{c.term}](#{places[c.id]})" for c in kb.concepts() if c.chapter == key)
                  for key, chapter in kb.CHAPTERS.items() if any(c.chapter == key for c in concepts)),
    ]
    body = [part for letter, group in letters.items() for part in (f"## {letter}", *(_entry(c, places) for c in group))]
    return "\n\n".join(head + body) + "\n"


# --- Anki --------------------------------------------------------------------------------------------------------------------------

def _anki(text: str) -> str:
    return in_text(text, lambda latex: rf"\({escape(latex, quote=False)}\)", code=lambda c: f"<code>{escape(c, quote=False)}</code>", words=lambda w: escape(w, quote=False))


def flashcards() -> str:
    out = io.StringIO()
    out.write("#separator:Comma\n#html:true\n#guid column:1\n#notetype:Basic\n#deck:Discerning LLMs\n#tags column:4\n")
    rows = csv.writer(out, lineterminator="\n", quoting=csv.QUOTE_ALL)
    for card in kb.cards():
        question, answer = _anki(card.question), _anki(card.answer)
        if card.steps:
            question += "<ul>" + "".join(f"<li>{_anki(step)}</li>" for step in quiz.shuffled_steps(card, 0)) + "</ul>"
            answer = "<ol>" + "".join(f"<li>{_anki(step)}</li>" for step in card.steps) + "</ol>" + answer
        concept = kb.by_id()[card.about[0]]
        answer += f"<br><br><small>{escape(concept.term)}, section {concept.section}</small>"
        rows.writerow([f"discerning-llms:{card.id}", question, answer, f"chapter::{card.chapter} kind::{card.kind} concept::{concept.id}"])
    return out.getvalue()


# --- Website -----------------------------------------------------------------------------------------------------------------------

def website() -> str:
    index = search.Index(search.concept_documents())
    data = {
        "about": "Made by scripts/build_study_assets.py from study/content/. Change the texts there.",
        "kinds": kb.KINDS,
        "quiz": {"version": quiz.VERSION, "days": quiz.DAYS},
        "search": {"k": search.K, "b": search.B, "bonus": search.NAME_BONUS, "aliasWeight": search.ALIAS_WEIGHT, "stop": sorted(search.STOP),
                   "aliases": search._aliases(), "average": index.average, "counts": index.counts, "lengths": index.lengths,
                   "spelling": {stem: [word for word, _ in sorted(words.items(), key=lambda item: (-item[1], item[0]))] for stem, words in sorted(index.surface.items())}},
        "chapters": [{"key": c.key, "name": c.name, "title": c.title, "pages": c.pages, "notebook": c.notebook, "summary": c.summary,
                      "sections": [[number, title, page] for number, (title, page) in c.sections.items()]} for c in kb.CHAPTERS.values()],
        "concepts": [_website_concept(c) for c in kb.concepts()],
        "cards": [{"id": card.id, "kind": card.kind, "chapter": card.chapter, "about": card.about, "q": html_text(card.question), "a": html_text(card.answer)}
                  | ({"check": card.check} if card.check else {}) | ({"steps": [html_text(s) for s in card.steps]} if card.steps else {}) for card in kb.cards()],
        "resources": json.loads((ROOT / "study" / "resources.json").read_text(encoding="utf-8"))["resources"],
    }
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"


def _website_concept(concept: kb.Concept) -> dict[str, object]:
    path, name = kb.code_link(concept.code) if concept.code else ("", "")
    fields: dict[str, object] = {"id": concept.id, "term": concept.term, "chapter": concept.chapter, "section": concept.section, "short": html_text(concept.short),
                                 "explain": html_text(concept.explain), "why": html_text(concept.why), "myth": html_text(concept.myth), "fails": html_text(concept.fails),
                                 "formula": mathml(concept.formula, block=True) if concept.formula else "", "also": concept.also, "see": concept.see,
                                 "code": [path, name] if path else "", "ours": concept.origin == "ours", "where": kb.notebook_section(concept.section)}
    return {key: value for key, value in fields.items() if value not in ("", (), False)}


# --- Reading list ------------------------------------------------------------------------------------------------------------------

GROUPS = {"Watch": ("video",), "Read": ("paper", "article", "page"), "Use": ("code", "docs"), "Download": ("data",)}
EVERYWHERE = ("book", "code", "companion", "playlist")         # material that belongs to the whole book


def resource_line(item: dict[str, object]) -> str:
    year = f", {item['year']}" if item["year"] else ""
    return f"- [{item['title']}]({item['url']}), {item['by']}{year}. {item['why']}"


def resource_groups(items: list[dict[str, object]]) -> list[str]:
    """Lists with the headings Watch, Read, Use and Download."""
    parts = []
    for title, kinds in GROUPS.items():
        if group := [item for item in items if item["kind"] in kinds]:
            parts += [f"**{title}**", "\n".join(map(resource_line, group))]
    return parts


def reading_list() -> str:
    """Every resource once in full, under the first chapter that uses it. Later chapters only name it."""
    data = json.loads((ROOT / "study" / "resources.json").read_text(encoding="utf-8"))
    whole = [item for item in data["resources"] if item["id"] in EVERYWHERE]
    others = [item for item in data["resources"] if item["id"] not in EVERYWHERE]
    parts = ["# Resources", "Videos, articles, papers, code and data, sorted by chapter. Each line says why it is on the list.",
             f"We opened every link on {data['checked']} and compared its title. The list lives in [study/resources.json](../study/resources.json). "
             "[scripts/build_study_assets.py](../scripts/build_study_assets.py) writes this page, so please change the list and not the page.",
             "## The whole book", "\n".join(map(resource_line, whole))]
    sections = {key: chapter.name for key, chapter in kb.CHAPTERS.items()} | {"study": "Learning itself"}
    for key, name in sections.items():
        first = [item for item in others if item["chapters"][0] == key]
        again = [item for item in others if key in item["chapters"][1:]]
        if not first and not again:
            continue
        parts.append(f"## {name}")
        if key == "study":
            parts.append("The studies behind the way this project asks you to learn. [STUDY_SYSTEM.md](STUDY_SYSTEM.md) explains how we use them.")
        parts += resource_groups(first)
        if again:
            parts.append("Also useful here: " + ", ".join(f"[{item['title']}]({item['url']})" for item in again) + ".")
    return "\n\n".join(parts) + "\n"


FILES = {"docs/GLOSSARY.md": glossary, "docs/RESOURCES.md": reading_list, "study/flashcards.csv": flashcards, "site/kb.json": website}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="only compare, and fail when a file is out of date")
    args = parser.parse_args()
    if problems := kb.problems():
        print("The knowledge base has mistakes:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    late = 0
    for name, make in FILES.items():
        path, text = ROOT / name, make()
        old = path.read_text(encoding="utf-8") if path.exists() else None
        if args.check:
            late += old != text
            print(f"{name}: {'up to date' if old == text else 'out of date, run scripts/build_study_assets.py'}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: {len(text.encode()) / 1024:,.0f} KB, {'unchanged' if old == text else 'written'}")
    return 1 if late else 0


if __name__ == "__main__":
    raise SystemExit(main())
