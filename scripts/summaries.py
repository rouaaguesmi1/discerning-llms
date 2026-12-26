"""Check the chapter summaries and all other documents, and fill in what comes from elsewhere in the project.

    python scripts/summaries.py            check everything and change nothing
    python scripts/summaries.py --fill     fill in, write the list of all summaries, then check

The texts are written by hand. Five things have their home in another file. They are filled in, so that they cannot go stale:

- ``[top-p](concept:top-p)`` becomes a link to the glossary (``study/content/``)
- ``![top-p](../../figures/top-p.svg)`` gets the description and the caption of the figure (``figures/figures.json``)
- the list between ``<!-- resources: 4 -->`` and ``<!-- /resources -->`` (``study/resources.json``)
- the table between ``<!-- pipeline -->`` and ``<!-- /pipeline -->`` (``study/pipeline.json``)
- ``docs/summaries/README.md``, the list of all summaries, with the first sentence of each

Tables with results have their own tool, ``scripts/report_results.py``.

The check reads every summary like a careful reader: all sections of the book in their order, all links, all formulas. In the other
documents it follows the links and reads the formulas.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from build_study_assets import anchors, resource_groups, resource_line, slug        # noqa: E402
from study import kb                                          # noqa: E402
from study.formulas import FormulaError, read                 # noqa: E402

FOLDER = ROOT / "docs" / "summaries"
WRITTEN = ("README.md", "experiments/README.md", "docs/REASONING_PIPELINE.md", "docs/SHAPES_AND_LOGPROBS.md", "docs/EVALUATION.md", "docs/GRPO.md",
           "docs/LIMITATIONS.md", "docs/STUDY_SYSTEM.md", "docs/PAPER.md")                                     # the other documents that get filled in
OTHERS = ("NOTICE.md", "docs/*.md", "experiments/*.md", "study/drills/*.md")                                   # only their links and formulas are checked
PARTS = ("The story of the chapter", "The mechanism in one picture", "Equations and quantities", "What to remember", "Easy to get wrong", "Check yourself", "Go further")
# Places where the website puts something to play with. On GitHub, the marks are invisible.
INTERACTIVE = {"pipeline": "1", "kv-cache": "2", "verifier": "3", "length-limits": "3", "next-token": "4", "vote": "4", "trade-off": "4",
               "best-of-n": "5", "refinement": "5", "grpo": "6", "toy-training": "7", "training-log": "7", "clipping": "7", "distillation-flow": "8"}

CONCEPT = re.compile(r"\]\(concept:([\w-]+)\)")
FIGURE = re.compile(r"^!\[[^\]\n]*\]\(((?:\.\./)*figures)/([\w-]+)\.svg\)(?:\n\n\*[^\n]+\*(?=\n))?", re.MULTILINE)
PIPELINE = re.compile(r"<!-- pipeline -->(?:.*?<!-- /pipeline -->)?", re.DOTALL)
RESOURCES = re.compile(r"<!-- resources: ([\w ]+) -->(?:.*?<!-- /resources -->)?", re.DOTALL)
MARK = re.compile(r"<!-- interactive: ([\w-]+) -->")
LINK = re.compile(r"(!?)\[([^\]\n]*)\]\(([^)\s]+)\)")
HEADING = re.compile(r"^(#{1,6}) (.+)$", re.MULTILINE)
CODE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
BLOCK_FORMULA = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
INLINE_FORMULA = re.compile(r"\$([^$\n]+)\$")


# --- The summaries -----------------------------------------------------------------------------------------------------------------

def names() -> list[str]:
    """File names without ending, in the order of the book."""
    return list(dict.fromkeys(chapter.summary for chapter in kb.CHAPTERS.values()))


def chapters_of(name: str) -> list[kb.Chapter]:
    return [chapter for chapter in kb.CHAPTERS.values() if chapter.summary == name]


def path_of(name: str) -> Path:
    return FOLDER / f"{name}.md"


def first_sentence(text: str) -> str:
    """The sentence behind "In one sentence"."""
    found = re.search(r"^> \*\*In one sentence:\*\* (.+)$", text, re.MULTILINE)
    return found.group(1) if found else ""


def title_of(name: str) -> str:
    chapters = chapters_of(name)
    return f"{chapters[0].name} · {chapters[0].title}" if len(chapters) == 1 else f"Appendices {chapters[0].key} to {chapters[-1].key}"


# --- Filling in --------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def figures() -> dict[str, dict[str, object]]:
    return json.loads((ROOT / "figures" / "figures.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def resources() -> list[dict[str, object]]:
    return json.loads((ROOT / "study" / "resources.json").read_text(encoding="utf-8"))["resources"]


def _resource_list(keys: str) -> str:
    """What belongs to these chapters. The book itself is left out, because it belongs to all of them."""
    parts = []
    for key in keys.split():
        mine = [item for item in resources() if key in item["chapters"] and item["kind"] != "book"]
        if len(keys.split()) > 1:                             # several appendices: one list for each
            parts += [f"**{kb.CHAPTERS[key].name}**", "\n".join(map(resource_line, mine))]
            continue
        parts += resource_groups(mine)
    return f"<!-- resources: {keys} -->\n\n" + "\n\n".join(parts) + "\n\n<!-- /resources -->"


def _figure(match: re.Match[str]) -> str:
    folder, key = match.groups()
    known = figures().get(key)
    if known is None:
        return match.group()                                  # the check reports it
    return f"![{known['alt']}]({folder}/{key}.svg)\n\n*{known['caption']}*"


def relative(target: Path, folder: Path) -> str:
    """The way from a document's folder to a file, as a link."""
    return os.path.relpath(target, folder).replace(os.sep, "/")


def together(sections: Sequence[str]) -> str:
    """Section numbers in words: 2.6, 2.7, 2.8, 2.9 become "2.6 to 2.9"."""
    runs: list[list[str]] = []
    for number in sections:
        chapter, _, place = number.partition(".")
        if runs and runs[-1][-1] == f"{chapter}.{int(place) - 1}":
            runs[-1].append(number)
        else:
            runs.append([number])
    parts = [part for run in runs for part in ([f"{run[0]} to {run[-1]}"] if len(run) > 2 else run)]
    return " and ".join(filter(None, (", ".join(parts[:-1]), parts[-1])))


def _pipeline(folder: Path) -> str:
    """The stages of the pipeline as a table, with a link to the summary of their chapter."""
    data = json.loads((ROOT / "study" / "pipeline.json").read_text(encoding="utf-8"))
    rows = ["| Stage | Goes in | Comes out | Aim | How it goes wrong |", "|---|---|---|---|---|"]
    for stage in data["stages"]:
        summary = relative(path_of(kb.CHAPTERS[stage["chapter"]].summary), folder)
        rows.append(f"| **{stage['name']}**<br>[{together(stage['sections'])}]({summary}) | {stage['input']} | {stage['output']} | {stage['objective']} | {stage['fails']} |")
    return "<!-- pipeline -->\n\n" + "\n".join(rows) + "\n\n<!-- /pipeline -->"


def filled(text: str, folder: Path = FOLDER) -> str:
    """The text with everything that has its home elsewhere. Filling in twice changes nothing."""
    places, glossary = anchors(), relative(ROOT / "docs" / "GLOSSARY.md", folder)
    text = CONCEPT.sub(lambda m: f"]({glossary}#{places[m.group(1)]})" if m.group(1) in places else m.group(), text)
    text = FIGURE.sub(_figure, text)
    text = PIPELINE.sub(lambda m: _pipeline(folder), text)
    return RESOURCES.sub(lambda m: _resource_list(m.group(1)), text)


def index() -> str:
    """docs/summaries/README.md"""
    rows = []
    for name in names():
        text = path_of(name).read_text(encoding="utf-8")
        chapters = chapters_of(name)
        books = f"{chapters[0].pages[0]}–{chapters[-1].pages[1]}"
        notebooks = ", ".join(f"[{c.notebook.split('_')[0]}](../../notebooks/{c.notebook}.ipynb)" for c in chapters if c.notebook)
        rows.append(f"| [{title_of(name)}]({name}.md) | {books} | {notebooks} | {first_sentence(text)} |")
    return "\n".join([
        "<!-- Made by scripts/summaries.py. Change the summaries, not this file. -->",
        "",
        "# Summaries",
        "",
        "One summary for each chapter of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka, in our own words and with our own examples and",
        "measurements. Each one follows the sections of the book in their order, so you can keep it open next to the book. It does not replace the book.",
        "",
        "| Summary | Pages of the book | Notebook | In one sentence |",
        "|---|---|---|---|",
        *rows,
        "",
        "**How to use them.** Read the chapter in the book first. Then read the summary and answer the questions under \"Check yourself\" before you open the",
        "answers. After that, the notebook lets you break things on purpose. [STUDY_SYSTEM.md](../STUDY_SYSTEM.md) suggests a plan for several weeks.",
        "",
        "**Whose number is it?** Numbers from the book carry the word \"book\" and mostly the table. Where the text says \"we measured\" or \"our run\", the number",
        "comes from a run in [experiments/results/](../../experiments/results/). Our runs use other hardware than the author's, so small differences are normal.",
        "",
    ])


# --- Checking ----------------------------------------------------------------------------------------------------------------------

def _plain(heading: str) -> str:
    return heading.replace("`", "").replace("\\", "").replace("’", "'").strip()


def _expected_headings(name: str) -> list[tuple[int, str]]:
    """The headings of the book's sections, with their levels."""
    several = len(chapters_of(name)) > 1
    expected = []
    for chapter in chapters_of(name):
        if several:
            expected.append((2, f"{chapter.name} · {chapter.title}"))
        for number, (title, _) in chapter.sections.items():
            expected.append((3 if number.count(".") == 1 else 4, f"{number} · {title}"))
    return expected


def _without_code(text: str) -> str:
    return CODE.sub("", text)


def _headings_of(path: Path) -> set[str]:
    """The anchors that GitHub creates for a file."""
    if path == ROOT / "docs" / "GLOSSARY.md":
        return set(anchors().values()) | {slug(letter) for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"} | {"by-chapter"}
    return {slug(_plain(title)) for _, title in HEADING.findall(path.read_text(encoding="utf-8"))}


def link_problems(path: Path, text: str) -> list[str]:
    """Links to files and headings that do not exist. A notebook may be missing as long as its source exists."""
    found = []
    for _, _, target in LINK.findall(_without_code(text)):
        if target.startswith(("https://", "http://", "mailto:")):
            continue
        if target.startswith("concept:"):
            found.append(f"unknown concept, or not filled in: {target}")
            continue
        file, _, anchor = target.partition("#")
        goal = (path.parent / file).resolve() if file else path
        if goal.suffix == ".ipynb" and (ROOT / "notebooks" / "src" / f"{goal.stem}.py").exists():
            continue
        if not goal.exists():
            found.append(f"the link leads nowhere: {target}")
        elif anchor and goal.suffix == ".md" and anchor not in _headings_of(goal):
            found.append(f"no such heading: {target}")
    return found


def formula_problems(text: str) -> list[str]:
    found, text = [], _without_code(text)
    formulas = BLOCK_FORMULA.findall(text) + INLINE_FORMULA.findall(BLOCK_FORMULA.sub("", text))
    for formula in formulas:
        try:
            read(formula)
        except FormulaError as error:
            found.append(str(error))
    return found


def details_problems(text: str) -> list[str]:
    """Questions that open: GitHub draws them only when the blank line and the end are in place."""
    found = []
    if text.count("<details>") != text.count("</details>"):
        found.append("a <details> without its end")
    for block in re.findall(r"<details>.*?</details>", text, re.DOTALL):
        question = re.match(r"<details><summary>(.+?)</summary>\n\n(.+)\n</details>$", block, re.DOTALL)
        if not question:
            found.append(f"this question has the wrong form: {block[:70]!r}")
        elif re.search(r"[`$]|\*\*|\]\(", question.group(1)):
            found.append(f"GitHub does not format the line of a question: {question.group(1)[:70]!r}")
    return found


def problems_of(name: str) -> list[str]:
    path = path_of(name)
    if not path.exists():
        return ["the file is missing"]
    text = path.read_text(encoding="utf-8")
    found = [] if filled(text) == text else ["not up to date, run scripts/summaries.py --fill"]
    headings = [(len(marks), _plain(title)) for marks, title in HEADING.findall(_without_code(text.replace("`<think>`", "<think>")))]
    if headings[:1] != [(1, _plain(title_of(name)))]:
        found.append(f"the title should be {title_of(name)!r}")
    sections = [heading for heading in headings if re.match(r"([A-G]|\d+)\.\d|Appendix", heading[1])]
    expected = [(level, _plain(title)) for level, title in _expected_headings(name)]
    for level, title in expected:
        if (level, title) not in sections:
            found.append(f"section missing, or with another title or level: {title}")
    if not found and sections != expected:
        found.append("the sections stand in another order than in the book")
    parts = [title for level, title in headings if level == 2]
    wanted = [part for part in PARTS if name != "appendices" or part in ("Equations and quantities", "Check yourself", "Go further")]
    if [part for part in parts if part in PARTS] != wanted:
        found.append(f"the parts should be: {', '.join(wanted)}")
    if not first_sentence(text):
        found.append('the line "In one sentence" is missing')
    for mark in MARK.findall(text):
        if mark not in INTERACTIVE:
            found.append(f"unknown interactive part: {mark}")
    for key in re.findall(r"figures/([\w-]+)\.svg", text):
        if key not in figures():
            found.append(f"unknown figure: {key}")
    found += link_problems(path, text) + formula_problems(text) + details_problems(text)
    if re.search(r"[ \t]+$", text, re.MULTILINE):
        found.append("spaces at the end of a line")
    return found


def document_problems(name: str) -> list[str]:
    """Problems of a document that is not a chapter summary."""
    path = ROOT / name
    if not path.exists():
        return ["the file is missing"]
    text = path.read_text(encoding="utf-8")
    found = [] if name not in WRITTEN or filled(text, path.parent) == text else ["not up to date, run scripts/summaries.py --fill"]
    found += [f"unknown figure: {key}" for key in re.findall(r"figures/([\w-]+)\.svg", text) if key not in figures()]
    return found + link_problems(path, text) + formula_problems(text) + details_problems(text)


def documents() -> list[str]:
    """All documents apart from the summaries."""
    return list(dict.fromkeys([*WRITTEN, *(path.relative_to(ROOT).as_posix() for pattern in OTHERS for path in sorted(ROOT.glob(pattern)))]))


def problems() -> dict[str, list[str]]:
    """All problems, by file name. Empty when everything is fine."""
    found = {name: problems_of(name) for name in names()} | {name: document_problems(name) for name in documents()}
    readme = FOLDER / "README.md"
    if all(path_of(name).exists() for name in names()):
        old = readme.read_text(encoding="utf-8") if readme.exists() else ""
        found["README"] = ([] if old == index() else ["not up to date, run scripts/summaries.py --fill"]) + link_problems(readme, old)
    marks = {mark for name in names() if path_of(name).exists() for mark in MARK.findall(path_of(name).read_text(encoding="utf-8"))}
    if missing := sorted(set(INTERACTIVE) - marks):
        found["website"] = [f"no summary mentions the interactive part {mark}" for mark in missing]
    return {name: list(dict.fromkeys(items)) for name, items in found.items() if items}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fill", action="store_true", help="fill in links, figure texts, resources and stages, and write the list of all summaries")
    args = parser.parse_args()
    if args.fill:
        for path in [*map(path_of, names()), *(ROOT / name for name in WRITTEN)]:
            if path.exists() and (new := filled(old := path.read_text(encoding="utf-8"), path.parent)) != old:
                path.write_text(new, encoding="utf-8", newline="\n")
                print(f"{path.relative_to(ROOT).as_posix()}: filled in")
        if all(path_of(name).exists() for name in names()):
            (FOLDER / "README.md").write_text(index(), encoding="utf-8", newline="\n")
    found = problems()
    for name, items in found.items():
        print(f"{name}:\n  " + "\n  ".join(items), file=sys.stderr)
    if not found:
        words = sum(len(path_of(name).read_text(encoding="utf-8").split()) for name in names())
        print(f"{len(names())} summaries with {words:,} words: every section of the book is there. The links and formulas of {len(documents())} other documents work too.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
