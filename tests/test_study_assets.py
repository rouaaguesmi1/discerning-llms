"""The glossary, the Anki cards and the data of the website are made from the knowledge base, and they are up to date."""
import csv
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_study_assets as assets  # noqa: E402

from study import kb  # noqa: E402


@pytest.mark.parametrize("name", assets.FILES)
def test_the_file_is_up_to_date(name):
    assert (ROOT / name).read_text(encoding="utf-8") == assets.FILES[name](), "run python scripts/build_study_assets.py"


def test_links_inside_the_glossary():
    text = assets.glossary()
    headings = {assets.slug(line.lstrip("# ")) for line in text.splitlines() if re.match(r"#{1,3} ", line)}
    anchors = headings | set(re.findall(r'<a id="([^"]+)">', text))
    links = re.findall(r"\]\(#([^)]+)\)", text)
    assert len(links) > 700 and not [link for link in links if link not in anchors]
    assert text.count("\n### ") == len(kb.concepts())


def test_links_from_the_glossary_to_files():
    for target in set(re.findall(r"\]\((\.\./[^)#]+)\)", assets.glossary())):
        path = ROOT / "docs" / target
        if path.suffix == ".ipynb":                           # the notebooks are built from these sources
            path = ROOT / "notebooks" / "src" / f"{path.stem}.py"
        assert path.exists(), target


def test_the_anki_file():
    lines = assets.flashcards().splitlines(keepends=True)
    head = [line for line in lines if line.startswith("#")]
    rows = list(csv.reader(lines[len(head):]))
    assert "#guid column:1\n" in head and "#html:true\n" in head
    assert len(rows) == len(kb.cards()) and {len(row) for row in rows} == {4}
    assert len({row[0] for row in rows}) == len(rows)
    for _, question, answer, tags in rows:
        assert "$" not in re.sub(r"<code>.*?</code>", "", question + answer), "formulas are written as \\( … \\) for Anki"
        ElementTree.fromstring(f"<div>{question}{answer}</div>".replace("<br>", "<br/>").replace("&nbsp;", " "))
        assert len(tags.split()) == 3


def test_the_data_of_the_website():
    data = json.loads(assets.website())
    ids = {concept["id"] for concept in data["concepts"]}
    assert len(ids) == len(kb.concepts()) and len(data["cards"]) == len(kb.cards())
    assert all(set(concept.get("see", ())) <= ids for concept in data["concepts"]) and all(set(card["about"]) <= ids for card in data["cards"])
    for text in (value for item in data["concepts"] + data["cards"] for value in item.values() if isinstance(value, str) and "<" in value):
        ElementTree.fromstring(f"<div>{text}</div>")
    assert len(data["search"]["counts"]) == len(data["search"]["lengths"]) == len(ids)
    assert {chapter["key"] for chapter in data["chapters"]} == set(kb.CHAPTERS)


def test_markdown_does_not_break_the_formulas():
    """An underscore in a formula can meet another one and turn everything between them into italics."""
    markdown = pytest.importorskip("markdown_it").MarkdownIt()
    for block in assets.glossary().split("\n\n"):
        for token in markdown.parse(block):
            depth = 0
            for child in token.children or ():
                depth += {"em_open": 1, "strong_open": 1, "em_close": -1, "strong_close": -1}.get(child.type, 0)
                if child.type == "text" and block.count("$") >= 2 and not block.startswith("$$"):
                    assert child.content.count("$") % 2 == 0, block
