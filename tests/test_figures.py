"""Figures: every one can be drawn, explains itself, and has no text outside its frame or on top of other text."""
from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_figures  # noqa: E402
from figlib import FIGURES, FOLDER, NotRecorded, Drawing, figure  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"
LINK = re.compile(r"figures/([\w-]+)\.svg")


@pytest.fixture(scope="module")
def pictures() -> dict[str, tuple[Drawing, ET.Element]]:
    """Every figure whose data exists, drawn once."""
    found = {}
    for key, item in FIGURES.items():
        try:
            drawing = item.draw()
        except NotRecorded:
            continue
        found[key] = drawing, ET.fromstring(drawing.svg())
    return found


def boxes(root: ET.Element) -> list[tuple[float, float, float, float, str]]:
    """Left, top, right and bottom of every line of text."""
    found = []
    for text in root.iter(f"{SVG}text"):
        x, y, size, width = float(text.get("x")), float(text.get("y")), float(text.get("font-size")), float(text.get("textLength", 0))
        left = x - {"middle": width / 2, "end": width}.get(text.get("text-anchor", "start"), 0)
        found.append((left, y - 0.72 * size, left + width, y + 0.12 * size, text.text or ""))
    return found


def test_every_figure_explains_itself(pictures):
    for key, (drawing, _) in pictures.items():
        assert 10 <= len(drawing.title) <= 90, key
        assert len(drawing.description) >= 60, f"{key} needs a description for people who cannot see it"
        caption = FIGURES[key].caption
        assert len(caption) >= 60 and re.search(r"[?.]$", caption), f"{key} needs a caption that says what to look at"


def test_text_is_large_enough_and_inside_the_frame(pictures):
    for key, (drawing, root) in pictures.items():
        assert drawing.width == 720, key
        assert all(float(text.get("font-size")) >= 10.4 for text in root.iter(f"{SVG}text")), f"{key} has tiny text"
        for left, top, right, bottom, words in boxes(root):
            assert 6 <= left and right <= drawing.width - 4, f"{key}: {words!r} runs over the edge"
            assert 0 <= top and bottom <= drawing.height, f"{key}: {words!r} is cut off"


def test_no_text_covers_other_text(pictures):
    for key, (_, root) in pictures.items():
        placed = boxes(root)
        for i, one in enumerate(placed):
            for two in placed[i + 1:]:
                wide, high = min(one[2], two[2]) - max(one[0], two[0]), min(one[3], two[3]) - max(one[1], two[1])
                assert wide <= 1.5 or high <= 1.5, f"{key}: {one[4]!r} and {two[4]!r} overlap"


def test_data_files_of_drawn_figures_exist(pictures):
    for key in pictures:
        files = FIGURES[key].data
        assert not files or any((ROOT / name).is_file() for name in files), key


def test_files_are_up_to_date(pictures):
    """The pictures in the repository are the ones that the scripts draw."""
    listed = json.loads(make_figures.LIST.read_text(encoding="utf-8"))
    for key, (drawing, _) in pictures.items():
        assert key in listed, f"run scripts/make_figures.py {key}"
        assert listed[key]["alt"] == drawing.description and listed[key]["caption"] == FIGURES[key].caption, f"run scripts/make_figures.py {key}"
        assert (FOLDER / f"{key}.svg").read_text(encoding="utf-8").split("</desc>")[0] == (drawing.svg() + "\n").split("</desc>")[0], key
    assert {path.stem for path in FOLDER.glob("*.svg")} <= set(FIGURES), "a file without a script"


def test_links_lead_to_known_figures():
    for path in [*(ROOT / "notebooks" / "src").glob("*.py"), *(ROOT / "docs").rglob("*.md"), *ROOT.glob("README.md")]:
        unknown = set(LINK.findall(path.read_text(encoding="utf-8"))) - set(FIGURES)
        assert not unknown, f"{path.name} links to {unknown}"


def test_names_are_unique_and_missing_data_is_not_an_error():
    with pytest.raises(ValueError, match="two figures"):
        figure("kv-cache", chapter="2", caption="again")(lambda: None)
    from figures_charts import recorded
    with pytest.raises(NotRecorded, match="does not exist"):
        recorded("no-such-run")
