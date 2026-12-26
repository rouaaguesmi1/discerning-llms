"""The sources of the notebooks: complete, private, and in step with the notebooks. Execution is a job for ``scripts/build_notebooks.py --quick``."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from study import kb  # noqa: E402

SOURCES = sorted((ROOT / "notebooks" / "src").glob("*.py"))
PARTS = ("In five points", "The idea in plain words", "What you need first", "Bug zoo", "Exercises", "Self-test", "Connect the dots", "Go deeper")
by_name = pytest.mark.parametrize("source", SOURCES, ids=lambda path: path.stem)


def words(source: Path) -> str:
    """All Markdown cells as one text."""
    cells = re.split(r"^# %%", source.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return "\n".join(re.sub(r"^# ?", "", cell, flags=re.MULTILINE) for cell in cells if cell.startswith(" [markdown]"))


def test_every_chapter_with_a_notebook_has_a_source():
    assert {chapter.notebook for chapter in kb.CHAPTERS.values() if chapter.notebook} == {path.stem for path in SOURCES}
    assert len(SOURCES) == 13


@by_name
def test_the_parts_are_there_in_order(source):
    headings = [re.sub(r"^\d+\. ", "", h) for h in re.findall(r"^## (.+)$", words(source), re.MULTILINE)]
    places = [next((i for i, h in enumerate(headings) if h.startswith(part)), None) for part in PARTS]
    assert None not in places, f"missing: {[p for p, i in zip(PARTS, places) if i is None]}"
    assert places == sorted(places)


@by_name
def test_nothing_is_left_open_and_nothing_is_private(source):
    text = source.read_text(encoding="utf-8")
    assert not re.search(r"\b[A-Z]+-TEXT\b|\bTODO\b|\bFIXME\b", text)
    assert not re.search(r"[A-Z]:[\\/]Users[\\/]|/home/\w+|@gmail", text)
    assert text.count("<details>") == text.count("</details>") == text.count("<summary>")


@by_name
def test_links_to_files_work(source):
    for target in re.findall(r"\]\((?!https?:|#)([^)\s]+)\)", words(source)):
        file = (ROOT / "notebooks" / target.partition("#")[0]).resolve()
        assert file.exists() or (file.suffix == ".ipynb" and (ROOT / "notebooks" / "src" / f"{file.stem}.py").exists()), target


@by_name
def test_the_code_cells_are_python(source):
    code = [cell for cell in re.split(r"^# %%", source.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:] if not cell.startswith(" [markdown]")]
    assert code
    for cell in code:
        compile("\n".join("" if line.lstrip().startswith(("%", "!")) else line for line in cell.split("\n")[1:]), source.name, "exec")


@by_name
def test_the_notebook_matches_its_source_and_ran_without_errors(source):
    target = ROOT / "notebooks" / f"{source.stem}.ipynb"
    if not target.exists():
        pytest.skip("not built yet: python scripts/build_notebooks.py --execute")
    pytest.importorskip("nbformat", reason="needs nbformat")
    import build_notebooks
    assert not build_notebooks.outdated(source)
    cells = json.loads(target.read_text(encoding="utf-8"))["cells"]
    outputs = [output for cell in cells for output in cell.get("outputs", [])]
    assert not [output for output in outputs if output["output_type"] == "error"]
    assert not re.search(r"[A-Z]:\\+Users\\+|@gmail", json.dumps(outputs))
