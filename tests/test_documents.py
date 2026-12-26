"""The written documents: sections, links, formulas, tables, and the lists they are built from."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "study")]

import check_links  # noqa: E402
import kb  # noqa: E402
import report_results  # noqa: E402
import summaries  # noqa: E402
from discerning_llms.experiments.results import entries, groups, read_result  # noqa: E402


def test_every_document_is_complete() -> None:
    """All sections of the book are there, all links and anchors resolve, all formulas can be shown."""
    assert summaries.problems() == {}


@pytest.mark.parametrize("name", summaries.WRITTEN)
def test_generated_parts_are_up_to_date(name: str) -> None:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    assert summaries.filled(text, path.parent) == text, "run scripts/summaries.py --fill"


def test_result_tables_are_up_to_date() -> None:
    assert not report_results.outdated(), "run scripts/report_results.py"


def test_an_unknown_table_is_an_error() -> None:
    with pytest.raises((KeyError, ValueError, SystemExit)):
        report_results.block("no-such-table", ROOT / "README.md")


@pytest.mark.parametrize("text, complaint", [
    ("[a link](docs/NO_SUCH_FILE.md)", "NO_SUCH_FILE"),
    ("[a heading](README.md#no-such-heading)", "no-such-heading"),
])
def test_a_broken_link_is_found(text: str, complaint: str) -> None:
    assert any(complaint in problem for problem in summaries.link_problems(ROOT / "README.md", text))


def test_a_broken_formula_is_found() -> None:
    assert summaries.formula_problems(r"An unknown command: $\nosuchcommand x$")
    assert not summaries.formula_problems(r"A known one: $\alpha + 1$")


def test_neighboring_sections_are_joined() -> None:
    assert summaries.together(["2.6", "2.7", "2.8", "2.9"]) == "2.6 to 2.9"
    assert "4.2" in summaries.together(["4.2", "4.4"]) and "to" not in summaries.together(["4.2", "4.4"])


def test_every_interactive_part_has_one_place() -> None:
    marks = [mark for name in summaries.names() for mark in summaries.MARK.findall(summaries.path_of(name).read_text(encoding="utf-8"))]
    assert sorted(marks) == sorted(summaries.INTERACTIVE)


def test_every_external_link_was_opened() -> None:
    """The check itself needs the internet. This test only compares its list with the documents."""
    known, links = check_links.saved(), check_links.used()
    assert not [link for link in links if link not in known], "run scripts/check_links.py"
    assert not [link for link in links if known[link].get("status") or known[link].get("failed")]


def test_links_are_cut_out_of_a_text_correctly() -> None:
    assert check_links.cleaned("https://example.org/a_(b)).") == "https://example.org/a_(b)"
    assert check_links.cleaned("https://example.org/page#part,") == "https://example.org/page"


def test_every_run_has_a_configuration_and_the_same_name_everywhere() -> None:
    configurations = {path.stem for path in (ROOT / "experiments" / "configs").glob("*.json")}
    listed = {re.sub(r"-n\d+$", "", entry.name) for entry in entries()}
    assert listed == configurations
    assert {entry.group for entry in entries()} == set(groups())
    for entry in entries():
        if entry.record:
            assert entry.record["config"]["name"] == entry.name
            assert entry.published is None or entry.source in ("book", "upstream")


def test_results_that_nobody_recorded_are_none() -> None:
    assert read_result("no-such-run") is None


def test_the_pipeline_points_at_real_things() -> None:
    pipeline = json.loads((ROOT / "study" / "pipeline.json").read_text(encoding="utf-8"))
    concepts, runs = kb.by_id(), {entry.name for entry in entries()}
    for stage in pipeline["stages"]:
        assert stage["group"] in pipeline["groups"]
        assert all(section in kb.SECTIONS for section in stage["sections"]), stage["id"]
        assert all(concept in concepts for concept in stage["concepts"]), stage["id"]
        assert all(run in runs for run in stage.get("runs", ())), stage["id"]
        if code := stage.get("code"):
            path, name = code.split(":")
            assert re.search(rf"^(?:def|class) {name}\b", (ROOT / "discerning_llms" / path).read_text(encoding="utf-8"), re.MULTILINE), code


def test_every_picture_in_the_readme_exists_and_has_a_description() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    pictures, files = re.findall(r"<img [^>]*>", text), re.findall(r'(?:src|srcset)="([^"]+)"', text)
    assert len(files) == 2 * len(pictures) >= 10, "one light and one dark version each"
    assert [f for f in files if not (ROOT / f).is_file()] == []
    assert all(len(re.search(r'alt="([^"]*)"', p).group(1)) > 40 for p in pictures)
    assert {p.name for p in (ROOT / "docs" / "images").iterdir()} == {Path(f).name for f in files}, "no picture is left over"
