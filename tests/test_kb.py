"""The knowledge base: its links, its numbers, and the validator that watches over them."""
import math
import re
import shutil
from pathlib import Path

import pytest

from study import kb

ROOT = Path(__file__).resolve().parents[1]
IDS = Path(__file__).parent / "fixtures" / "card-ids.txt"


def test_all_links_and_ids_are_valid():
    assert kb.problems() == []


def test_the_table_of_contents_agrees_with_the_source_map():
    source = " ".join((ROOT / "docs" / "SOURCE_MAP.md").read_text(encoding="utf-8").replace("`", "").replace("\\", "").split()).lower()
    for number, (chapter, title, page) in kb.SECTIONS.items():
        assert re.search(rf"\b{re.escape(number.lower())}\b", source), f"{number} is not in the source map"
        assert title.lower() in source, f"{number}: the source map does not know the title {title!r}"
        first, last = chapter.pages
        assert first <= page <= last, f"{number} {title} starts on page {page}, outside its chapter"


def test_ids_of_questions_stay():
    """The quiz stores your progress under these IDs. Add new ones to the file. Remove one only when its question is really gone."""
    known, now = IDS.read_text(encoding="utf-8").split(), {card.id for card in kb.cards()}
    assert not [i for i in known if i not in now], "these IDs have disappeared, and with them somebody's progress"
    assert not sorted(now - set(known)), f"new questions: add their IDs to {IDS.name}"


# Every calculation once more, independent of the texts.
ln = math.log
BY_CODE = {
    "when-training-pays": 900_000 / 9,
    "price-of-steps": (687 / 0.402) / (90 / 0.154),
    "size-of-the-weights": 751_632_384 * 2 / 1e9,
    "time-for-an-evaluation": 500 * 700 / 200 / 60,
    "cache-per-token": 2 * 28 * 8 * 128 * 2,
    "accuracy-of-an-imperfect-grader": 100 * (0.40 * 0.97 + 0.60 * 0.01),
    "width-with-100-problems": 100 * 2 * 1.96 * math.sqrt(0.25 / 100),
    "lead-of-two": math.exp(2),
    "ratio-at-half-temperature": math.exp(ln(3) / 0.5),
    "small-risk-many-steps": 100 * 0.99 ** 100,
    "tokens-at-the-border": sum(before < 0.6 for before in (0, 0.5, 0.8, 0.95)),
    "rescale-after-the-cut": 0.5 / 0.8,
    "three-samples-vote": 100 * (0.4 ** 3 + 3 * 0.4 ** 2 * 0.6 + 3 * 0.4 * 0.6 ** 2 / 3),
    "when-is-it-decided": next(n for n in range(1, 11) if n > 10 - n),
    "from-log-to-percent": 100 * math.exp(-1.2),
    "product-becomes-zero": ln(1.4e-45) / ln(0.1),
    "gain-of-a-round": 100 * (45 - 30) / 500,
    "group-size-for-a-hit": math.ceil(ln(0.2) / ln(0.9)),
    "one-of-two-failures": (0 - 0.75) / math.sqrt((6 * 0.25 ** 2 + 2 * 0.75 ** 2) / 7),
    "small-loss": -(0.7 * -10 + -0.7 * -12) / 2,
    "fixed-part-of-training": 4 * 3.4,
    "tokens-of-a-run": 500 * 8 * 600 / 50 / 3600,
    "entropy-of-two-tokens": -(0.9 * ln(0.9) + 0.1 * ln(0.1)),
    "one-percent-per-token": 1.01 ** 100,
    "kl-of-two-coins": 0.5 * ln(0.5 / 0.9) + 0.5 * ln(0.5 / 0.1),
    "size-of-soft-targets": 1000 * 151_936 * 2 / 1e6,
    "loss-to-probability": 100 * math.exp(-0.40),
    "cache-of-the-large-model": 64 / 8,
    "share-of-the-table": 100 * 151_936 * 1024 / 596_049_920,
    "answers-side-by-side": int((8 - 1.2 - 0.8) * 1e9 / (2000 * 115e3)),
    "limit-of-a-processor": 48 / 8,
    "waiting-places": 100 * (3 * 100 + 900) / (4 * 900),
    "known-share": 100 * (0.40 - 0.25) / 0.75,
    "expected-win": 100 / (1 + 10 ** (-200 / 400)),
    "thoughts-fill-the-context": (50 + 900 + 100) / (50 + 100),
}


@pytest.mark.parametrize("card", [card for card in kb.cards() if card.kind == "number"], ids=lambda card: card.id)
def test_the_numbers_are_right(card):
    value, tolerance = card.check
    assert BY_CODE[card.id] == pytest.approx(value, abs=tolerance)
    assert tolerance <= max(0.12, abs(value) * 0.06), "a tolerance this large would accept a wrong answer"


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """A copy of the content that a test may damage."""
    shutil.copytree(kb.CONTENT, tmp_path / "content")
    cached = [f for f in vars(kb).values() if hasattr(f, "cache_clear")]
    monkeypatch.setattr(kb, "CONTENT", tmp_path / "content")
    for function in cached:
        function.cache_clear()

    def change(old: str, new: str, file: str = "chapter-4.md") -> None:
        path = tmp_path / "content" / file
        text = path.read_text(encoding="utf-8")
        assert old in text
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        for function in cached:
            function.cache_clear()

    yield change
    monkeypatch.undo()
    for function in cached:
        function.cache_clear()


@pytest.mark.parametrize("old, new, message", [
    ("- id: top-p\n", "- id: temperature\n", "is used twice"),
    ("- see: temperature, sampling, sampling-order", "- see: temperature, samplign", "there is no concept 'samplign'"),
    ("- code: inference/sampling.py:top_p_mask", "- code: inference/sampling.py:top_q_mask", "has no 'top_q_mask'"),
    ("- section: 4.5.1", "- section: 4.9", "the book has no section '4.9'"),
    ("### number: tokens-at-the-border", "### riddle: tokens-at-the-border", "riddle"),
    ("- check: 2 ± 0.1\n", "", "needs a number to check"),
    (r"\sum_{i=1}^{k-1} p_i", r"\summe_{i=1}^{k-1} p_i", "unknown command"),
])
def test_the_validator_finds_mistakes(copy, old, new, message):
    copy(old, new)
    try:
        found = kb.problems()
    except kb.ContentError as error:
        found = [str(error)]
    assert any(message in problem for problem in found), found


def test_the_undamaged_copy_is_fine(copy):
    assert kb.problems() == []
