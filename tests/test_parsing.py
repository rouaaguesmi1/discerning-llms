"""Finding the final answer: boxes, broken boxes, and each fallback."""
import pytest

from discerning_llms.evaluation.parsing import boxes, extract, last_box


@pytest.mark.parametrize("text, expected", [
    (r"So \boxed{5}.", "5"),
    (r"\boxed{\frac{1}{\sqrt{2}}}", r"\frac{1}{\sqrt{2}}"),          # nested braces
    (r"First \boxed{1}, corrected: \boxed{2}", "2"),                 # the last one counts
    (r"\boxed  {7}", "7"),
    (r"\boxed{}", ""),
    (r"\boxed{\{1,2\}}", r"\{1,2\}"),
    ("no box", None),
    (r"\boxed 5", None),                                             # LaTeX allows it, the book's rule does not
    (r"\boxed{\frac{1}{2}", None),                                   # cut off
    (r"\boxed{1} then \boxed{2", None),                              # a broken last box is not replaced by an older one
])
def test_last_box(text, expected):
    assert last_box(text) == expected


def test_all_boxes_are_listed():
    assert boxes(r"\boxed{1} \boxed{a{b}c} \boxed{") == ["1", "a{b}c", None]


@pytest.mark.parametrize("text, fallback, answer, how", [
    (r"It is \boxed{$ 5 $}", "number_then_full", "5", "box"),
    ("3 apples and 12 pears make 15.", "number_then_full", "15", "last number"),
    ("about 2/3", "number_then_full", "2/3", "last number"),
    ("roughly -1.5e3 units", "number_then_full", "-1.5e3", "last number"),
    ("no idea", "number_then_full", "no idea", "full text"),
    ("no idea", "number_only", "", "nothing"),
    ("it is 5", "none", "", "nothing"),
    (r"\boxed{5", "number_then_full", "5", "last number"),
    (r"\boxed{5", "none", "", "nothing"),
    ("", "number_then_full", "", "nothing"),
])
def test_fallbacks(text, fallback, answer, how):
    found = extract(text, fallback)
    assert (found.answer, found.how) == (answer, how)


def test_broken_boxes_are_reported():
    found = extract(r"\boxed{4} and then \boxed{5")
    assert found.boxes == 1 and found.unclosed
    assert not extract(r"\boxed{4}").unclosed


def test_unknown_fallback():
    with pytest.raises(ValueError, match="number_only"):
        extract("x", "guess")
