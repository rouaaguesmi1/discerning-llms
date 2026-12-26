"""The two graders on hand-labelled answers. A verifier is not automatically correct, so its mistakes are recorded too."""
import pytest

from discerning_llms.evaluation.datasets import package_json
from discerning_llms.evaluation.inspection import as_page, as_text, inspect
from discerning_llms.evaluation.verifiers import grade, split_parts, verify

CASES = package_json("verifier_cases.json")
NAMES = [f"{case['kind']}: {case['prediction'][:30]} / {case['reference'][:30]}" for case in CASES]


@pytest.mark.parametrize("grader", ["book", "careful"])
@pytest.mark.parametrize("case", CASES, ids=NAMES)
def test_recorded_decisions(case, grader):
    """Both graders keep behaving as recorded, whether that is right or wrong."""
    assert grade(case["prediction"], case["reference"], grader)[0] is case[grader]


def test_known_mistakes_of_each_grader():
    def mistakes(grader):
        accepted = [c for c in CASES if c[grader] and not c["equal"]]
        rejected = [c for c in CASES if c["equal"] and not c[grader]]
        return [c["note"] for c in accepted], len(rejected)
    accepted, rejected = mistakes("careful")
    assert accepted == ["different units"] and rejected == 0
    accepted, rejected = mistakes("book")
    assert len(accepted) == 6 and rejected == 32


@pytest.mark.parametrize("grader", ["book", "careful"])
@pytest.mark.parametrize("prediction, reference", [("", "5"), ("5", ""), ("", "")])
def test_nothing_to_compare_is_never_correct(prediction, reference, grader):
    assert grade(prediction, reference, grader) == (False, "nothing to compare")


def test_split_parts():
    assert split_parts("(1, 2)") == ["1", "2"] and split_parts("[a,b)") == ["a", "b"]
    assert split_parts("(1,)") == ["(1,)"] and split_parts("1,2") == ["1,2"] and split_parts("") == []


def test_a_verdict_explains_itself():
    good = verify(r"Adding gives \boxed{\frac{28}{6}}.", r"\frac{14}{3}")
    assert good.correct and good.reason == "same value" and good.how == "box" and good.normalized == "(28)/(6)"
    prose = verify("I think it is 4, or maybe 5.", "4")
    assert not prose.correct and (prose.extracted, prose.how) == ("5", "last number")
    empty = verify("no box, no number", "4", fallback="none")
    assert not empty.correct and empty.reason == "no answer found"
    unread = verify(r"\boxed{2\pi}", r"\pi \cdot 2")
    assert not unread.correct and unread.undecided, "the book's grader could not read this, which is not the same as wrong"


def test_unknown_grader():
    with pytest.raises(ValueError, match="careful"):
        grade("1", "1", "strict")


def test_inspection_shows_all_six_stages():
    item = inspect("toy/1", r"The sum is \boxed{\dfrac{14}{3}}", "14/3")
    text = as_text(item)
    for stage in ("1 raw response", "2 extracted", "3 normalized", "4 reference", "5 book", "5 careful", "6 reason"):
        assert stage in text
    assert "one fraction command" in text and not item.disagree
    assert inspect("x", r"\boxed{seat}", "east").disagree


def test_inspection_page_escapes_what_the_model_wrote():
    page = as_page([inspect("toy/1", "<script>alert(1)</script> \\boxed{5}", "5")])
    assert "<script>alert(1)" not in page and "&lt;script&gt;alert(1)" in page
    assert page.count("<article") == 1 and "Graders disagree" in page
    assert "http" not in page.replace("http-equiv", ""), "the page must work offline"
