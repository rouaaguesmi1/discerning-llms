"""Filters: exact limits, a reason for every removed answer, and splits without overlap."""
import pytest

from discerning_llms.distillation.data import TeacherAnswer
from discerning_llms.distillation.filtering import filter_answers, split
from discerning_llms.evaluation.datasets import Problem


def answer(number, content="\\boxed{4}", text=None):
    return TeacherAnswer(Problem(f"p/{number}", text or f"What is {number} + 2?", "4"), "", content, "me", "test")


def test_every_filter_counts_what_it_removes():
    answers = [answer(2), answer(3, ""), answer(4, "4"), answer(5, "\\boxed{5}"), answer(6, "\\boxed{4}" + "x" * 90),
               answer(7, text="Something else"), answer(8, text="Something  else")]
    kept, report = filter_answers(answers, max_tokens=50, count_tokens=lambda a: len(a.content), need_box=True, need_correct=True,
                                  drop_duplicates=True)
    assert [a.problem.id for a in kept] == ["p/2", "p/7"] and report.after == 2
    assert dict(report.removed) == {"without a final answer": 1, "without a box": 1, "wrong according to the careful grader": 1,
                                    "longer than 50 tokens": 1, "about a problem that was answered already": 1}
    assert "7  answers" in report.describe() and "2  kept" in report.describe()


@pytest.mark.parametrize("limit, kept", [(9, 0), (10, 1), (11, 1)])
def test_the_limit_itself_is_allowed(limit, kept):
    assert len(filter_answers([answer(1)], max_tokens=limit, count_tokens=lambda _: 10)[0]) == kept


def test_by_default_only_length_and_empty_answers_matter():
    """The book's filter. Wrong and unboxed answers stay, and the report shows no other reason."""
    answers = [answer(1, "\\boxed{99}"), answer(2, "no box"), answer(1)]
    kept, report = filter_answers(answers, count_tokens=lambda _: 10)
    assert len(kept) == 3 and not report.removed


def test_held_out_problems_and_their_variants_are_removed():
    held_out = [Problem("p/1", "What is 1 + 2?", "3")]
    kept, report = filter_answers([answer(1), answer(9), answer(5, text="Name a prime.")], exclude=held_out, max_tokens=None)
    assert [a.problem.id for a in kept] == ["p/5"] and report.removed["about a held-out problem"] == 2


def test_a_token_limit_needs_a_way_to_count():
    with pytest.raises(ValueError, match="count_tokens"):
        filter_answers([answer(1)])


def test_splits_are_disjoint_and_repeatable():
    training, validation = split(range(100), 25, seed=42)
    assert len(validation) == 25 and sorted(training + validation) == list(range(100))
    assert (training, validation) == split(range(100), 25, seed=42) and validation != split(range(100), 25, seed=1)[1]
    for size in (0, 100):
        with pytest.raises(ValueError, match="cannot hold out"):
            split(range(100), size, seed=0)
