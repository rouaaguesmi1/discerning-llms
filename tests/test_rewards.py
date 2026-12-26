"""Rewards: right and wrong answers, broken formats, and the gaps in the book's format rule."""
import pytest

from discerning_llms.rl.rewards import answer_reward, careful_format_reward, combine, format_reward

THINK, END, BOX, WORD = 1, 2, 3, 9


@pytest.mark.parametrize("text, reward", [
    ("So the answer is \\boxed{12}.", 1.0),
    ("\\boxed{24/2}", 1.0),                                        # another spelling of the same number
    ("\\boxed{13}", 0.0),
    ("The answer is 12.", 0.0),                                    # right, but not in a box
    ("\\boxed{12", 0.0),                                           # cut off before the box was closed
    ("\\boxed{}", 0.0),
    ("\\boxed{12} or rather \\boxed{13}", 0.0),                    # the last box counts
    ("", 0.0),
])
def test_only_a_right_answer_in_a_box_earns_the_reward(text, reward):
    assert answer_reward(text, "12") == reward


@pytest.mark.parametrize("text, reward", [
    ("\\boxed{12}", 1.0), ("The answer is 12.", 0.5), ("The answer is 13.", 0.0), ("\\boxed{13}, although 12", 0.0),
])
def test_partial_credit_without_a_box(text, reward):
    """Exercise 6.1: 1.0 with a box, 0.5 without, 0.0 when wrong."""
    assert answer_reward(text, "12", unboxed=0.5) == reward


@pytest.mark.parametrize("ids, reward", [
    ([THINK, WORD, END, WORD], 1.0),
    ([WORD, THINK, WORD, END], 1.0),
    ([END, WORD, THINK], 0.0),                                     # wrong order
    ([THINK, WORD], 0.0), ([WORD, END], 0.0), ([], 0.0),           # a missing or misspelled tag
    ([THINK, END], 1.0),                                           # an empty thought is paid in full
    ([THINK, WORD, END, END, THINK, THINK], 1.0),                  # and so is a mess that starts well
])
def test_the_books_format_rule(ids, reward):
    """Exercise 7.1, plus two answers that satisfy the rule without satisfying its purpose."""
    assert format_reward(ids, THINK, END) == reward


@pytest.mark.parametrize("ids, reward", [
    ([THINK, WORD, END, BOX, WORD], 1.0),
    ([THINK, END, BOX, WORD], 0.0),                                # empty
    ([THINK, WORD, END, END, BOX], 0.0),                           # repeated
    ([THINK, WORD, BOX, END, WORD], 0.0),                          # the box is inside the thought
    ([END, WORD, THINK, BOX], 0.0),
])
def test_the_careful_format_rule_closes_the_gaps(ids, reward):
    assert careful_format_reward(ids, THINK, END, BOX) == reward


def test_combining_answer_and_format():
    assert combine(1.0, 1.0).total == 1.0                                            # weight 0: format is only measured
    assert combine(0.0, 1.0, weight=1.0).total == 1.0                                # a wrong answer can earn as much as
    assert combine(1.0, 0.0, weight=1.0).total == 1.0                                # a right one
    wrong = combine(0.0, 1.0, weight=1.0, needs_answer=True)                         # exercise 7.2
    assert wrong.total == 0.0 and wrong.format == 1.0
    assert combine(1.0, 1.0, weight=0.5, needs_answer=True).total == 1.5
