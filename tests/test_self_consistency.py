"""Votes, ties, missing answers and early stopping."""
import pytest

from discerning_llms.inference.self_consistency import settled, vote


def test_the_most_common_answer_wins():
    result = vote(["7", "5", "7", "3", "7"])
    assert (result.answer, result.index, result.agreement) == ("7", 0, 0.6)
    assert result.counts == {"7": 3, "5": 1, "3": 1} and result.tied == ("7",)


def test_ties():
    answers = ["4", "9", "9", "4", "1"]
    assert vote(answers).answer == "4", "the first one that appeared"
    assert vote(answers, tie="none").answer is None and vote(answers, tie="none").tied == ("4", "9")
    best = vote(answers, tie="score", scores=[0.1, 0.2, 0.9, 0.3, 5.0])
    assert (best.answer, best.index) == ("9", 2), "the high score of the loser with one vote must not count"


def test_samples_without_an_answer_do_not_vote_but_lower_the_agreement():
    result = vote(["", "", "8"])
    assert result.answer == "8" and result.agreement == pytest.approx(1 / 3)
    assert vote(["", ""]).answer is None and vote([]).answer is None


def test_one_sample_is_its_own_majority():
    assert vote(["8"]).answer == "8"


def test_spellings_can_share_a_vote():
    answers = ["3", r"\frac{1}{2}", r"\dfrac{1}{2}", "3", r"$\frac{1}{2}$"]
    assert vote(answers).answer == "3", "the book counts the spellings separately"
    assert vote(answers, group="spelling").answer == r"\frac{1}{2}"


@pytest.mark.parametrize("answers, total, expected", [
    (["1", "1"], 3, True), (["1", "2"], 3, False), (["1", "1", "2"], 5, False), (["1", "1", "1", "2"], 5, True),
    ([], 3, False), (["", ""], 3, False), (["1", "2", "3"], 3, True), (["1"], 1, True)])
def test_early_stop(answers, total, expected):
    assert settled(answers, total) is expected


def test_early_stop_never_changes_the_winner():
    from itertools import product
    for answers in product("ab", "ab", "abc", "abc", "ab"):
        for seen in range(1, 6):
            if settled(answers[:seen], 5):
                assert vote(answers[:seen]).answer == vote(answers).answer
                break


def test_wrong_options():
    with pytest.raises(ValueError, match="tie"):
        vote(["1"], tie="random")
    with pytest.raises(ValueError, match="one score per answer"):
        vote(["1", "2"], tie="score", scores=[1.0])
