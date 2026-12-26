"""Choosing by score, and spending a budget."""
import pytest

from discerning_llms.inference.best_of_n import SCORES, Candidate, best_of_n, within_budget


def candidate(answer, tokens=10, logprob=-5.0, text=None):
    return Candidate(text if text is not None else rf"\boxed{{{answer}}}", answer, tokens, logprob)


def test_the_highest_score_wins_and_the_first_wins_a_tie():
    options = [candidate("1", logprob=-8), candidate("2", logprob=-2), candidate("3", logprob=-2)]
    assert best_of_n(options, SCORES["logprob"]) == 1
    assert best_of_n(options[:1], SCORES["logprob"]) == 0
    with pytest.raises(ValueError, match="nothing"):
        best_of_n([], SCORES["rule"])


def test_confidence_is_an_average_per_token():
    short, long = candidate("1", tokens=2, logprob=-2.0), candidate("2", tokens=100, logprob=-20.0)
    assert short.confidence == -1.0 and long.confidence == -0.2
    assert best_of_n([short, long], SCORES["logprob"]) == 1, "the longer answer has the lower sum but the better mean"
    assert best_of_n([short, long], SCORES["shortest"]) == 0


def test_an_empty_answer_never_wins_by_confidence():
    """0 tokens and a sum of 0: a careless average gives the best possible value. This cost us 14 of 42 problems once."""
    empty = candidate("", tokens=0, logprob=0.0, text="")
    assert best_of_n([empty, candidate("5", tokens=10, logprob=-30.0)], SCORES["logprob"]) == 1
    assert best_of_n([empty, empty], SCORES["logprob"]) == 0


def test_rule_score_prefers_the_box():
    assert best_of_n([candidate("5", text="It is 5"), candidate("7")], SCORES["rule"]) == 1


def test_the_budget_limits_the_samples():
    source = [candidate(str(i), tokens=100) for i in range(10)]
    assert len(within_budget(source, token_budget=250, max_samples=10)) == 3, "the third one crosses the limit"
    assert len(within_budget(source, token_budget=1, max_samples=10)) == 1, "one answer is always needed"
    assert len(within_budget(source, token_budget=10**9, max_samples=4)) == 4


def test_easy_questions_stop_early():
    easy = [candidate("7", tokens=100) for _ in range(5)]
    assert len(within_budget(easy, token_budget=10**9, max_samples=5)) == 3
    assert len(within_budget(easy, token_budget=10**9, max_samples=5, stop_when_settled=False)) == 5


def test_answers_are_only_generated_when_needed():
    made = []

    def source():
        for i in range(5):
            made.append(i)
            yield candidate("7")
    within_budget(source(), token_budget=10**9, max_samples=5)
    assert made == [0, 1, 2]
