"""Reading a letter from an answer, and the ways it goes wrong."""
import pytest

from discerning_llms.evaluation.multiple_choice import LETTERS, any_letter, choice_prompt, letter_logprobs, option_scores, rotated, stated_letter
from discerning_llms.toy import ToyTokenizer, tiny_model


@pytest.mark.parametrize("text, printed, careful", [
    ("B", "B", "B"), (" b.", "B", None), ("B. 42", "B", "B"),
    ("The answer is B", "A", "B"),                                # the book's rule finds the a of "answer"
    ("Correct: C", "C", "C"), ("I think it is (D).", "D", "D"),
    ("Because 7 is prime", "B", None),                            # no letter was given at all
    ("A or B", "A", None), ("Answer: **C**", "A", "C"),
    ("The answer is a prime number", "A", None), ("answer: b.", "A", "B"), ("42", None, None), ("", None, None)])
def test_reading_letters(text, printed, careful):
    assert any_letter(text) == printed
    assert stated_letter(text) == careful


def test_the_last_announcement_counts():
    assert stated_letter("At first the answer is A. No, the answer is D") == "D"


def test_prompt_and_scores():
    prompt = choice_prompt("What is 2+2?", ["3", "4", "5", "6"])
    assert prompt.splitlines() == ["What is 2+2?", "A. 3", "B. 4", "C. 5", "D. 6", "Answer:"]
    scores = letter_logprobs(tiny_model(), ToyTokenizer(), prompt)
    assert list(scores) == list(LETTERS) and all(value < 0 for value in scores.values())


def test_options_turn_around():
    options = ["3", "4", "5", "6"]
    assert rotated(options, 1) == ["4", "5", "6", "3"] and rotated(options, 0) == options
    for by in range(4):                                       # position p of the turned list holds option (p + by) % 4
        assert [options[(position + by) % 4] for position in range(4)] == rotated(options, by)


def test_every_option_gets_a_score_of_its_own():
    scores = option_scores(tiny_model(), ToyTokenizer(), "2+2=", ["3", "4", "44"])
    assert len(scores) == 3 and scores[2].tokens == scores[1].tokens + 1
    assert all(score.total < 0 for score in scores)
