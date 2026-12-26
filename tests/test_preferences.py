"""Ratings from votes and grades from judges."""
import random

import pytest

from discerning_llms.evaluation.preferences import bradley_terry, elo_ratings, judge_report, ollama_models, parse_grade, rubric_prompt

VOTES = [("a", "b"), ("a", "c"), ("b", "c"), ("a", "b"), ("c", "b"), ("a", "c")]


def test_the_first_vote_moves_half_of_k():
    assert elo_ratings([("a", "b")]) == {"a": 1016.0, "b": 984.0}


def test_elo_points_only_move():
    ratings = elo_ratings(VOTES)
    assert sum(ratings.values()) == pytest.approx(3000)
    assert max(ratings, key=ratings.get) == "a"


def test_the_order_of_votes_matters_for_elo_only():
    shuffled = random.Random(1).sample(VOTES, len(VOTES))
    assert elo_ratings(shuffled) != pytest.approx(elo_ratings(VOTES), abs=0.1)
    assert bradley_terry(shuffled) == pytest.approx(bradley_terry(VOTES))


def test_bradley_terry_finds_the_true_odds():
    votes = [("strong", "weak")] * 3000 + [("weak", "strong")] * 1000
    ratings = bradley_terry(votes)
    assert ratings["strong"] - ratings["weak"] == pytest.approx(400 * 0.4771, abs=1)                # 3 to 1 is log10(3) = 0.4771


def test_bradley_terry_ratings_have_a_fixed_average():
    votes = [("a", "b")] * 70 + [("b", "a")] * 30 + [("b", "c")] * 60 + [("c", "b")] * 40 + [("a", "c")] * 80 + [("c", "a")] * 20
    ratings = bradley_terry(votes)
    assert sum(ratings.values()) == pytest.approx(3000)
    assert bradley_terry(votes, steps=60) == pytest.approx(ratings, abs=0.5)                       # it settles quickly
    chance = lambda a, b: 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))                        # noqa: E731
    assert 100 * (chance("a", "b") + chance("a", "c")) == pytest.approx(150, abs=0.5)              # expected wins equal real wins


def test_a_player_without_a_loss_stays_finite():
    assert bradley_terry([("a", "b")] * 5)["a"] < 2000


@pytest.mark.parametrize("reply, grade", [("4", 4), ("Grade: 5", 5), ("The score is **2**.", 2), ("Good answer.", None), ("Between 3 and 4", None),
                                          ("Grade: 9", None), ("3.5", None), ("Score: 4. It covers 2 of 3 points.", 4),
                                          ("4/5", 4), ("I give it 2 out of 5.", 2), ("On a scale from 1 to 5, a 4.", None), ("8/5", None), ("4/50", None)])
def test_unclear_grades_are_reported(reply, grade):
    assert parse_grade(reply) == grade


def test_rubric_prompt_and_missing_server():
    assert "Reply with one digit" in rubric_prompt("Add 2 and 2.", "4", "Four")
    assert ollama_models("http://localhost:9") is None


def test_a_rubric_without_reference_does_not_give_the_answer_away():
    blind = rubric_prompt("Add 2 and 2.", None, "Five")
    assert "Reference" not in blind and "Five" in blind and blind.endswith("Grade:")


def test_the_mistakes_of_a_judge_are_counted():
    report = judge_report([5, 4, 2, 5, 1, None], [True, True, True, False, False, False])
    assert report["grades"] == {"right": [0, 1, 0, 1, 1], "wrong": [1, 0, 0, 0, 1]}
    assert report["unclear_replies"] == 1 and report["agreement"] == pytest.approx(3 / 5)
    assert report["wrong_but_praised"] == pytest.approx(1 / 2) and report["right_but_blamed"] == pytest.approx(1 / 3)
    assert report["ranking_quality"] == pytest.approx((0.5 + 1 + 0 + 1 + 0 + 1) / 6)
    assert judge_report([None], [True])["agreement"] is None
