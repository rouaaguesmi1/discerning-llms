"""Rule-based scores and log probabilities, checked by hand and against a separate calculation."""
import math

import pytest
import torch

from discerning_llms.inference.scoring import SequenceScore, rule_score, score_answer, token_logprobs


def test_format_points():
    boxed, number, prose = rule_score(r"\boxed{5}"), rule_score("5 it is.."), rule_score("no idea..")
    assert boxed - number == pytest.approx(1.0) and number - prose == pytest.approx(1.0)
    assert boxed == pytest.approx(2.0 + 1.5 * math.exp(-9 / 500))


def test_the_bonus_shrinks_with_length():
    scores = [rule_score(r"\boxed{5}" + "x" * n) for n in (0, 100, 1000, 10_000)]
    assert scores == sorted(scores, reverse=True) and scores[-1] == pytest.approx(2.0, abs=1e-6)


def test_a_wrong_but_well_formatted_answer_scores_high():
    """The rule never sees the reference, so it cannot reward correctness."""
    assert rule_score(r"2+2=\boxed{5}") > rule_score("Adding both numbers step by step, the sum is 4.")


def test_an_empty_box_is_not_a_boxed_answer():
    assert rule_score(r"\boxed{}") == pytest.approx(1.5 * math.exp(-8 / 500))


def test_the_five_token_example():
    values = [-9.6875, -0.7695, -4.0938, -0.3008, -1.7812]
    score = SequenceScore(sum(values), 5)
    assert score.total == pytest.approx(-16.6328) and score.mean == pytest.approx(-3.32656)
    assert score.perplexity == pytest.approx(math.exp(3.32656))
    in_bfloat16 = torch.tensor(values, dtype=torch.bfloat16).sum().item()
    assert in_bfloat16 == -16.625, "16-bit addition gives the value that the book prints"


def test_products_underflow_and_sums_do_not():
    assert math.prod([1e-3] * 200) == 0.0
    assert sum([math.log(1e-3)] * 200) == pytest.approx(-1381.55, abs=0.01)


def test_each_token_is_scored_from_the_position_before_it(toy_model):
    ids = [5, 17, 3, 44, 8]
    result = token_logprobs(toy_model, ids)
    assert result.shape == (4,)
    for position in range(1, 5):
        with torch.inference_mode():
            alone = toy_model(torch.tensor([ids[:position]]))[0, -1].log_softmax(-1)[ids[position]]
        assert result[position - 1].item() == pytest.approx(alone.item(), abs=1e-5)


def test_reading_in_pieces_changes_nothing(toy_model):
    ids = [3 + number % 40 for number in range(23)]
    whole = token_logprobs(toy_model, ids, piece=100)
    assert whole.shape == (22,)
    for piece in (1, 5, 11, 22):
        assert torch.allclose(token_logprobs(toy_model, ids, piece=piece), whole, atol=1e-5)


def test_prompt_tokens_do_not_count(toy_model):
    prompt, answer = [5, 17, 3], [44, 8]
    score = score_answer(toy_model, prompt, answer)
    assert score.tokens == 2
    assert score.total == pytest.approx(token_logprobs(toy_model, prompt + answer)[2:].sum().item(), abs=1e-5)


def test_probabilities_multiply_along_the_sequence(toy_model):
    whole = score_answer(toy_model, [5], [17, 3, 44])
    first, rest = score_answer(toy_model, [5], [17]), score_answer(toy_model, [5, 17], [3, 44])
    assert whole.total == pytest.approx(first.total + rest.total, abs=1e-5)


def test_empty_inputs(toy_model):
    assert score_answer(toy_model, [5], []) == SequenceScore(0.0, 0)
    assert score_answer(toy_model, [5], []).mean == -math.inf, "an empty answer never beats a real one"
    with pytest.raises(ValueError, match="prompt"):
        score_answer(toy_model, [], [5])
