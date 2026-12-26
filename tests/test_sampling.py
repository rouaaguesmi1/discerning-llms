"""Temperature, top-p and the random draw, checked with numbers that can be verified by hand."""
import math

import pytest
import torch

from discerning_llms.config import GenerationConfig
from discerning_llms.inference.sampling import (
    UniformStream, draw, make_sampler, next_token_probs, scale_by_temperature, top_p_filter, top_p_mask)

PROBS = torch.tensor([[0.5, 0.3, 0.15, 0.05]])


def test_temperature_by_hand():
    logits = torch.tensor([[2.0, 1.0]])
    for temperature, expected in ((1.0, 0.731), (0.5, 0.881), (2.0, 0.622)):
        favourite = torch.softmax(scale_by_temperature(logits, temperature), -1)[0, 0]
        assert math.isclose(favourite, expected, abs_tol=5e-4)


def test_temperature_never_changes_the_order():
    logits = torch.randn(4, 50)
    for temperature in (0.1, 0.7, 1.0, 3.0):
        assert torch.equal(scale_by_temperature(logits, temperature).argsort(-1), logits.argsort(-1))


@pytest.mark.parametrize("wrong", [0.0, -1.0])
def test_temperature_must_be_positive(wrong):
    with pytest.raises(ValueError, match="greedy"):
        scale_by_temperature(torch.zeros(1, 2), wrong)


@pytest.mark.parametrize("top_p, printed, older", [
    (0.40, [1, 0, 0, 0], [1, 0, 0, 0]),        # both keep one token, even though 0.5 is above p
    (0.60, [1, 1, 0, 0], [1, 0, 0, 0]),        # the crossing token stays under the printed rule only
    (0.90, [1, 1, 1, 0], [1, 1, 0, 0]),
    (0.99, [1, 1, 1, 1], [1, 1, 1, 0]),
])
def test_the_two_top_p_rules(top_p, printed, older):
    assert top_p_mask(PROBS, top_p, "printed").int().tolist() == [printed]
    assert top_p_mask(PROBS, top_p, "older").int().tolist() == [older]


def test_top_p_keeps_the_token_order_and_sums_to_one():
    shuffled = PROBS[:, [2, 0, 3, 1]]
    kept = top_p_filter(shuffled, 0.6)
    assert torch.allclose(kept, torch.tensor([[0.0, 0.625, 0.0, 0.375]]))
    many = torch.softmax(torch.randn(6, 200) * 3, -1)
    assert torch.allclose(top_p_filter(many, 0.8).sum(-1), torch.ones(6), atol=1e-5)
    assert top_p_filter(many, 1.0) is many


@pytest.mark.parametrize("wrong", [0.0, -0.5, 1.5])
def test_impossible_limits_are_refused(wrong):
    with pytest.raises(ValueError, match="top_p"):
        top_p_filter(PROBS, wrong)
    with pytest.raises(ValueError, match="rule"):
        top_p_mask(PROBS, 0.5, "nucleus")


def test_draw_covers_the_line_from_zero_to_one():
    uniform = torch.tensor([0.0, 0.49, 0.51, 0.79, 0.81, 0.94, 0.96, 0.999999])
    assert draw(PROBS.expand(8, -1), uniform).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_a_token_with_probability_zero_is_never_drawn():
    probs = torch.tensor([[0.0, 0.6, 0.0, 0.4, 0.0]])
    uniform = torch.linspace(0, 0.9999999, 2001)
    assert set(draw(probs.expand(2001, -1), uniform).tolist()) == {1, 3}


def test_frequencies_match_the_probabilities():
    n = 20_000
    stream = UniformStream(0, "frequency")
    uniform = torch.tensor([stream[i] for i in range(n)])
    counts = torch.bincount(draw(PROBS.expand(n, -1), uniform), minlength=4) / n
    assert torch.allclose(counts, PROBS[0], atol=4 * math.sqrt(0.25 / n))


def test_streams_depend_on_seed_problem_and_sample_only():
    def first(*names):
        stream = UniformStream(*names)
        return [stream[i] for i in range(5)]
    base = first(0, 3, 1)
    torch.manual_seed(99)
    assert first(0, 3, 1) == base
    assert len({tuple(first(*names)) for names in ((0, 3, 1), (1, 3, 1), (0, 4, 1), (0, 3, 2), (0, 31), (0, "3/1x"))}) == 6
    long = UniformStream(0, 3, 1)
    assert long[700] == long[700] and long[0] == base[0], "asking for a later number must not change earlier ones"


def test_sampling_with_low_temperature_is_nearly_greedy():
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    probs = next_token_probs(logits, GenerationConfig(temperature=0.05))
    assert probs[0, 1] > 0.999999


def test_half_precision_scores_are_sampled_in_full_precision():
    logits = (torch.randn(1, 1000) * 4).to(torch.bfloat16)
    probs = next_token_probs(logits, GenerationConfig(temperature=0.9, top_p=0.9))
    assert probs.dtype == torch.float32 and math.isclose(probs.sum(), 1.0, abs_tol=1e-5)


def test_temperature_zero_is_greedy():
    sampler = make_sampler(GenerationConfig(temperature=0.0))
    assert sampler(torch.tensor([[1.0, 5.0, 2.0]])).tolist() == [1]


@pytest.mark.parametrize("sharpness", [0.05, 3.0])
@pytest.mark.parametrize("rule", ["printed", "older"])
def test_the_shortcut_for_large_vocabularies_changes_nothing(sharpness, rule, monkeypatch):
    """Sharp distributions take the shortcut, flat ones need the full sort. Both give the same result as sorting everything."""
    scores = torch.randn(3, 20_000, generator=torch.Generator().manual_seed(0)) * sharpness
    probs = scores.softmax(dim=-1)
    enough = (probs.topk(4096).values.sum(-1) > 0.9).all().item()
    assert enough == (sharpness == 3.0)
    fast = top_p_filter(probs, 0.9, rule)
    monkeypatch.setattr("discerning_llms.inference.sampling._largest_first", lambda p, _: p.sort(dim=-1, descending=True))
    assert torch.equal(fast > 0, top_p_filter(probs, 0.9, rule) > 0)
    assert torch.allclose(fast, top_p_filter(probs, 0.9, rule), atol=1e-6)
