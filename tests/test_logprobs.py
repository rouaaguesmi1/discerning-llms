"""Log probabilities of answers: masking, padding, sums, entropy and gradients."""
import math

import pytest
import torch

from discerning_llms.inference.scoring import score_answer
from discerning_llms.rl.logprobs import pad_right, score_answers
from discerning_llms.rl.rollouts import Rollout


def rollout(prompt, answer):
    return Rollout(tuple(prompt), tuple(answer), "", True)


GROUP = [rollout([5, 6, 7], [8, 9]), rollout([5, 6, 7], [10, 11, 12, 13]), rollout([5, 6, 7], [])]


def test_mask_and_padding_by_hand():
    ids, mask = pad_right(GROUP, pad_id=0)
    assert ids.tolist() == [[5, 6, 7, 8, 9, 0, 0], [5, 6, 7, 10, 11, 12, 13], [5, 6, 7, 0, 0, 0, 0]]
    # Position 2 holds the last prompt token and predicts the first answer token.
    assert mask.int().tolist() == [[0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]


def test_sums_match_scoring_each_answer_alone(toy_model):
    scores = score_answers(toy_model, GROUP)
    for row, one in enumerate(GROUP):
        alone = score_answer(toy_model, one.prompt_ids, one.answer_ids)
        assert scores.total[row].item() == pytest.approx(alone.total, abs=1e-5)
        assert scores.lengths[row].item() == alone.tokens


def test_padding_does_not_leak_into_the_scores(toy_model):
    alone, together = score_answers(toy_model, GROUP[:1]), score_answers(toy_model, GROUP)
    assert torch.allclose(alone.tokens[0], together.tokens[0, :alone.tokens.shape[1]], atol=1e-6)
    other_padding = score_answers(toy_model, GROUP, pad_id=42)
    assert torch.allclose(together.total, other_padding.total, atol=1e-6)


def test_prompts_of_different_length_fit_into_one_batch(toy_model):
    mixed = [rollout([5], [8, 9, 10]), rollout([5, 6, 7, 8], [9])]
    scores = score_answers(toy_model, mixed)
    assert scores.lengths.tolist() == [3, 1]
    for row, one in enumerate(mixed):
        assert scores.total[row].item() == pytest.approx(score_answers(toy_model, [one]).total.item(), abs=1e-5)


def test_entropy_by_hand():
    """The seven scores of the book's example: 1.3700 out of at most ln 7 = 1.9459."""
    row = torch.tensor([0.6667, -2.0, 1.3333, 0.0, -0.6667, 2.0, -1.3333])

    class Fixed(torch.nn.Module):
        def __init__(self, scores):
            super().__init__()
            self.scores = torch.nn.Parameter(scores)

        def forward(self, ids):
            return self.scores.expand(*ids.shape, -1)

    one = [rollout([0], [5, 2])]
    assert score_answers(Fixed(row), one).mean_entropy.item() == pytest.approx(1.3700, abs=5e-5)
    assert score_answers(Fixed(torch.zeros(7)), one).mean_entropy.item() == pytest.approx(math.log(7))


def test_entropy_is_bounded_and_an_empty_answer_has_none(toy_model):
    scores = score_answers(toy_model, GROUP)
    assert (scores.mean_entropy <= math.log(toy_model.cfg.vocab_size) + 1e-6).all()
    assert scores.mean_entropy[2].item() == 0.0 and scores.total[2].item() == 0.0


def test_gradients_come_from_answer_tokens_only(toy_model):
    ids, mask = pad_right(GROUP)
    logits = toy_model(ids).detach().requires_grad_(True)
    chosen = logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0] * mask
    chosen.sum().backward()
    touched = logits.grad.abs().sum(dim=-1) > 0
    assert torch.equal(touched[:, :-1], mask) and not touched[:, -1].any()
    toy_model.zero_grad(set_to_none=True)
    scores = score_answers(toy_model, GROUP)
    assert scores.tokens.requires_grad and not scores.entropy.requires_grad
    scores.total.sum().backward()
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in toy_model.parameters())
    toy_model.zero_grad(set_to_none=True)


def test_an_empty_prompt_is_refused(toy_model):
    with pytest.raises(ValueError, match="prompt"):
        score_answers(toy_model, [rollout([], [1, 2])])
