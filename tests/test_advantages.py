"""Advantages: values computed by hand, and groups without any signal."""
import pytest
import torch

from discerning_llms.rl.advantages import group_advantages, is_silent


def test_the_books_example():
    advantages = group_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert advantages.tolist() == pytest.approx([0.8659, 0.8659, -0.8659, -0.8659], abs=5e-5)


def test_a_rare_success_counts_more_than_a_common_one():
    rare = group_advantages(torch.tensor([1.0] + [0.0] * 7))
    common = group_advantages(torch.tensor([1.0] * 7 + [0.0]))
    # By hand: mean 1/8, sample standard deviation sqrt(1 · 7 / (8 · 7)) = 0.35355
    assert rare[0].item() == pytest.approx(0.875 / (0.353553 + 1e-4), abs=1e-4)
    assert common[0].item() == pytest.approx(0.125 / (0.353553 + 1e-4), abs=1e-4)


@pytest.mark.parametrize("value", [0.0, 1.0, 0.5])
def test_equal_rewards_teach_nothing(value):
    """Exercise 6.2. The small number in the denominator avoids 0 / 0."""
    rewards = torch.full((8,), value)
    assert is_silent(rewards) and group_advantages(rewards).tolist() == [0.0] * 8


def test_mean_is_zero_and_spread_is_one():
    rewards = torch.tensor([2.0, 0.0, 1.0, 1.0, 0.0])
    advantages = group_advantages(rewards)
    assert not is_silent(rewards)
    assert advantages.mean().item() == pytest.approx(0, abs=1e-6) and advantages.std().item() == pytest.approx(1, abs=1e-3)
    assert torch.allclose(group_advantages(3 * rewards + 5), advantages, atol=1e-3)          # the scale of a reward is lost


def test_groups_are_normalized_on_their_own():
    """An easy and a hard question: mixing them would call every answer to the easy question good."""
    easy, hard = torch.tensor([1.0, 1.0, 1.0, 0.0]), torch.tensor([0.0, 0.0, 0.0, 1.0])
    mixed = group_advantages(torch.cat([easy, hard]))
    assert mixed[0].item() > 0.9                                                      # looks like an achievement
    assert group_advantages(easy)[0].item() == pytest.approx(0.5, abs=1e-3)           # but was the normal case


def test_one_answer_cannot_be_compared():
    with pytest.raises(ValueError, match="at least two"):
        group_advantages(torch.tensor([1.0]))
