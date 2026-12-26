"""Advantages: how much better an answer was than the other answers to the same question (book section 6.7)."""
from __future__ import annotations

import torch

EPS = 1e-4


def group_advantages(rewards: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """(reward − mean of the group) / (standard deviation of the group + eps). Shape (rollouts,).

    The advantages of a group add up to zero: good answers become more likely at the expense of the others. When all rewards
    are equal, every advantage is zero and the group teaches nothing. The standard deviation divides by n − 1.
    """
    if rewards.dim() != 1 or len(rewards) < 2:
        raise ValueError("advantages compare answers, so a group needs at least two rollouts")
    return (rewards - rewards.mean()) / (rewards.std() + eps)


def is_silent(rewards: torch.Tensor) -> bool:
    """True when all rewards are equal, so that the group carries no learning signal."""
    return bool((rewards == rewards[0]).all())
