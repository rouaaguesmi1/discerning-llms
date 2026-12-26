"""Drills for chapter 6: from rewards to a loss.

Check your work with ``python study/drills/check.py advantages``. Add ``--hint`` when you are stuck.
"""
import torch


def advantages(rewards: torch.Tensor) -> torch.Tensor:
    """How much better each answer was than its group, measured in standard deviations. Shape (answers,).

    Add 0.0001 to the standard deviation, so that a group with equal rewards does not divide by zero.

        advantages(tensor([1.0, 0.0, 0.0, 0.0]))      gives    tensor([1.4997, -0.4999, -0.4999, -0.4999])
    """
    raise NotImplementedError


def policy_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """The number that the optimizer makes smaller.

    ``logprobs`` holds the log probability of each answer, ``advantages`` how good it was. Both have the shape (answers,). Good
    answers must become more likely, bad ones less likely. The gradient must flow through ``logprobs`` only.
    """
    raise NotImplementedError
