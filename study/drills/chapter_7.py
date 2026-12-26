"""Drills for chapter 7: a limit for the changes, and a reward for the format.

Check your work with ``python study/drills/check.py clipped_loss``. Add ``--hint`` when you are stuck.
"""
import torch


def clipped_loss(new: torch.Tensor, old: torch.Tensor, advantages: torch.Tensor, clip: float) -> torch.Tensor:
    """The policy loss with a clipped ratio, as the book prints it.

    ``new`` and ``old`` are the log probabilities of the answers under the model in training and under the frozen model that
    wrote them. The ratio says how many times more likely an answer has become. Nothing is gained by moving it out of the range
    from 1 − ``clip`` to 1 + ``clip``. The gradient must flow through ``new`` only.
    """
    raise NotImplementedError


def format_reward(ids: list[int], start: int, end: int) -> float:
    """1.0 when the first ``<think>`` stands before the first ``</think>``, otherwise 0.0.

    ``ids`` are the tokens of the answer, ``start`` and ``end`` the IDs of the two marks.
    """
    raise NotImplementedError
