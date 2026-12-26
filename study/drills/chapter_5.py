"""Drills for chapter 5: how likely is an answer, and when does a revision replace it?

Check your work with ``python study/drills/check.py answer_logprob``. Add ``--hint`` when you are stuck.
"""
from collections.abc import Callable

import torch


def answer_logprob(scores: torch.Tensor, ids: torch.Tensor, prompt_length: int) -> torch.Tensor:
    """The log probability of a whole answer.

    ``ids`` has shape (n,): first the prompt with ``prompt_length`` tokens, then the answer. ``scores`` has shape
    (n, vocabulary): what the model says at each of these positions, before softmax. Return one number.
    """
    raise NotImplementedError


def refine(draft: str, revise: Callable[[str], str], score: Callable[[str], float], rounds: int) -> str:
    """Improve an answer over several rounds.

    In each round, ``revise(answer)`` proposes a new version of the current answer. The proposal replaces the current answer when
    its score is not lower. Return the answer that is left at the end.
    """
    raise NotImplementedError
