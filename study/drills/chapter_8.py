"""Drills for chapter 8: learn from the answers of a teacher.

Check your work with ``python study/drills/check.py distillation_loss``. Add ``--hint`` when you are stuck.
"""
import torch


def distillation_loss(scores: torch.Tensor, ids: torch.Tensor, prompt_length: int) -> torch.Tensor:
    """The cross-entropy of one training example, averaged over the tokens of the teacher's answer.

    ``ids`` has shape (n,): first the prompt with ``prompt_length`` tokens, then the answer. ``scores`` has shape
    (n, vocabulary): what the student says at each of these positions, before softmax. The prompt does not count. Return one
    number.
    """
    raise NotImplementedError


def keep_short(examples: list[tuple[int, str]], limit: int) -> tuple[list[str], float]:
    """Drop the examples that are longer than ``limit`` tokens, and say what this costs.

    Every example is a pair of its length in tokens and its name. Return the names that stay, and the share of all **tokens**
    that is thrown away.

        keep_short([(100, "a"), (900, "b")], 500)      gives    (["a"], 0.9)
    """
    raise NotImplementedError
