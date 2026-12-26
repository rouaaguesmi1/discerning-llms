"""Drills for chapter 4: draw from the likely tokens, and vote.

Check your work with ``python study/drills/check.py top_p``. Add ``--hint`` when you are stuck.
"""
import torch


def top_p(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the most likely tokens until their probabilities reach ``p``. Set all others to 0 and make the sum 1 again.

    ``probs`` has shape (vocabulary,). The token that crosses the border stays, as printed in the book. Every token keeps its
    place in the result.

        top_p(tensor([0.05, 0.50, 0.15, 0.30]), 0.7)      gives    tensor([0.000, 0.625, 0.000, 0.375])
    """
    raise NotImplementedError


def majority(answers: list[str | None]) -> str | None:
    """The answer with the most votes.

    None means that a sample has no answer, and it does not vote. After a tie, the answer that appeared first wins. Without any
    vote the result is None.
    """
    raise NotImplementedError
