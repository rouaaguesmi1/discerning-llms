"""Drills for chapter 2: the loop that writes text.

``model(batch)`` takes token IDs of shape (1, n) and returns scores of shape (1, n, vocabulary). The scores at the last position
belong to the token that comes next.

Check your work with ``python study/drills/check.py greedy``. Add ``--hint`` when you are stuck.
"""
import torch


def greedy(model, ids: list[int], limit: int, stop: int) -> list[int]:
    """Continue the text, always with the token that has the highest score.

    ``ids`` is the prompt. The answer ends at the token ``stop``, which is not part of the result, or after ``limit`` tokens.
    Return only the new token IDs. In this version, the model reads the whole text again for every new token.
    """
    raise NotImplementedError


def greedy_cached(model, ids: list[int], limit: int, stop: int) -> list[int]:
    """The same result, but the model reads every token only once.

    ``cache = model.new_cache()`` gives an empty cache. ``model(batch, cache)`` reads the tokens of ``batch``, adds them to the
    cache, and returns scores for these tokens only.
    """
    raise NotImplementedError
