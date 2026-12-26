"""Give a response a number (book sections 5.3 to 5.6).

Two scores with different meanings:

* ``rule_score`` looks at the format: is there a box, is the answer short?
* ``score_answer`` asks the model how likely it finds the text. This is confidence, not correctness.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ..evaluation.parsing import extract


def rule_score(response: str, *, boxed: float = 2.0, number: float = 1.0, brevity: float = 1.5, scale: float = 500.0) -> float:
    """The book's rule-based score: 2 points for a boxed answer, 1 for a bare number, and up to 1.5 for being short.

    The bonus falls with the number of characters: 1.5 · exp(−characters / 500). It never looks at the correct answer.
    """
    found = extract(response, "number_only")
    points = boxed if found.how == "box" else number if found.how == "last number" else 0.0
    return points + brevity * math.exp(-len(response) / scale)


@dataclass(frozen=True)
class SequenceScore:
    """Log probability of a piece of text, given everything before it."""

    total: float                 # sum of the token log probabilities = log of the joint probability
    tokens: int

    @property
    def mean(self) -> float:
        """Average per token. The sum always punishes long answers, the mean does not. This is the book's confidence score.

        A text without tokens has no average. It gets −∞, so that it never wins. With 0, the best value there is, best-of-N would
        choose the empty answer whenever there is one.
        """
        return self.total / self.tokens if self.tokens else -math.inf

    @property
    def perplexity(self) -> float:
        """exp(−mean). 1 means that every token was certain."""
        return math.exp(-self.mean) if self.tokens else math.inf


@torch.inference_mode()
def token_logprobs(model, token_ids: Sequence[int], piece: int = 256) -> torch.Tensor:
    """log p(token | all earlier tokens) for every token but the first. Shape (n − 1,).

    The scores at position i describe token i + 1, so inputs and targets are shifted by one. Every position has a score for
    each of the 151,936 tokens of the vocabulary: 0.6 MB per position, 1.4 GB for a long answer. So the text is read in pieces,
    and only the scores of the tokens that really follow are kept.
    """
    ids = torch.tensor([list(token_ids)], device=next(model.parameters()).device)
    cache, found = model.new_cache(), []
    for inputs, targets in zip(ids[:, :-1].split(piece, dim=1), ids[:, 1:].split(piece, dim=1)):
        logprobs = model(inputs, cache)[0].float().log_softmax(dim=-1)         # (piece, vocab)
        found.append(logprobs.gather(-1, targets[0, :, None])[:, 0])
    return torch.cat(found)


def score_answer(model, prompt_ids: Sequence[int], answer_ids: Sequence[int]) -> SequenceScore:
    """How likely the model finds the answer after the prompt. Prompt tokens do not count."""
    if not prompt_ids:
        raise ValueError("the first token has no prediction, so the prompt must not be empty")
    if not answer_ids:
        return SequenceScore(0.0, 0)
    logprobs = token_logprobs(model, [*prompt_ids, *answer_ids])[len(prompt_ids) - 1:]
    return SequenceScore(float(logprobs.sum()), len(answer_ids))
