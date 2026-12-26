"""How likely the model finds the tokens of an answer (book section 6.8).

    scores (b, n, vocab) → log softmax → pick the next token's value (b, n − 1) → mask the prompt and the padding → sum (b,)

Three quantities that are easy to confuse:

* token log probability: one number per token, never above 0;
* sequence log probability: their sum, the log of the probability of the whole answer. GRPO uses this one;
* mean log probability: the sum divided by the length, used as a confidence score in chapter 5.

All of them describe the model at temperature 1 without top-p, although the answers are sampled with both.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .rollouts import Rollout


def pad_right(rollouts: Sequence[Rollout], pad_id: int = 0, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (token IDs (b, n), mask (b, n − 1)) for answers of different length.

    Position i predicts token i + 1. The mask is True where that next token belongs to the answer, so it starts one position
    before the answer. Padding stands on the right. A model that only looks back never sees it, so no attention mask is needed.
    """
    longest = max(len(r.ids) for r in rollouts)
    ids = torch.tensor([list(r.ids) + [pad_id] * (longest - len(r.ids)) for r in rollouts], device=device)
    position = torch.arange(longest - 1, device=device)
    begin = torch.tensor([len(r.prompt_ids) - 1 for r in rollouts], device=device)[:, None]
    end = torch.tensor([len(r.ids) - 1 for r in rollouts], device=device)[:, None]
    return ids, (position >= begin) & (position < end)


@dataclass(frozen=True)
class AnswerScores:
    """Scores of several answers. Values outside the answers are 0. Shapes: b = answers, n = tokens."""

    tokens: torch.Tensor                     # (b, n − 1) log probability of every answer token
    mask: torch.Tensor                       # (b, n − 1)
    entropy: torch.Tensor                    # (b, n − 1) uncertainty of the model before each token, without gradient
    distribution: torch.Tensor | None = None                  # (b, n − 1, vocab) log probabilities of all tokens, on request

    @property
    def total(self) -> torch.Tensor:
        """Sequence log probability. Shape (b,)."""
        return self.tokens.sum(dim=-1)

    @property
    def lengths(self) -> torch.Tensor:
        return self.mask.sum(dim=-1)

    @property
    def mean_entropy(self) -> torch.Tensor:
        """Average per answer token, 0 for an empty answer. Shape (b,)."""
        return self.entropy.sum(dim=-1) / self.lengths.clamp_min(1)


def score_answers(model, rollouts: Sequence[Rollout], pad_id: int = 0, *, keep_distribution: bool = False) -> AnswerScores:
    """Score every answer token. Gradients flow through ``tokens`` and ``distribution`` unless they are switched off outside."""
    if not all(rollout.prompt_ids for rollout in rollouts):
        raise ValueError("the first token has no prediction, so the prompt must not be empty")
    ids, mask = pad_right(rollouts, pad_id, next(model.parameters()).device)
    logprobs = model(ids)[:, :-1].float().log_softmax(dim=-1)                                  # (b, n − 1, vocab)
    chosen = logprobs.gather(-1, ids[:, 1:, None])[..., 0]                                     # (b, n − 1)
    with torch.no_grad():
        entropy = -(logprobs.exp() * logprobs).sum(dim=-1)
    return AnswerScores(chosen * mask, mask, entropy * mask, logprobs if keep_distribution else None)
