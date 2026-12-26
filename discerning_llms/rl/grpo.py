"""The losses of GRPO, one small function each (book sections 6.9, 7.4 and 7.5).

A loss is what the optimizer lowers. Its value is not a measure of quality: with normalized advantages it hovers around zero
whether the model improves or not. Watch rewards and accuracy instead.

Notation, always for the b answers of one group: ``new`` = sequence log probability under the model in training, ``old`` =
under the frozen model that wrote the answers, ``ref`` = under the model from before training.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .logprobs import AnswerScores

CLIP_RULES = ("printed", "older")
KL_KINDS = ("none", "sampled", "paper", "exact")


def policy_gradient_loss(new: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """−mean(advantage · log probability), the loss of chapter 6 (listing 6.14).

    Lowering it raises the probability of answers above the group average and lowers that of answers below it.
    """
    return -(advantages.detach() * new).mean()


def probability_ratio(new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    """How many times more likely the answer has become since it was sampled. 1 = unchanged. Shape (b,)."""
    return (new - old.detach()).exp()


def clipped_loss(new: torch.Tensor, old: torch.Tensor, advantages: torch.Tensor, clip: float, rule: str = "printed",
                 ) -> torch.Tensor:
    """−mean(min(ratio · advantage, clipped ratio · advantage)), section 7.4.

    Once an answer has moved further than ``clip`` allows, the clipped value is constant and gives no gradient, so there is
    nothing left to gain by moving further.

    "printed" takes the minimum for every answer, as the book prints it. "older" took the maximum for negative advantages.
    The published §7.4 training run used that rule.
    """
    advantages, ratio = advantages.detach(), probability_ratio(new, old)
    plain, limited = ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages
    if rule == "printed":
        kept = torch.minimum(plain, limited)
    elif rule == "older":
        kept = torch.where(advantages >= 0, torch.minimum(plain, limited), torch.maximum(plain, limited))
    else:
        raise ValueError(f"unknown clipping rule {rule!r}; choose from {CLIP_RULES}")
    return -kept.mean()


def sampled_kl(new: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """mean(log probability − reference log probability), the book's KL term (section 7.5).

    For answers sampled from the model itself, this value estimates how far the model has moved from the reference. Its
    gradient does something else: ``ref`` is a constant, so minimizing the term lowers the probability of every sampled
    answer, also when the model still equals the reference. See ``paper_kl`` and ``exact_kl``.
    """
    return (new - ref.detach()).mean()


def paper_kl(policy: AnswerScores, reference: AnswerScores) -> torch.Tensor:
    """The estimate in the paper that introduced GRPO (DeepSeekMath): r − log r − 1 with r = reference probability / new probability,
    for each sampled token, summed over each answer and averaged over the group.

    Like ``sampled_kl`` it needs only the sampled tokens. But no summand is ever negative, and each one is 0 when both models agree on
    the token. There the gradient, (1 − r) times that of the log probability, is 0 too, however the answers were sampled.
    """
    gap = reference.tokens.detach() - policy.tokens                                            # log r, and 0 outside the answers
    return (gap.exp() - gap - 1).sum(dim=-1).mean()


def exact_kl(policy: AnswerScores, reference: AnswerScores) -> torch.Tensor:
    """Ours: the KL divergence between both next-token distributions, summed over each answer, averaged over the group.

    Its expected value equals that of ``sampled_kl``, but the sum runs over the whole vocabulary instead of the one sampled
    token. The gradient is therefore zero when the model equals the reference, and it pulls a drifted model back.
    """
    if policy.distribution is None or reference.distribution is None:
        raise ValueError("exact_kl needs scores computed with keep_distribution=True")
    logp, logq = policy.distribution, reference.distribution.detach()
    per_token = (logp.exp() * (logp - logq)).sum(dim=-1)                                       # (b, n − 1), never negative
    return (per_token * policy.mask).sum(dim=-1).mean()


@dataclass(frozen=True)
class Loss:
    """The loss with its parts. Only ``total`` is used for the update."""

    total: torch.Tensor
    policy: torch.Tensor
    kl: torch.Tensor                         # already multiplied by its weight


def grpo_loss(policy: AnswerScores, advantages: torch.Tensor, *, old: torch.Tensor | None = None, clip: float | None = None,
              clip_rule: str = "printed", reference: AnswerScores | None = None, kl: str = "none", kl_weight: float = 0.0,
              ) -> Loss:
    """Policy loss plus weighted KL term. Without ``clip`` and ``kl`` this is the loss of chapter 6."""
    if clip is None:
        gain = policy_gradient_loss(policy.total, advantages)
    elif old is None:
        raise ValueError("clipping needs the log probabilities of the model that wrote the answers")
    else:
        gain = clipped_loss(policy.total, old, advantages, clip, clip_rule)
    if kl == "none":
        distance = gain.new_zeros(())
    elif kl not in KL_KINDS:
        raise ValueError(f"unknown KL term {kl!r}; choose from {KL_KINDS}")
    elif reference is None:
        raise ValueError("a KL term needs the scores of the reference model")
    else:
        distance = kl_weight * (sampled_kl(policy.total, reference.total) if kl == "sampled" else
                                paper_kl(policy, reference) if kl == "paper" else exact_kl(policy, reference))
    return Loss(gain + distance, gain, distance)
