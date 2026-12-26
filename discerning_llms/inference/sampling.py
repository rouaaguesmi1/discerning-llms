"""From scores to a token: temperature, top-p and the random draw (book sections 4.4 and 4.5).

    scores → divide by the temperature → softmax → drop the unlikely tail → renormalize → draw

Every random draw uses a number from a named stream (see ``UniformStream``). An answer therefore depends on its own seed,
not on which other answers happen to be generated in the same batch.
"""
from __future__ import annotations

import hashlib

import torch

from ..config import GenerationConfig
from ..models.generation import Sampler, greedy


def scale_by_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide the scores. Below 1 the favourite gets stronger, above 1 the others catch up. The order never changes."""
    if temperature <= 0:
        raise ValueError("the temperature must be positive; for greedy decoding take the highest score instead")
    return logits / temperature


def top_p_mask(sorted_probs: torch.Tensor, top_p: float, rule: str = "printed") -> torch.Tensor:
    """Which tokens stay, for probabilities sorted from high to low. Shape (b, vocab), True = keep.

    "printed": keep a token while the mass *before* it is below p. The token that crosses the limit stays. This is the
    rule the book prints.
    "older": keep a token while the mass *including* it is at most p. The token that crosses the limit goes. The code used
    this rule until February 2026, after most of the book's tables were published.
    Both keep at least one token.
    """
    including = sorted_probs.cumsum(dim=-1)
    if rule == "printed":
        keep = including - sorted_probs < top_p
    elif rule == "older":
        keep = including <= top_p
    else:
        raise ValueError(f"unknown top-p rule {rule!r}")
    keep[..., 0] = True
    return keep


def _largest_first(probs: torch.Tensor, top_p: float, first: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Probabilities from high to low, and their token IDs, at least as many as top-p can need.

    Sorting a vocabulary of 150,000 tokens is slower than the model itself on a small GPU, and the likely tokens are few. So
    look at the largest ones first, and sort everything only when they do not reach p.
    """
    if probs.shape[-1] > first:
        ordered, index = probs.topk(first, dim=-1)
        if bool((ordered.cumsum(dim=-1)[..., -1] > top_p).all()):
            return ordered, index
    return probs.sort(dim=-1, descending=True)


def top_p_filter(probs: torch.Tensor, top_p: float, rule: str = "printed") -> torch.Tensor:
    """Set the unlikely tail to zero and rescale the rest to sum to 1. Token order is unchanged. Shape (b, vocab)."""
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be above 0 and at most 1")
    if top_p == 1:
        return probs
    ordered, index = _largest_first(probs, top_p)
    kept = ordered * top_p_mask(ordered, top_p, rule)
    kept = kept / kept.sum(dim=-1, keepdim=True)
    return torch.zeros_like(probs).scatter(-1, index, kept)


def draw(probs: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    """Pick one token per row. ``uniform`` holds one number from [0, 1) per row.

    Lay the probabilities end to end on a line from 0 to 1 and take the token that covers the number. Likely tokens cover
    more of the line, so they are hit more often.
    """
    edges = probs.cumsum(dim=-1)
    target = (uniform * edges[..., -1])[:, None]                       # the sum can be 0.9999999, so scale to it
    return torch.searchsorted(edges, target, right=True).squeeze(-1).clamp_max(probs.shape[-1] - 1)


def next_token_probs(logits: torch.Tensor, config: GenerationConfig) -> torch.Tensor:
    """The distribution that is sampled from, computed in 32 bits. Shape (b, vocab)."""
    probs = torch.softmax(scale_by_temperature(logits.float(), config.temperature), dim=-1)
    return top_p_filter(probs, config.top_p, config.top_p_rule)


class UniformStream:
    """The random numbers of one answer, fixed by (seed, problem, sample)."""

    def __init__(self, seed: int, *names: int | str) -> None:
        key = "/".join(str(part) for part in (seed, *names)).encode()
        number = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") >> 1
        self._generator = torch.Generator().manual_seed(number)
        self._values = torch.empty(0)

    def __getitem__(self, step: int) -> float:
        while step >= len(self._values):
            self._values = torch.cat([self._values, torch.rand(256, generator=self._generator)])
        return float(self._values[step])


def make_sampler(config: GenerationConfig, *names: int | str) -> Sampler:
    """A sampler for ``generate``. With temperature 0 it is greedy, otherwise it uses its own random stream."""
    if config.greedy:
        return greedy
    stream, step = UniformStream(config.seed, *names), 0

    def sample(logits: torch.Tensor) -> torch.Tensor:
        nonlocal step
        uniform = torch.tensor([stream[step]], device=logits.device)
        step += 1
        return draw(next_token_probs(logits, config), uniform)

    return sample
