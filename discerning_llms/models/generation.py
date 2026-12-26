"""One token at a time: the loop behind every answer in this project.

    prompt → scores for the next token → choose one → append it → repeat until the stop token or the limit
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch

Sampler = Callable[[torch.Tensor], torch.Tensor]             # scores (b, vocab) → token IDs (b,)


def greedy(logits: torch.Tensor) -> torch.Tensor:
    """Always take the highest score. The same prompt gives the same answer."""
    return logits.argmax(dim=-1)


@dataclass
class Generation:
    """One answer and what it cost."""

    text: str
    token_ids: list[int]                                     # without the stop token
    prompt_tokens: int
    finish: str                                              # "stop": the model ended the answer, "length": it hit the limit
    seconds: float = 0.0

    @property
    def tokens(self) -> int:
        return len(self.token_ids)

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.seconds if self.seconds > 0 else 0.0


@torch.inference_mode()
def read_prompt(model, prompt_ids: Sequence[int], cache, piece: int = 512) -> torch.Tensor:
    """Fill the cache with a prompt and return the scores for the token after it. Shape (1, vocab).

    Attention builds a table of new tokens × all tokens, for every head. Read at once, 2,000 tokens need tables of 0.4 GB, which
    a small GPU may not have. In pieces the tables stay small, and the scores are the same apart from rounding.
    """
    for part in torch.tensor([list(prompt_ids)], device=next(model.parameters()).device).split(piece, dim=1):
        scores = model(part, cache, last_only=True)[:, -1]
    return scores


@torch.inference_mode()
def stream_ids(model, prompt_ids: list[int], *, max_new_tokens: int, stop_id: int | None = None,
               sampler: Sampler = greedy, use_cache: bool = True) -> Iterator[int]:
    """Yield new token IDs one by one. The stop token ends the loop and is not yielded.

    With the cache, the model reads the prompt once and then one token per step. Without it, every step reads the whole
    sequence again. Both give the same tokens; only the time differs.
    """
    if not prompt_ids:
        raise ValueError("the prompt is empty")
    sequence = torch.tensor([prompt_ids], device=next(model.parameters()).device)
    cache = model.new_cache() if use_cache else None
    scores = read_prompt(model, prompt_ids, cache) if use_cache else model(sequence, last_only=True)[:, -1]
    for made in range(1, max_new_tokens + 1):
        token = sampler(scores)
        value = int(token)
        if value == stop_id:
            return
        yield value
        if made == max_new_tokens:                           # the limit is reached: do not compute scores nobody reads
            return
        if use_cache:
            scores = model(token.view(1, 1), cache, last_only=True)[:, -1]
        else:
            sequence = torch.cat([sequence, token.view(1, 1)], dim=1)
            scores = model(sequence, last_only=True)[:, -1]


def generate(model, tokenizer, message: str, *, max_new_tokens: int, sampler: Sampler = greedy, use_cache: bool = True,
             on_token: Callable[[int], None] | None = None) -> Generation:
    """Answer one message and measure it."""
    prompt_ids = tokenizer.encode_prompt(message)
    begin, made = time.perf_counter(), []
    for token in stream_ids(model, prompt_ids, max_new_tokens=max_new_tokens, stop_id=tokenizer.stop_id, sampler=sampler,
                            use_cache=use_cache):
        made.append(token)
        if on_token is not None:
            on_token(token)
    finish = "length" if len(made) == max_new_tokens else "stop"
    return Generation(tokenizer.decode(made), made, len(prompt_ids), finish, time.perf_counter() - begin)
