"""Rollouts: several answers to one question, kept together as a group (book section 6.5)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..config import GenerationConfig
from ..models.batching import Request, generate_many


@dataclass(frozen=True)
class Rollout:
    """One sampled answer. The training step needs its exact tokens, not only its text."""

    prompt_ids: tuple[int, ...]
    answer_ids: tuple[int, ...]              # with the stop token if there is one, because stopping is a decision too
    text: str                                # without the stop token
    finished: bool                           # False: the answer was cut off at the token limit

    @property
    def ids(self) -> tuple[int, ...]:
        return self.prompt_ids + self.answer_ids


def collect(model, tokenizer, prompt_ids: Sequence[int], config: GenerationConfig, *, name: tuple[int | str, ...] = (),
            slots: int | None = None, budget_bytes: int | None = None, stop_token: bool = True) -> list[Rollout]:
    """Sample ``config.num_samples`` answers to one prompt. They form one group and are later compared only with each other.

    ``name`` should identify the training step. It fixes the random numbers, so a repeated step samples the same answers.
    ``stop_token=False`` leaves the stop token out, as upstream did until February 2026. The model then gets no credit or
    blame for the decision to stop.
    """
    requests = [Request(list(prompt_ids), (*name, number)) for number in range(config.num_samples)]
    generate_many(model, requests, config, stop_id=tokenizer.stop_id, slots=slots or len(requests), budget_bytes=budget_bytes)
    ending = [tokenizer.stop_id] if stop_token else []
    return [Rollout(tuple(request.prompt_ids), tuple(request.made + ending * (request.finish == "stop")),
                    tokenizer.decode(request.made), request.finish == "stop") for request in requests]
