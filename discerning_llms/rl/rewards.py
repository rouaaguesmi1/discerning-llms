"""Rewards that a program can check (book sections 6.6 and 7.6).

A reward is a score for one finished answer. It says nothing about single tokens, and it is not the loss.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..evaluation.verifiers import verify


def answer_reward(text: str, reference: str, *, grader: str = "book", unboxed: float = 0.0) -> float:
    """1 when the last box holds the right answer, otherwise 0 (listing 6.6).

    ``unboxed`` pays part of the reward for a right answer outside a box (exercise 6.1). Evaluation is more forgiving than
    this: it falls back to the last number in the text. A reward should not teach the model to forget the box.
    """
    if verify(text, reference, grader=grader, fallback="none").correct:
        return 1.0
    if unboxed and verify(text, reference, grader=grader, fallback="number_then_full").correct:
        return unboxed
    return 0.0


def format_reward(answer_ids: Sequence[int], think_id: int, end_think_id: int) -> float:
    """1 when the first ``<think>`` comes before the first ``</think>``, otherwise 0 (section 7.6.2).

    The rule looks at nothing else. An empty think block earns the full reward.
    """
    ids = list(answer_ids)
    return float(think_id in ids and end_think_id in ids and ids.index(think_id) < ids.index(end_think_id))


def careful_format_reward(answer_ids: Sequence[int], think_id: int, end_think_id: int, box_id: int | None = None) -> float:
    """Ours: exactly one think block, something inside it, and an answer after it.

    With ``box_id``, a box has to follow the block. This closes the gaps that ``format_reward`` leaves open.
    """
    ids = list(answer_ids)
    if ids.count(think_id) != 1 or ids.count(end_think_id) != 1:
        return 0.0
    begin, end = ids.index(think_id), ids.index(end_think_id)
    after = ids[end + 1:]
    return float(end - begin > 1 and (box_id in after if box_id is not None else len(after) > 1))


@dataclass(frozen=True)
class Reward:
    """The parts as they were measured, and the total that training uses."""

    answer: float
    format: float
    total: float


def combine(answer: float, form: float, *, weight: float = 0.0, needs_answer: bool = False) -> Reward:
    """answer + weight · format. With ``needs_answer``, a wrong answer earns nothing for its format (exercise 7.2)."""
    return Reward(answer, form, answer + weight * form * (answer if needs_answer else 1.0))
