"""Decide which teacher answers the student may see (book section 8.4.3, with extensions).

The book filters by length only. The other filters are ours. Each can be switched off, and a report counts what each one
removed, because a filter that nobody looks at is a hidden decision.
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ..evaluation.datasets import Problem, numbers_removed
from ..evaluation.parsing import last_box
from ..evaluation.verifiers import verify
from .data import TeacherAnswer, strip_tags


@dataclass
class Report:
    """How many answers every filter removed, in the order in which the filters ran."""

    before: int
    removed: Counter = field(default_factory=Counter)

    @property
    def after(self) -> int:
        return self.before - sum(self.removed.values())

    def describe(self) -> str:
        lines = [f"{self.before:>7,}  answers"]
        lines += [f"{-count:>7,}  {reason}" for reason, count in self.removed.items() if count]
        return "\n".join([*lines, f"{self.after:>7,}  kept"])


def filter_answers(answers: Sequence[TeacherAnswer], *, max_tokens: int | None = 2048,
                   count_tokens: Callable[[TeacherAnswer], int] | None = None, need_box: bool = False,
                   need_correct: bool = False, grader: str = "careful", exclude: Sequence[Problem] = (),
                   drop_duplicates: bool = False) -> tuple[list[TeacherAnswer], Report]:
    """Apply the chosen filters and report what they removed.

    ``max_tokens`` with ``count_tokens``: the book's length limit for prompt plus answer.
    ``need_box`` and ``need_correct``: keep answers with a final box, or only right ones. Right answers can rest on wrong
    reasoning, and the grader makes mistakes, so this is a quality filter and not a proof.
    ``exclude``: problems held out for validation or testing. Their variants with other numbers are removed too.
    ``drop_duplicates``: keep the first answer when a problem appears twice.
    """
    if max_tokens is not None and count_tokens is None:
        raise ValueError("a token limit needs count_tokens")
    report, kept, seen = Report(len(answers)), [], set()
    held_out, variants = {p.id for p in exclude}, {numbers_removed(p.problem) for p in exclude}
    for answer in answers:
        text = " ".join(answer.problem.problem.split())
        if not strip_tags(answer.content):
            reason = "without a final answer"
        elif answer.problem.id in held_out or numbers_removed(answer.problem.problem) in variants:
            reason = "about a held-out problem"
        elif drop_duplicates and text in seen:
            reason = "about a problem that was answered already"
        elif need_box and not last_box(answer.content):
            reason = "without a box"
        elif need_correct and not verify(answer.content, answer.problem.answer, grader=grader).correct:
            reason = f"wrong according to the {grader} grader"
        elif max_tokens is not None and count_tokens(answer) > max_tokens:
            reason = f"longer than {max_tokens:,} tokens"
        else:
            kept.append(answer)
            seen.add(text)
            continue
        report.removed[reason] += 1
    return kept, report


def split(items: Sequence, validation_size: int, seed: int) -> tuple[list, list]:
    """(training, validation) after shuffling with a fixed seed. No item is in both parts."""
    if not 0 < validation_size < len(items):
        raise ValueError(f"cannot hold out {validation_size} of {len(items)} examples")
    order = list(items)
    random.Random(seed).shuffle(order)
    return order[:-validation_size], order[-validation_size:]
