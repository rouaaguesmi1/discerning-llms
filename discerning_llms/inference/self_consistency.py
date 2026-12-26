"""Vote among several answers to one question (book section 4.6).

    sample N answers → extract the final answer of each → count → the most common one wins

Voting helps when wrong answers scatter and right ones agree. It fails when most samples share the same mistake.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..evaluation.normalization import normalize

TIES = ("first", "none", "score")
GROUPINGS: dict[str, Callable[[str], str]] = {
    "text": lambda answer: answer,           # the book: "1/2" and "\\frac{1}{2}" are two different votes
    "spelling": normalize,                   # ours: they are one vote
}


@dataclass(frozen=True)
class Vote:
    """The result of a vote."""

    answer: str | None                       # the winner, or None after an undecided tie or without any answer
    index: int | None                        # the first sample that gave the winning answer
    counts: dict[str, int]                   # votes per answer, most common first
    tied: tuple[str, ...]                    # every answer with the highest count
    agreement: float                         # share of all samples that support the winner


def vote(answers: Sequence[str], *, tie: str = "first", scores: Sequence[float] | None = None, group: str = "text") -> Vote:
    """Count the answers and pick a winner. Samples without an answer ("") have no vote.

    ``tie`` decides between answers with equally many votes:
    "first" takes the one that appeared first (the book's evaluation script), "none" gives up (the book's function), and
    "score" takes the one whose best sample has the highest score (exercise 5.1).
    """
    if tie not in TIES or group not in GROUPINGS:
        raise ValueError(f"tie must be one of {TIES} and group one of {tuple(GROUPINGS)}")
    if tie == "score" and (scores is None or len(scores) != len(answers)):
        raise ValueError("breaking ties by score needs one score per answer")
    keys = [GROUPINGS[group](answer) for answer in answers]
    counts = Counter(key for key in keys if key)
    if not counts:
        return Vote(None, None, {}, (), 0.0)
    ranked = counts.most_common()                                     # equal counts keep the order of appearance
    tied = tuple(key for key, count in ranked if count == ranked[0][1])
    winner = tied[0]
    if len(tied) > 1 and tie == "none":
        return Vote(None, None, dict(ranked), tied, 0.0)
    if len(tied) > 1 and tie == "score":
        best = max((i for i, key in enumerate(keys) if key in tied), key=lambda i: scores[i])
        return Vote(answers[best], best, dict(ranked), tied, counts[keys[best]] / len(answers))
    index = keys.index(winner)
    return Vote(answers[index], index, dict(ranked), tied, counts[winner] / len(answers))


def settled(answers: Sequence[str], total: int, group: str = "text") -> bool:
    """Is the winner certain before all ``total`` samples exist? Then the remaining ones would be wasted (exercise 4.4)."""
    counts = [count for _, count in Counter(filter(None, map(GROUPINGS[group], answers))).most_common(2)]
    if not counts:
        return len(answers) >= total
    lead = counts[0] - (counts[1] if len(counts) > 1 else 0)
    return lead > total - len(answers) or len(answers) >= total
