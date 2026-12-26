"""Choose among several answers, within a budget (book exercises 5.2 to 5.4, and our budget extension).

Voting needs answers that can be counted. Best-of-N needs a score instead, so it also works for open questions. It can only
be as good as its score: a score that rewards the wrong thing picks the wrong answer more reliably as N grows.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from .scoring import SequenceScore, rule_score
from .self_consistency import settled


@dataclass(frozen=True)
class Candidate:
    """One sampled response with what we need to choose and to count its cost."""

    text: str
    answer: str                      # the extracted final answer, "" when there is none
    tokens: int
    logprob: float = 0.0             # sum over its tokens, recorded during generation

    @property
    def confidence(self) -> float:
        return SequenceScore(self.logprob, self.tokens).mean


SCORES: dict[str, Callable[[Candidate], float]] = {
    "rule": lambda candidate: rule_score(candidate.text),
    "logprob": lambda candidate: candidate.confidence,
    "shortest": lambda candidate: -candidate.tokens,
}


def best_of_n(candidates: Sequence[Candidate], score: Callable[[Candidate], float]) -> int:
    """Position of the candidate with the highest score. The first one wins a tie."""
    if not candidates:
        raise ValueError("there is nothing to choose from")
    return max(range(len(candidates)), key=lambda position: score(candidates[position]))


def within_budget(source: Iterable[Candidate], *, token_budget: int, max_samples: int, stop_when_settled: bool = True,
                  ) -> list[Candidate]:
    """Collect candidates until the vote is certain, the token budget is spent, or ``max_samples`` is reached.

    Easy questions settle after a few samples, which leaves more compute for hard ones. ``source`` may generate answers one
    by one or replay saved ones. The first candidate is always kept, and the last one may exceed the budget, because the
    length of an answer is only known afterwards.
    """
    chosen: list[Candidate] = []
    spent = 0
    for candidate in source:
        chosen.append(candidate)
        spent += candidate.tokens
        if len(chosen) >= max_samples or spent >= token_budget:
            break
        if stop_when_settled and settled([c.answer for c in chosen], max_samples):
            break
    return chosen
