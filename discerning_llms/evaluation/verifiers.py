"""Decide whether a response is correct, and say why (book section 3.7).

    response → last box → one spelling → same text or same value? → correct or not, with a reason

There are two graders. ``book`` follows the book step by step, so scores can be compared with its tables. ``careful`` is our
own and fixes the mistakes we found. Report both when they disagree.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .expressions import tidy
from .math_equivalence import careful_equal, sympy_equal
from .normalization import normalize
from .parsing import extract

GRADERS = ("book", "careful")
UNDECIDED = ("not an expression", "not comparable", "refused", "stopped after", "the helper process ended")


@dataclass(frozen=True)
class Verdict:
    """One decision with everything needed to check it by hand."""

    correct: bool
    reason: str
    extracted: str                # what the grader took as the answer
    how: str                      # "box", "last number", "full text" or "nothing"
    normalized: str
    reference: str
    reference_normalized: str
    grader: str
    boxes: int
    unclosed: bool

    @property
    def undecided(self) -> bool:
        """The grader could not compare the answers. It counts them as wrong, which may be unfair."""
        return not self.correct and any(mark in self.reason for mark in UNDECIDED)

    def as_dict(self) -> dict:
        return asdict(self)


def split_parts(text: str) -> list[str]:
    """``(1, 2)`` → ``["1", "2"]``. Anything that is not a plain list in brackets stays whole."""
    if len(text) >= 2 and text[0] in "([" and text[-1] in ")]" and "," in text[1:-1]:
        parts = [part.strip() for part in text[1:-1].split(",")]
        if all(parts):
            return parts
    return [text] if text else []


def _book(prediction: str, reference: str) -> tuple[bool, str]:
    found, wanted = split_parts(normalize(prediction)), split_parts(normalize(reference))
    if not found or not wanted:
        return False, "nothing to compare"
    if len(found) != len(wanted):
        return False, "different number of parts"
    for number, (part, target) in enumerate(zip(found, wanted), start=1):
        equal, reason = sympy_equal(target, part)
        if not equal:
            return False, reason if len(wanted) == 1 else f"part {number}: {reason}"
    return True, reason if len(wanted) == 1 else "same parts"


def grade(prediction: str, reference: str, grader: str = "book") -> tuple[bool, str]:
    """Compare a final answer with the reference. Returns the decision and the reason."""
    if grader not in GRADERS:
        raise ValueError(f"unknown grader {grader!r}; choose from {GRADERS}")
    if not prediction or not reference:
        return False, "nothing to compare"
    return _book(prediction, reference) if grader == "book" else careful_equal(prediction, reference)


def verify(response: str, reference: str, *, grader: str = "book", fallback: str = "number_then_full") -> Verdict:
    """Grade a complete response: extract the answer, then compare."""
    found = extract(response, fallback)
    correct, reason = grade(found.answer, reference, grader)
    spell = normalize if grader == "book" else tidy
    return Verdict(correct, "no answer found" if not found.answer else reason, found.answer, found.how, spell(found.answer),
                   reference, spell(reference), grader, found.boxes, found.unclosed)
