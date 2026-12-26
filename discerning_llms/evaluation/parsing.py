"""Find the final answer in a response (book section 3.4).

The prompt asks for ``\\boxed{ANSWER}``, but a model may forget the box, write several, or stop in the middle of one. What
happens in those cases is a choice that changes the score, so ``extract`` always reports which way it took.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FALLBACKS = ("number_then_full", "number_only", "none")
_BOX = "\\boxed"
_NUMBER = re.compile(r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


@dataclass(frozen=True)
class Extraction:
    """The answer text and how it was found."""

    answer: str             # "" when nothing was found
    how: str                # "box", "last number", "full text" or "nothing"
    boxes: int              # complete boxes in the response
    unclosed: bool          # the last box has no closing brace, usually because the answer was cut off


def _read_box(text: str, begin: int) -> str | None:
    """The content of the box that starts at ``begin``. Counts braces, so ``\\boxed{\\frac{1}{2}}`` works."""
    position = begin + len(_BOX)
    while position < len(text) and text[position].isspace():
        position += 1
    if position >= len(text) or text[position] != "{":
        return None
    depth = 0
    for end in range(position, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[position + 1:end]
    return None


def boxes(text: str) -> list[str | None]:
    """The content of every box, in order. None marks a box without content braces or without an end."""
    return [_read_box(text, match.start()) for match in re.finditer(re.escape(_BOX), text)]


def last_box(text: str) -> str | None:
    """The content of the last box, or None when there is no box or the last one is broken."""
    found = boxes(text)
    return found[-1] if found else None


def extract(text: str, fallback: str = "number_then_full") -> Extraction:
    """Take the last box. Without a usable one, follow the fallback.

    "number_then_full" is the book's rule for evaluation: the last number in the text, or the whole text if it has no number.
    "number_only" gives up when there is no number. "none" accepts boxes only, which is the rule for training rewards.
    """
    if fallback not in FALLBACKS:
        raise ValueError(f"unknown fallback {fallback!r}; choose from {FALLBACKS}")
    found = boxes(text.strip())
    facts = {"boxes": sum(box is not None for box in found), "unclosed": bool(found) and found[-1] is None}
    if found and found[-1]:
        return Extraction(found[-1].strip().strip("$ "), "box", **facts)
    if fallback != "none" and text:
        if numbers := _NUMBER.findall(text):
            return Extraction(numbers[-1], "last number", **facts)
        if fallback == "number_then_full":
            return Extraction(text, "full text", **facts)
    return Extraction("", "nothing", **facts)
