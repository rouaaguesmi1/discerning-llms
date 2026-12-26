"""Multiple-choice benchmarks such as MMLU (book section F.2).

The questions are easy to grade, but reading the answer is not trivial. ``any_letter`` is the check that the book prints. It
takes the first a, b, c or d of the text, so "The answer is B" counts as A, because of the word "answer". ``stated_letter``
looks for a letter that stands alone. ``letter_logprobs`` does not read text at all: it asks which letter the model finds most
likely as the next token.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

import torch

from ..inference.scoring import SequenceScore, score_answer

LETTERS = "ABCD"
_ALONE = re.compile(r"(?<![A-Za-z0-9])([A-Da-d])(?![A-Za-z0-9'’])")
_ANNOUNCED = re.compile(r"(?i:answer|choice|option)\s*(?i:is|:|=)?\s*[(*\[]*"
                        r"([A-D](?![A-Za-z0-9'’])|[a-d](?=\s*(?:[).,*\]]|$)))")      # a small "a" may be an article


def choice_prompt(question: str, options: Sequence[str]) -> str:
    """The question, its options with letters, and the start of the answer."""
    lines = [f"{letter}. {option}" for letter, option in zip(LETTERS, options)]
    return "\n".join([question, *lines, "Answer:"])


def any_letter(text: str) -> str | None:
    """The first character that is one of the letters, even inside a word. This is the book's rule."""
    return next((c.upper() for c in text if c.upper() in LETTERS), None)


def stated_letter(text: str) -> str | None:
    """The announced letter ("the answer is B"), otherwise the only capital letter that stands alone. None when it is unclear."""
    announced = _ANNOUNCED.findall(text)
    if announced:
        return announced[-1].upper()
    alone = {letter for letter in _ALONE.findall(text) if letter.isupper()}
    return alone.pop() if len(alone) == 1 else None


@torch.inference_mode()
def letter_logprobs(model, tokenizer, prompt: str) -> dict[str, float]:
    """Log probability of every letter as the next token, with a space in front when the tokenizer has such a token."""
    ids = tokenizer.encode_prompt(prompt)
    scores = model(torch.tensor([ids], device=next(model.parameters()).device), last_only=True)[0, -1].float().log_softmax(dim=-1)
    result = {}
    for letter in LETTERS:
        forms = [tokens[0] for tokens in (tokenizer.encode(letter), tokenizer.encode(f" {letter}")) if len(tokens) == 1]
        result[letter] = max(scores[token].item() for token in forms)
    return result


def option_scores(model, tokenizer, question: str, options: Sequence[str]) -> list[SequenceScore]:
    """How likely the text of every option is after the question. The model sees neither letters nor the other options."""
    prompt = tokenizer.encode_prompt(f"{question}\nAnswer:")
    return [score_answer(model, prompt, tokenizer.encode(f" {option}")) for option in options]


def rotated(options: Sequence[str], by: int) -> list[str]:
    """The options in another order: the first ``by`` options move to the end."""
    return [*options[by:], *options[:by]]
