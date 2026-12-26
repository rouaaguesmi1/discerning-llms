"""The part of a chat that needs no browser (book appendix G): a conversation becomes one prompt.

A language model has no memory. Whoever runs it sends the whole conversation again with every message, and has to forget
something when it no longer fits.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

END_OF_THOUGHT = "</think>"
_MARKS = re.compile(r"<\|(im_start|im_end|endoftext)\|>")


@dataclass(frozen=True)
class Turn:
    """One message. ``role`` is "user" or "assistant"."""

    role: str
    text: str


def visible_answer(text: str) -> str:
    """An answer without its thoughts. Qwen3's own chat format drops old thoughts too, which saves most of the space."""
    return text.rpartition(END_OF_THOUGHT)[2].strip()


def harmless(text: str) -> str:
    """Break the format marks that somebody typed. Otherwise a visitor could end the own message and write the other side as well."""
    return _MARKS.sub(r"<| \1 |>", text)


def conversation_prompt(turns: Sequence[Turn], *, thinking: bool = True) -> str:
    """The conversation in Qwen3's chat format, ending where the model has to answer."""
    if not turns or turns[-1].role != "user":
        raise ValueError("the last message must come from the user")
    parts = [f"<|im_start|>{turn.role}\n{harmless(visible_answer(turn.text) if turn.role == 'assistant' else turn.text)}<|im_end|>\n" for turn in turns]
    return "".join(parts) + "<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n")


def fit_history(turns: Sequence[Turn], encode, limit: int) -> tuple[list[Turn], list[int]]:
    """Forget the oldest question and answer until the prompt fits. Returns the turns that are left and their token IDs.

    Whole turns are dropped. Cutting tokens at the front could start the prompt in the middle of a message.
    """
    turns = list(turns)
    while True:
        ids = encode(conversation_prompt(turns))
        if len(ids) <= limit:
            return turns, ids
        if len(turns) == 1:
            raise ValueError(f"the last message alone needs {len(ids)} tokens, and only {limit} fit")
        turns = turns[2:] if len(turns) > 2 else turns[-1:]
