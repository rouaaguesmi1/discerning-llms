"""A tiny world that runs on any CPU: a small vocabulary and a small Qwen3 with random weights.

Tests, quick notebooks and the training demonstrations use it. The architecture and all algorithms are the real ones. Only the
size and the task are small, so results from here show how a method behaves, never how good a language model is.
"""
from __future__ import annotations

import re
import string

import torch

from .models.qwen3_reference import Qwen3Config, Qwen3Model

SPECIAL = ("<|endoftext|>", "<|im_end|>", "<think>", "</think>", "\\boxed{")
CHARACTERS = tuple(string.digits + string.ascii_letters + string.punctuation + " \n")


class ToyTokenizer:
    """One token per character, plus a few whole tokens such as ``\\boxed{``. Same interface as ``Qwen3Tokenizer``.

    ``extra`` adds more whole tokens at the end of the list, so the numbers of the others stay the same.
    """

    def __init__(self, extra: tuple[str, ...] = ()) -> None:
        self.tokens = SPECIAL + CHARACTERS + tuple(extra)
        self._ids = {token: i for i, token in enumerate(self.tokens)}
        self._split = re.compile("(" + "|".join(re.escape(token) for token in (*SPECIAL, *extra)) + ")")
        self.pad_id = self._ids["<|endoftext|>"]
        self.stop_token, self.stop_id = "<|im_end|>", self._ids["<|im_end|>"]
        self.variant, self.chat_format = "toy", False

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def token_id(self, token: str) -> int:
        return self._ids[token]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._split.split(text):
            if part in self._ids:
                ids.append(self._ids[part])
            else:
                ids.extend(self._ids.get(character, self._ids["?"]) for character in part)
        return ids

    def encode_prompt(self, message: str) -> list[int]:
        return self.encode(message)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in token_ids)


def tiny_model(vocab_size: int | None = None, seed: int = 0, **changes) -> Qwen3Model:
    """A Qwen3 with a few thousand random weights. The same seed gives the same model."""
    cfg = Qwen3Config.tiny(vocab_size or ToyTokenizer().vocab_size, **changes)
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        return Qwen3Model(cfg).eval()
    finally:
        torch.random.set_rng_state(state)                    # creating a toy must not disturb anyone's random numbers
