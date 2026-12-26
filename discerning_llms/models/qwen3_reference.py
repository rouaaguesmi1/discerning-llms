# Copyright (c) Sebastian Raschka, Apache License 2.0 (licenses/reasoning-from-scratch-LICENSE.txt)
# Adapted from https://github.com/rasbt/reasoning-from-scratch, reasoning_from_scratch/qwen3.py at tag v1.0
# Changes by Discerning LLMs: a validated configuration class with a tiny variant for tests; the cache keeps the position
# instead of the model; one class serves single and batched input (positions and masks per row); queries share their
# group's keys without copying them; clearer errors. Parameter names are unchanged, so the published weights load.
"""The Qwen3 architecture, following appendix C of the book.

Shapes: b = batch, n = new tokens, t = tokens attended to (cached + new), d = embedding size, h = heads, g = key-value
groups, k = head size.

    token IDs (b, n) → embeddings (b, n, d) → 28 × [norm → attention → add → norm → feedforward → add] → norm → logits
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from ..prompts import chat
from .cache import KVCache, SlotCache


@dataclass(frozen=True)
class Qwen3Config:
    """The numbers that define a Qwen3 model. The defaults are the 0.6B model of the book."""

    vocab_size: int = 151_936
    context_length: int = 40_960
    emb_dim: int = 1024
    n_heads: int = 16
    n_layers: int = 28
    hidden_dim: int = 3072
    head_dim: int = 128
    n_kv_groups: int = 8
    rope_base: float = 1_000_000.0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if self.n_heads % self.n_kv_groups:
            raise ValueError(f"n_heads ({self.n_heads}) must be a multiple of n_kv_groups ({self.n_kv_groups})")
        if self.head_dim % 2:
            raise ValueError(f"head_dim ({self.head_dim}) must be even, because RoPE rotates pairs of values")

    @classmethod
    def tiny(cls, vocab_size: int = 64, **changes) -> Qwen3Config:
        """A model with a few thousand parameters, for tests and toy experiments on a CPU."""
        base = cls(vocab_size=vocab_size, context_length=256, emb_dim=32, n_heads=4, n_layers=2, hidden_dim=64, head_dim=8,
                   n_kv_groups=2, dtype=torch.float32)
        return replace(base, **changes)

    @property
    def parameters(self) -> int:
        """Number of parameters, from the configuration alone."""
        attention = self.emb_dim * self.head_dim * (2 * self.n_heads + 2 * self.n_kv_groups) + 2 * self.head_dim
        feedforward = 3 * self.emb_dim * self.hidden_dim
        block = attention + feedforward + 2 * self.emb_dim
        return 2 * self.vocab_size * self.emb_dim + self.n_layers * block + self.emb_dim

    def cache_bytes_per_token(self) -> int:
        """Memory that one cached token takes in one row of the batch."""
        width = torch.finfo(self.dtype).bits // 8
        return 2 * self.n_layers * self.n_kv_groups * self.head_dim * width


class RMSNorm(nn.Module):
    """Divide by the root mean square of the last dimension, then rescale. The mean is not subtracted (C.1)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.to(torch.float32)                              # squares lose too much in 16-bit formats
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.scale).to(x.dtype)


class FeedForward(nn.Module):
    """A gated layer: one projection decides how much of the other passes (C.2)."""

    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.emb_dim, cfg.hidden_dim, bias=False, dtype=cfg.dtype)      # gate
        self.fc2 = nn.Linear(cfg.emb_dim, cfg.hidden_dim, bias=False, dtype=cfg.dtype)      # content
        self.fc3 = nn.Linear(cfg.hidden_dim, cfg.emb_dim, bias=False, dtype=cfg.dtype)      # back to d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(nn.functional.silu(self.fc1(x)) * self.fc2(x))


def rope_tables(head_dim: int, base: float, context_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine and sine of position × frequency, one row per position (C.3). Shape (context_length, head_dim)."""
    frequencies = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.arange(context_length, dtype=torch.float32)[:, None] * frequencies[None, :]
    angles = torch.cat([angles, angles], dim=1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of values by an angle that depends on the position.

    x: (b, heads, n, k). cos and sin: (n, k) when all rows share their positions, (b, n, k) when they differ.
    """
    if cos.dim() == 3:
        cos, sin = cos[:, None], sin[:, None]
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


class GroupedQueryAttention(nn.Module):
    """Attention in which several query heads share one key-value head (C.4)."""

    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.heads, self.groups, self.head_dim = cfg.n_heads, cfg.n_kv_groups, cfg.head_dim
        self.share = cfg.n_heads // cfg.n_kv_groups
        self.W_query = nn.Linear(cfg.emb_dim, cfg.n_heads * cfg.head_dim, bias=False, dtype=cfg.dtype)
        self.W_key = nn.Linear(cfg.emb_dim, cfg.n_kv_groups * cfg.head_dim, bias=False, dtype=cfg.dtype)
        self.W_value = nn.Linear(cfg.emb_dim, cfg.n_kv_groups * cfg.head_dim, bias=False, dtype=cfg.dtype)
        self.out_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.emb_dim, bias=False, dtype=cfg.dtype)
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, hidden: torch.Tensor | None,
                cache: KVCache | SlotCache | None, layer: int) -> torch.Tensor:
        b, n, _ = x.shape
        queries = self.W_query(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)         # (b, h, n, k)
        keys = self.W_key(x).view(b, n, self.groups, self.head_dim).transpose(1, 2)             # (b, g, n, k)
        values = self.W_value(x).view(b, n, self.groups, self.head_dim).transpose(1, 2)         # (b, g, n, k)

        queries = apply_rope(self.q_norm(queries), cos, sin)
        keys = apply_rope(self.k_norm(keys), cos, sin)
        if cache is not None:
            keys, values = cache.update(layer, keys, values)                                    # (b, g, t, k)

        # The heads of one group stand together, so they can meet their shared keys in one matrix product.
        queries = queries.reshape(b, self.groups, self.share * n, self.head_dim)                # (b, g, share·n, k)
        scores = (queries @ keys.transpose(2, 3)).view(b, self.groups, self.share, n, -1)       # (b, g, share, n, t)
        if hidden is not None:
            scores = scores.masked_fill(hidden[:, :, None], -torch.inf)
        weights = torch.softmax(scores / self.head_dim ** 0.5, dim=-1)
        context = weights.view(b, self.groups, self.share * n, -1) @ values                     # (b, g, share·n, k)
        context = context.view(b, self.heads, n, self.head_dim).transpose(1, 2).reshape(b, n, -1)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    """Normalize, attend, add. Normalize, transform, add (C.5)."""

    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.att = GroupedQueryAttention(cfg)
        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg.emb_dim)
        self.norm2 = RMSNorm(cfg.emb_dim)

    def forward(self, x, cos, sin, hidden, cache, layer):
        x = x + self.att(self.norm1(x), cos, sin, hidden, cache, layer)
        return x + self.ff(self.norm2(x))


class Qwen3Model(nn.Module):
    """Token IDs in, one row of scores per position out (C.6)."""

    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim, dtype=cfg.dtype)
        self.trf_blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False, dtype=cfg.dtype)
        cos, sin = rope_tables(cfg.head_dim, cfg.rope_base, cfg.context_length)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @property
    def device(self) -> torch.device:
        return self.tok_emb.weight.device

    def new_cache(self) -> KVCache:
        return KVCache(self.cfg.n_layers)

    def forward(self, token_ids: torch.Tensor, cache: KVCache | SlotCache | None = None, *, last_only: bool = False,
                positions: torch.Tensor | None = None, visible: torch.Tensor | None = None) -> torch.Tensor:
        """token_ids: (b, n). Returns logits of shape (b, n, vocab), or (b, 1, vocab) with ``last_only``.

        Only the last position matters when generating. Skipping the others saves memory on long prompts.
        Padded batches pass ``positions`` (b, n), which ignore the padding, and ``visible`` (b, t), False on padding.
        """
        n = token_ids.shape[1]
        if isinstance(cache, SlotCache):
            if n != 1:
                raise ValueError("a SlotCache takes one new token per row; process prompts with a KVCache first")
            cos, sin = self.cos[cache.lengths][:, None], self.sin[cache.lengths][:, None]        # (b, 1, k)
            hidden = cache.hidden()
        else:
            past = cache.length if cache is not None else 0
            if past + n > self.cfg.context_length:
                raise ValueError(f"{past + n} tokens do not fit into the context of {self.cfg.context_length}")
            where = slice(past, past + n) if positions is None else positions
            cos, sin = self.cos[where], self.sin[where]                                          # (n, k) or (b, n, k)
            # A token may look at everything before it, never at what comes later. One new token has nothing to hide.
            hidden = None if n == 1 else torch.ones(n, past + n, dtype=torch.bool, device=token_ids.device
                                                    ).triu(diagonal=past + 1)[None, None]
            if visible is not None:
                padding = ~visible[:, None, None, :]
                hidden = padding if hidden is None else hidden | padding
                # A padding token sees nothing, and a softmax over nothing is NaN. Let every token see itself.
                itself = torch.eye(n, dtype=torch.bool, device=token_ids.device)
                hidden = hidden & ~nn.functional.pad(itself, (past, 0))[None, None]
        x = self.tok_emb(token_ids)
        for layer, block in enumerate(self.trf_blocks):
            x = block(x, cos, sin, hidden, cache, layer)
        if last_only:
            x = x[:, -1:]
        return self.out_head(self.final_norm(x).to(self.cfg.dtype))


class Qwen3Tokenizer:
    """Text to token IDs and back (C.8). The two variants of the model differ in chat format and stop token.

    ``encode`` never adds anything. ``encode_prompt`` adds the chat format when the variant needs it. Keeping them apart
    means that counting the tokens of an answer cannot count the chat format too.
    """

    def __init__(self, path: str | Path, variant: str) -> None:
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(path))
        self.variant = variant
        self.chat_format = variant == "reasoning"
        self.stop_token = "<|im_end|>" if self.chat_format else "<|endoftext|>"
        self.stop_id = self.token_id(self.stop_token)
        self.pad_id = self.token_id("<|endoftext|>")

    def token_id(self, token: str) -> int:
        found = self._tokenizer.token_to_id(token)
        if found is None:
            raise KeyError(f"the {self.variant} tokenizer has no token {token!r}")
        return found

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def encode_prompt(self, message: str) -> list[int]:
        return self.encode(chat(message) if self.chat_format else message)

    def decode(self, token_ids: list[int]) -> str:
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=False)
