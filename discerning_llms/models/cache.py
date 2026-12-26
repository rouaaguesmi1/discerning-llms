"""Key-value caches: what a transformer remembers, so that each new token costs one step instead of a full reread.

``KVCache`` is the version to read first. It appends the new keys and values to the old ones, as the book does.
``SlotCache`` reserves its memory once and gives every row its own length. That makes it faster, and it lets a finished
answer leave the batch while the others continue.

Both remember their own length. The model keeps no position counter, so a stale counter cannot shift the positions of the
next prompt. (The book's model has one, and forgetting ``reset_kv_cache()`` is a classic bug.)
"""
from __future__ import annotations

import torch


class KVCache:
    """Grows with every call. All rows share one length."""

    def __init__(self, n_layers: int) -> None:
        self._layers: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers

    @property
    def length(self) -> int:
        """Tokens stored so far. It is read before a forward pass, when every layer holds the same number."""
        return 0 if self._layers[0] is None else self._layers[0][0].shape[2]

    def update(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Add keys and values of shape (batch, groups, new tokens, head dim). Returns old and new together."""
        if self._layers[layer] is not None:
            old_keys, old_values = self._layers[layer]
            keys, values = torch.cat([old_keys, keys], dim=2), torch.cat([old_values, values], dim=2)
        self._layers[layer] = (keys, values)
        return keys, values

    def reset(self) -> None:
        self._layers = [None] * len(self._layers)

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for pair in self._layers if pair is not None for t in pair)


class SlotCache:
    """A fixed block of memory with one slot per answer. Each slot fills up at its own pace.

    ``lengths[row]`` counts the tokens of a row. A new token of that row is written at position ``lengths[row]``.
    """

    def __init__(self, n_layers: int, slots: int, capacity: int, groups: int, head_dim: int, *,
                 dtype: torch.dtype, device: torch.device | str) -> None:
        shape = (n_layers, slots, groups, capacity, head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.lengths = torch.zeros(slots, dtype=torch.long, device=device)
        self.capacity = capacity
        self._rows = torch.arange(slots, device=device)
        self._used = 0                              # longest row after the current step, known without asking the GPU

    @staticmethod
    def bytes_needed(n_layers: int, slots: int, capacity: int, groups: int, head_dim: int, bytes_per_value: int) -> int:
        return 2 * n_layers * slots * capacity * groups * head_dim * bytes_per_value

    def fill(self, slot: int, cache: KVCache) -> None:
        """Copy a processed prompt (batch of one) into a slot. Older content of the slot is overwritten or ignored."""
        length = cache.length
        if length > self.capacity:
            raise ValueError(f"the prompt has {length} tokens, the slot holds {self.capacity}")
        for layer, pair in enumerate(cache._layers):
            assert pair is not None
            self.keys[layer, slot, :, :length] = pair[0][0]
            self.values[layer, slot, :, :length] = pair[1][0]
        self.lengths[slot] = length

    def begin_step(self, longest: int) -> None:
        """Announce the next step. ``longest`` is the length of the longest row including its new token."""
        if longest > self.capacity:
            raise ValueError(f"a row would need {longest} positions, the slot holds {self.capacity}")
        self._used = longest

    def end_step(self, active: torch.Tensor | None = None) -> None:
        """Count the new token of every row, or only of the ``active`` ones."""
        self.lengths += 1 if active is None else active.long()

    def keep(self, slots: list[int]) -> None:
        """Move the given rows to the front and forget the rest. Works in place, so it needs no extra memory."""
        for target, source in enumerate(sorted(slots)):
            if target != source:
                self.keys[:, target, :, :self._used] = self.keys[:, source, :, :self._used]
                self.values[:, target, :, :self._used] = self.values[:, source, :, :self._used]
        self.keys, self.values = self.keys[:, :len(slots)], self.values[:, :len(slots)]
        self.lengths, self._rows = self.lengths[sorted(slots)], self._rows[:len(slots)]

    def hidden(self) -> torch.Tensor:
        """Mask of shape (slots, 1, 1, used): True where a row has no token yet."""
        positions = torch.arange(self._used, device=self.lengths.device)
        return (positions[None, :] > self.lengths[:, None])[:, None, None, :]

    def update(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write one new token per row and return the part of the memory in use."""
        self.keys[layer, self._rows, :, self.lengths] = keys[:, :, 0]
        self.values[layer, self._rows, :, self.lengths] = values[:, :, 0]
        return self.keys[layer, :, :, :self._used], self.values[layer, :, :, :self._used]
