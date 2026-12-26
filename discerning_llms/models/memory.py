"""How much memory training needs, computed before anything is loaded.

The model runs on PyTorch's ``meta`` device, which tracks shapes but holds no numbers. While it runs, we count every tensor
that the backward pass would have to keep. The result is an estimate: allocators round up and libraries need memory too.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .qwen3_reference import Qwen3Config, Qwen3Model


def saved_for_backward(cfg: Qwen3Config, tokens: int, batch: int = 1) -> int:
    """Bytes of intermediate results kept for the backward pass of one batch, without the weights themselves."""
    with torch.device("meta"):
        model = Qwen3Model(cfg)
        ids = torch.zeros(batch, tokens, dtype=torch.long)
    weights = {tensor.untyped_storage()._cdata for tensor in (*model.parameters(), *model.buffers())}
    kept: dict[int, torch.Tensor] = {}                        # by memory address, because many saved tensors share theirs

    def count(tensor: torch.Tensor) -> torch.Tensor:
        address = tensor.untyped_storage()._cdata
        if address not in weights:
            kept[address] = tensor
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(count, lambda tensor: tensor):
        logits = model(ids)[:, :-1].float().log_softmax(dim=-1)
        logits.gather(-1, ids[:, 1:, None]).sum()
    return sum(tensor.untyped_storage().nbytes() for tensor in kept.values())


@dataclass(frozen=True)
class TrainingMemory:
    """Bytes by purpose."""

    weights: int
    gradients: int
    optimizer: int
    copies: int                                               # frozen models
    cache: int                                                # key-value cache while answers are sampled
    backward: int                                             # intermediate results of one backward pass

    @property
    def fixed(self) -> int:
        return self.weights + self.gradients + self.optimizer + self.copies

    @property
    def total(self) -> int:
        """Sampling and the backward pass never happen at the same time, so only the larger one counts."""
        return self.fixed + max(self.cache, self.backward)

    def describe(self) -> str:
        parts = {"weights": self.weights, "gradients": self.gradients, "AdamW": self.optimizer, "frozen copies": self.copies,
                 "sampling": self.cache, "backward pass": self.backward}
        return ", ".join(f"{name} {size / 1e9:.1f}" for name, size in parts.items() if size) + f" → about {self.total / 1e9:.1f} GB"


def training_memory(cfg: Qwen3Config, *, tokens: int, batch: int = 1, sampled: int = 0, copies: int = 0) -> TrainingMemory:
    """``tokens``: prompt plus answer. ``sampled``: answers generated at the same time. ``copies``: frozen models."""
    weights = cfg.parameters * torch.finfo(cfg.dtype).bits // 8
    return TrainingMemory(weights, weights, 2 * weights, copies * weights, sampled * tokens * cfg.cache_bytes_per_token(),
                          saved_for_backward(cfg, tokens, batch))
