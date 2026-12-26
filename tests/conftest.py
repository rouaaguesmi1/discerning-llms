"""Shared fixtures. No test downloads anything; tests that need the real weights skip and say how to get them."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.download import MissingFileError, remote_file  # noqa: E402
from discerning_llms.models.cache import KVCache  # noqa: E402
from discerning_llms.toy import ToyTokenizer, tiny_model  # noqa: E402

torch.set_num_threads(min(4, torch.get_num_threads()))


@pytest.fixture(autouse=True)
def private_cache(request, tmp_path, monkeypatch):
    """Point the cache at an empty folder, so tests neither depend on this computer nor write to it."""
    if "real_files" not in request.fixturenames:
        monkeypatch.setenv("DISCERNING_CACHE", str(tmp_path / "cache"))
    for name in ("DISCERNING_QUICK", "DISCERNING_DEVICE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def real_files():
    """Returns a function that gives the path of a downloaded file, or skips the test with the download command."""
    def path(key: str) -> Path:
        try:
            return remote_file(key).require()
        except MissingFileError as missing:
            pytest.skip(str(missing).replace("\n", " "))
    return path


@pytest.fixture(scope="session")
def toy_tokenizer() -> ToyTokenizer:
    return ToyTokenizer()


@pytest.fixture(scope="session")
def toy_model():
    return tiny_model(seed=1)


class CountingModel(torch.nn.Module):
    """A model whose answer is known in advance: after token t it always predicts t + 1. It counts its calls."""

    def __init__(self, vocab: int = 12) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.vocab, self.calls, self.tokens_read = vocab, 0, 0

    def new_cache(self) -> KVCache:
        return KVCache(1)

    def forward(self, token_ids, cache=None, *, last_only=False):
        self.calls += 1
        self.tokens_read += token_ids.shape[1]
        if cache is not None:
            empty = torch.zeros(token_ids.shape[0], 1, token_ids.shape[1], 1)
            cache.update(0, empty, empty)
        logits = torch.nn.functional.one_hot((token_ids + 1) % self.vocab, self.vocab).float()
        return logits[:, -1:] if last_only else logits


@pytest.fixture
def counting_model() -> CountingModel:
    return CountingModel()
