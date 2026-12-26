"""The cache is an optimization: it must change the speed and nothing else."""
import pytest
import torch

from discerning_llms.models.cache import KVCache, SlotCache
from discerning_llms.models.generation import stream_ids

PROMPT = [5, 17, 3, 44, 8, 21, 2]


def test_cached_and_uncached_scores_agree(toy_model):
    ids = torch.tensor([PROMPT + [9, 30, 11]])
    with torch.inference_mode():
        full = toy_model(ids)
        cache = toy_model.new_cache()
        pieces = [toy_model(ids[:, :7], cache)] + [toy_model(ids[:, i:i + 1], cache) for i in range(7, 10)]
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5)
    assert cache.length == 10


def test_cached_and_uncached_answers_agree(toy_model):
    fast = list(stream_ids(toy_model, PROMPT, max_new_tokens=40))
    slow = list(stream_ids(toy_model, PROMPT, max_new_tokens=40, use_cache=False))
    assert fast == slow and len(fast) == 40


def test_a_second_prompt_is_not_disturbed_by_the_first(toy_model):
    alone = list(stream_ids(toy_model, PROMPT, max_new_tokens=10))
    list(stream_ids(toy_model, [1, 2, 3], max_new_tokens=10))
    assert list(stream_ids(toy_model, PROMPT, max_new_tokens=10)) == alone


def test_reset_forgets_everything(toy_model):
    cache = toy_model.new_cache()
    with torch.inference_mode():
        first = toy_model(torch.tensor([PROMPT]), cache)
        assert cache.length == len(PROMPT) and cache.bytes() == 2 * 2 * 2 * len(PROMPT) * 8 * 4
        cache.reset()
        assert cache.length == 0 and cache.bytes() == 0
        assert torch.equal(toy_model(torch.tensor([PROMPT]), cache), first)


def slots_for(model, slots, capacity):
    cfg = model.cfg
    return SlotCache(cfg.n_layers, slots, capacity, cfg.n_kv_groups, cfg.head_dim, dtype=cfg.dtype, device="cpu")


def test_slots_of_different_length_give_the_same_scores(toy_model):
    prompts, following = [PROMPT, PROMPT[:3], PROMPT[:5]], torch.tensor([[9], [30], [11]])
    slots = slots_for(toy_model, 3, 12)
    with torch.inference_mode():
        expected = []
        for row, prompt in enumerate(prompts):
            single = toy_model.new_cache()
            toy_model(torch.tensor([prompt]), single)
            slots.fill(row, single)
            expected.append(toy_model(following[row:row + 1], single))
        slots.begin_step(len(PROMPT) + 1)
        together = toy_model(following, slots)
        slots.end_step()
    assert torch.allclose(together, torch.cat(expected), atol=1e-5)
    assert slots.lengths.tolist() == [8, 4, 6]


def test_keeping_some_slots_moves_their_contents(toy_model):
    slots = slots_for(toy_model, 4, 10)
    with torch.inference_mode():
        for row, length in enumerate((2, 3, 4, 5)):
            single = toy_model.new_cache()
            toy_model(torch.tensor([PROMPT[:length]]), single)
            slots.fill(row, single)
        slots.begin_step(6)
        before = slots.keys[:, 3, :, :5].clone()
        slots.keep([1, 3])
    assert slots.lengths.tolist() == [3, 5] and slots.keys.shape[1] == 2
    assert torch.equal(slots.keys[:, 1, :, :5], before)


def test_a_slot_never_overflows(toy_model):
    slots, single = slots_for(toy_model, 1, 4), toy_model.new_cache()
    with torch.inference_mode():
        toy_model(torch.tensor([PROMPT]), single)
        with pytest.raises(ValueError, match="7 tokens"):
            slots.fill(0, single)
    with pytest.raises(ValueError, match="5 positions"):
        slots.begin_step(5)


def test_growing_past_the_context_is_an_error(toy_model):
    cache = KVCache(2)
    with torch.inference_mode(), pytest.raises(ValueError, match="context"):
        toy_model(torch.zeros(1, 257, dtype=torch.long), cache)
