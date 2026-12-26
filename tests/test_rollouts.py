"""Rollouts: answers of one group belong together, end correctly, and can be repeated."""
import pytest

from discerning_llms.config import GenerationConfig
from discerning_llms.rl.rollouts import collect

SAMPLED = GenerationConfig(max_new_tokens=20, temperature=1.5, num_samples=12)


def test_a_group_shares_its_prompt(toy_model, toy_tokenizer):
    prompt = toy_tokenizer.encode_prompt("3+4=")
    group = collect(toy_model, toy_tokenizer, prompt, SAMPLED, name=("sums/3+4", 1, 0))
    assert len(group) == 12 and {rollout.prompt_ids for rollout in group} == {tuple(prompt)}
    assert len({rollout.answer_ids for rollout in group}) > 1                     # sampled, so not all the same
    assert all(rollout.ids == rollout.prompt_ids + rollout.answer_ids for rollout in group)


def test_the_stop_token_is_part_of_a_finished_answer(counting_model):
    class Tokenizer:
        stop_id = 6

        def decode(self, ids):
            return " ".join(map(str, ids))

    greedy_like = GenerationConfig(max_new_tokens=10, temperature=0.01, num_samples=2)
    group = collect_with_slots(counting_model, Tokenizer(), [1, 2], greedy_like)
    assert [rollout.answer_ids for rollout in group] == [(3, 4, 5, 6)] * 2
    assert all(rollout.finished and rollout.text == "3 4 5" for rollout in group)
    older = collect_with_slots(counting_model, Tokenizer(), [1, 2], greedy_like, stop_token=False)
    assert [rollout.answer_ids for rollout in older] == [(3, 4, 5)] * 2


def collect_with_slots(model, tokenizer, prompt, config, **options):
    """The counting model has no real cache, so give it the few numbers the batching code asks for."""
    from types import SimpleNamespace

    import torch
    model.cfg = SimpleNamespace(n_layers=1, n_kv_groups=1, head_dim=1, dtype=torch.float32, cache_bytes_per_token=lambda: 8)
    return collect(model, tokenizer, prompt, config, **options)


def test_the_token_limit_cuts_an_answer_and_says_so(toy_model, toy_tokenizer):
    prompt = toy_tokenizer.encode_prompt("9+9=")
    group = collect(toy_model, toy_tokenizer, prompt, GenerationConfig(max_new_tokens=2, temperature=1.0, num_samples=8))
    for rollout in group:
        assert len(rollout.answer_ids) <= 2
        assert rollout.finished == (rollout.answer_ids[-1] == toy_tokenizer.stop_id)


def test_a_step_can_be_repeated_exactly(toy_model, toy_tokenizer):
    prompt = toy_tokenizer.encode_prompt("5+5=")
    first = collect(toy_model, toy_tokenizer, prompt, SAMPLED, name=("p", 3, 0))
    assert collect(toy_model, toy_tokenizer, prompt, SAMPLED, name=("p", 3, 0), slots=3) == first      # batching does not matter
    assert collect(toy_model, toy_tokenizer, prompt, SAMPLED, name=("p", 4, 0)) != first
    assert collect(toy_model, toy_tokenizer, prompt, SAMPLED, name=("p", 3, 1)) != first


@pytest.mark.parametrize("count", [2, 5])
def test_group_size_follows_the_configuration(toy_model, toy_tokenizer, count):
    config = GenerationConfig(max_new_tokens=3, temperature=1.0, num_samples=count)
    assert len(collect(toy_model, toy_tokenizer, [5], config)) == count
