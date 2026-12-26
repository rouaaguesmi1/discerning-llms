"""The token loop, tested with a model whose answers are known in advance."""
import pytest
import torch

from discerning_llms.config import GenerationConfig
from discerning_llms.inference.sampling import make_sampler
from discerning_llms.models.generation import generate, read_prompt, stream_ids


def test_known_next_tokens(counting_model):
    assert list(stream_ids(counting_model, [3], max_new_tokens=4)) == [4, 5, 6, 7]


def test_the_stop_token_ends_the_answer_and_is_left_out(counting_model):
    assert list(stream_ids(counting_model, [3], max_new_tokens=50, stop_id=7)) == [4, 5, 6]
    assert list(stream_ids(counting_model, [6], max_new_tokens=50, stop_id=7)) == []


def test_the_cache_reads_every_token_once(counting_model):
    list(stream_ids(counting_model, [1, 2, 3], max_new_tokens=5))
    assert (counting_model.calls, counting_model.tokens_read) == (5, 3 + 4), "no work after the last token"


def test_without_the_cache_everything_is_read_again(counting_model):
    list(stream_ids(counting_model, [1, 2, 3], max_new_tokens=5, use_cache=False))
    assert (counting_model.calls, counting_model.tokens_read) == (5, 3 + 4 + 5 + 6 + 7)


def test_empty_prompt_is_an_error(counting_model):
    with pytest.raises(ValueError, match="empty"):
        list(stream_ids(counting_model, [], max_new_tokens=1))


def test_streamed_and_collected_text_agree(toy_model, toy_tokenizer):
    seen = []
    answer = generate(toy_model, toy_tokenizer, "2+3=", max_new_tokens=12, on_token=seen.append)
    assert answer.token_ids == seen and answer.text == toy_tokenizer.decode(seen)
    assert answer.prompt_tokens == 4 and answer.tokens == len(seen) and answer.seconds > 0
    assert answer.finish == ("length" if len(seen) == 12 else "stop")


def test_greedy_repeats_itself(toy_model, toy_tokenizer):
    first, second = (generate(toy_model, toy_tokenizer, "7*8=", max_new_tokens=15).token_ids for _ in range(2))
    assert first == second


def test_sampling_follows_its_seed(toy_model, toy_tokenizer):
    def answer(seed):
        config = GenerationConfig(temperature=1.0, seed=seed)
        return generate(toy_model, toy_tokenizer, "7*8=", max_new_tokens=15, sampler=make_sampler(config, "p")).token_ids
    torch.manual_seed(1)
    first = answer(0)
    torch.manual_seed(2)
    assert answer(0) == first, "the global random state must not matter"
    assert answer(1) != first


def test_a_prompt_read_in_pieces_gives_the_same_scores(toy_model):
    prompt = [3 + number % 40 for number in range(17)]
    whole_cache, cache = toy_model.new_cache(), toy_model.new_cache()
    whole = read_prompt(toy_model, prompt, whole_cache)
    assert torch.allclose(read_prompt(toy_model, prompt, cache, piece=4), whole, atol=1e-5)
    assert cache.length == whole_cache.length == 17
