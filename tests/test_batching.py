"""Batching must not change answers. Every batched result is compared with the same prompt generated alone."""
from functools import partial

import pytest
import torch

from discerning_llms.config import GenerationConfig
from discerning_llms.inference.sampling import make_sampler
from discerning_llms.models.batching import (Request, generate_many, generate_padded, pad_left, similar_lengths,
                                             slots_that_fit)
from discerning_llms.models.generation import read_prompt, stream_ids

STOP = 1
PROMPTS = [[5, 17, 3, 44, 8], [9, 2], [30, 31, 32, 33, 34, 35, 36], [12], [7, 7, 7], [50, 4, 60, 61]]


def alone(model, prompt, limit, sampler=None):
    extra = {"sampler": sampler} if sampler else {}
    return list(stream_ids(model, prompt, max_new_tokens=limit, stop_id=STOP, **extra))


def test_padding_goes_left_and_positions_ignore_it():
    ids, visible, positions = pad_left([[5, 6, 7], [8]], pad_id=0)
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert visible.tolist() == [[True, True, True], [False, False, True]]
    assert positions.tolist() == [[0, 1, 2], [0, 0, 0]]


def test_padded_batch_equals_single_prompts(toy_model):
    together = generate_padded(toy_model, PROMPTS, max_new_tokens=20, stop_id=STOP, pad_id=0)
    assert together == [alone(toy_model, prompt, 20) for prompt in PROMPTS]


def test_more_padding_changes_nothing(toy_model):
    ids, visible, positions = pad_left([PROMPTS[0], PROMPTS[1] + [1] * 20], pad_id=0)
    with torch.inference_mode():
        padded = toy_model(ids, positions=positions, visible=visible)[0, -1]
        plain = toy_model(torch.tensor([PROMPTS[0]]))[0, -1]
    assert torch.isfinite(padded).all(), "a fully hidden padding row must not produce NaN"
    assert torch.allclose(padded, plain, atol=1e-5)


@pytest.mark.parametrize("slots", [1, 2, 4, 16])
@pytest.mark.parametrize("stages", [None, (3, 9)])
def test_slots_equal_single_prompts(toy_model, slots, stages):
    requests = [Request(list(prompt), (i,)) for i, prompt in enumerate(PROMPTS)]
    done = []
    generate_many(toy_model, requests, GenerationConfig(max_new_tokens=25), stop_id=STOP, slots=slots, stages=stages,
                  on_done=done.append)
    assert [r.made for r in requests] == [alone(toy_model, prompt, 25) for prompt in PROMPTS]
    assert len(done) == len(PROMPTS) and all(r.finish in ("stop", "length") for r in requests)
    assert all((r.finish == "length") == (len(r.made) == 25) for r in requests)


def test_a_sampled_answer_does_not_depend_on_its_neighbours(toy_model):
    config = GenerationConfig(max_new_tokens=18, temperature=1.2, top_p=0.95, seed=3, num_samples=2)
    requests = [Request(list(prompt), (i, s)) for i, prompt in enumerate(PROMPTS) for s in range(2)]
    generate_many(toy_model, requests, config, stop_id=STOP, slots=5, stages=(4,))
    for request in requests:
        assert request.made == alone(toy_model, request.prompt_ids, 18, make_sampler(config, *request.name))
    assert requests[0].made != requests[1].made, "two samples of one prompt should differ"


def test_finished_requests_are_left_alone(toy_model):
    ready = Request([5, 6], (0,), made=[9, 9], finish="stop")
    generate_many(toy_model, [ready, Request([5, 6], (1,))], GenerationConfig(max_new_tokens=4), stop_id=STOP)
    assert ready.made == [9, 9]


def test_memory_budget_decides_the_number_of_slots(toy_model):
    per_token = toy_model.cfg.cache_bytes_per_token()
    assert per_token == 2 * 2 * 2 * 8 * 4                                  # keys and values, layers, groups, size, bytes
    assert slots_that_fit(toy_model, 100, 750 * per_token, most=64) == 7
    assert slots_that_fit(toy_model, 100, 750 * per_token, most=4) == 4
    assert slots_that_fit(toy_model, 100, 0, most=4) == 1


def test_log_probabilities_are_recorded_on_the_way(toy_model):
    """The sum collected during generation equals a separate pass over the finished answer, at temperature 1."""
    config = GenerationConfig(max_new_tokens=12, temperature=1.5, top_p=0.9, seed=1)
    requests = [Request(list(prompt), (i,)) for i, prompt in enumerate(PROMPTS)]
    generate_many(toy_model, requests, config, stop_id=STOP, slots=4, stages=(5,))
    for request in requests:
        with torch.inference_mode():
            logprobs = toy_model(torch.tensor([request.ids]))[0].float().log_softmax(-1)
        start = len(request.prompt_ids)
        expected = sum(logprobs[position - 1, request.ids[position]].item() for position in range(start, len(request.ids)))
        assert request.logprob == pytest.approx(expected, abs=1e-3)


def test_long_prompts_are_read_in_pieces(toy_model, monkeypatch):
    """Attention needs new tokens x all tokens. A long draft inside a critique prompt once filled the whole graphics card."""
    sizes, forward = [], type(toy_model).forward
    monkeypatch.setattr(type(toy_model), "forward",
                        lambda self, ids, *args, **kwargs: sizes.append(ids.shape[1]) or forward(self, ids, *args, **kwargs))
    vocab, longest = toy_model.cfg.vocab_size, toy_model.cfg.context_length - 8
    prompt = [3 + number % (vocab - 3) for number in range(longest)]
    monkeypatch.setattr("discerning_llms.models.batching.read_prompt", partial(read_prompt, piece=20))
    generate_many(toy_model, [Request(prompt, (0,))], GenerationConfig(max_new_tokens=4), stop_id=STOP)
    assert max(sizes) == 20 and sum(size for size in sizes if size > 1) >= longest - 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="recorded steps need an NVIDIA GPU")
def test_a_recorded_step_gives_the_same_answers(toy_model, monkeypatch):
    import copy

    from discerning_llms.models import batching
    model, config = copy.deepcopy(toy_model).cuda(), GenerationConfig(max_new_tokens=40, temperature=1.0, top_p=0.9, num_samples=2)
    answers, made = [], []
    original = batching.RecordedStep
    monkeypatch.setattr(batching, "RecordedStep", lambda *a: made.append(1) or original(*a))
    for kind in (batching.Qwen3Model, int):                                      # the second round finds no model it may record
        monkeypatch.setattr(batching, "Qwen3Model", kind)
        requests = [Request(prompt, (number, sample)) for number, prompt in enumerate(PROMPTS) for sample in range(2)]
        generate_many(model, requests, config, stop_id=STOP, slots=5)
        answers.append([request.made for request in requests])
    assert made and answers[0] == answers[1]


def test_requests_of_similar_length_form_groups():
    lengths = [100] * 40 + [110] * 10 + [400] * 35 + [2000] * 3
    groups = similar_lengths([Request([0] * n) for n in reversed(lengths)], room=100)
    assert [[len(r.prompt_ids) for r in group][::len(group) - 1] for group in groups] == [[100, 110], [400, 2000]]
    assert [len(group) for group in groups] == [50, 38]                                            # three requests are not a group
    assert len(similar_lengths([Request([0] * n) for n in (5, 900)], room=10)) == 1


def test_groups_and_progress_do_not_change_answers(toy_model):
    config, seen = GenerationConfig(max_new_tokens=15), []
    prompts = [PROMPTS[i % 6] + [3] * (i // 6 * 12) for i in range(48)]
    requests = generate_many(toy_model, [Request(p, (i,)) for i, p in enumerate(prompts)], config, stop_id=STOP,
                             budget_bytes=10 * 60 * toy_model.cfg.cache_bytes_per_token(), stages=(5,), on_step=seen.append)
    assert [r.made for r in requests] == [alone(toy_model, p, 15) for p in prompts]
    assert 0 < sum(seen) <= sum(len(r.made) + 1 for r in requests)


class SmallCard:
    """A model whose memory runs out as soon as more than two answers have been in progress for a while."""

    def __init__(self, model, patience: int = 12) -> None:
        self.model, self.cfg, self.parameters, self.new_cache = model, model.cfg, model.parameters, model.new_cache
        self.patience, self.failures = patience, 0

    def __call__(self, tokens, cache=None, **options):
        if len(tokens) > 2:
            self.patience -= 1
            if self.patience < 0:
                self.failures += 1
                raise torch.OutOfMemoryError("the card is full")
        return self.model(tokens, cache, **options)


def test_a_full_card_means_fewer_slots_and_the_same_answers(toy_model):
    config = GenerationConfig(max_new_tokens=20, temperature=1.0, seed=3)
    requests = lambda: [Request(prompt, (i,)) for i, prompt in enumerate(PROMPTS)]                 # noqa: E731
    expected = generate_many(toy_model, requests(), config, stop_id=STOP, slots=6)
    card, done = SmallCard(toy_model), []
    made = generate_many(card, requests(), config, stop_id=STOP, slots=6, on_done=lambda request: done.append(request.name))
    assert card.failures == 2                                                                      # 6 slots, then 3, then 1
    assert [r.made for r in made] == [r.made for r in expected] and [r.finish for r in made] == [r.finish for r in expected]
    assert sorted(done) == [(i,) for i in range(len(PROMPTS))]                                     # nobody is reported twice
    assert [r.logprob for r in made] == pytest.approx([r.logprob for r in expected], abs=1e-4)


def test_one_slot_that_does_not_fit_is_an_error(toy_model):
    class Full(SmallCard):
        def __call__(self, tokens, cache=None, **options):
            raise torch.OutOfMemoryError("the card is full")

    with pytest.raises(torch.OutOfMemoryError):
        generate_many(Full(toy_model), [Request(PROMPTS[0], (0,))], GenerationConfig(max_new_tokens=5), stop_id=STOP)


def test_the_text_being_read_has_its_own_memory(toy_model, monkeypatch):
    from discerning_llms.models import batching
    widths, run_stage = [], batching._run_stage
    monkeypatch.setattr(batching, "_run_stage", lambda *args, slots, **options: widths.append(slots) or run_stage(*args, slots=slots, **options))
    long = [Request([5] * 40, (i,)) for i in range(8)]
    generate_many(toy_model, long, GenerationConfig(max_new_tokens=10), stop_id=STOP, budget_bytes=5 * 50 * toy_model.cfg.cache_bytes_per_token())
    assert widths == [4]                                                                           # 5 places minus 40 tokens for reading
