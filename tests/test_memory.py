"""The memory estimate: right for a layer we can count by hand, plausible against published measurements."""
import pytest
import torch

from discerning_llms.models.memory import saved_for_backward, training_memory
from discerning_llms.models.qwen3_reference import Qwen3Config


def test_nothing_is_allocated_for_the_full_model():
    assert training_memory(Qwen3Config(), tokens=64).weights == 751_632_384 * 2                       # 1.5 GB, on any computer


def test_the_scores_of_a_model_without_layers_by_hand():
    """What remains: token IDs, one normalization and the log probabilities."""
    cfg = Qwen3Config.tiny(vocab_size=1000, n_layers=0)
    size, tokens = saved_for_backward(cfg, tokens=11), 11
    logprobs, wide, ids = 10 * 1000 * 4, 2 * tokens * 32 * 4, tokens * 8
    assert size == pytest.approx(logprobs + wide + ids, rel=0.05)


def test_longer_answers_and_larger_batches_cost_more():
    cfg = Qwen3Config.tiny()
    one, double = saved_for_backward(cfg, 32), saved_for_backward(cfg, 64)
    assert double > 2 * one                                                                          # attention grows quadratically
    assert saved_for_backward(cfg, 32, batch=2) == pytest.approx(2 * one, rel=0.02)


@pytest.mark.parametrize("rollouts, tokens, published", [(4, 256, 10.59), (4, 512, 12.80), (8, 512, 20.31)])
def test_the_estimate_is_near_published_measurements(rollouts, tokens, published):
    """Upstream keeps the results of all rollouts at once. Our number assumes that every answer has the full length, so it is an
    upper limit."""
    memory = training_memory(Qwen3Config(), tokens=128 + tokens)
    estimate = (memory.fixed + rollouts * memory.backward) / 1e9
    assert published < estimate < 1.25 * published


def test_the_description_names_every_part():
    text = training_memory(Qwen3Config.tiny(dtype=torch.float32), tokens=32, sampled=4, copies=1).describe()
    for part in ("weights", "gradients", "AdamW", "frozen copies", "sampling", "backward pass", "GB"):
        assert part in text
