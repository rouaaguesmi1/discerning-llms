"""The architecture, checked with a tiny random model (appendix C)."""
import math

import pytest
import torch

from discerning_llms.models.qwen3_reference import (
    GroupedQueryAttention, Qwen3Config, Qwen3Model, RMSNorm, apply_rope, rope_tables)
from discerning_llms.toy import tiny_model


def test_rmsnorm_gives_unit_root_mean_square():
    x = torch.randn(3, 5, 16) * 40 + 7
    y = RMSNorm(16)(x)
    assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(3, 5), atol=1e-3)
    assert not torch.allclose(y.mean(-1), torch.zeros(3, 5), atol=1e-2), "the mean is not removed"


def test_rope_keeps_length_and_leaves_position_zero_alone():
    cos, sin = rope_tables(16, 1e6, 50)
    x = torch.randn(2, 4, 50, 16)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    assert torch.allclose(y[:, :, 0], x[:, :, 0]) and not torch.allclose(y[:, :, 9], x[:, :, 9])


def test_rope_depends_on_the_distance_only():
    cos, sin = rope_tables(16, 1e4, 200)
    q, k = torch.randn(16), torch.randn(16)

    def score(i, j):
        return (apply_rope(q[None, None, None], cos[i:i + 1], sin[i:i + 1])
                * apply_rope(k[None, None, None], cos[j:j + 1], sin[j:j + 1])).sum()
    assert math.isclose(score(12, 5), score(107, 100), abs_tol=1e-4)
    assert not math.isclose(score(12, 5), score(12, 9), abs_tol=1e-2)


def test_future_tokens_have_no_influence():
    model = tiny_model(seed=3)
    ids = torch.randint(0, 60, (1, 12))
    changed = ids.clone()
    changed[0, 8:] = torch.randint(0, 60, (4,))
    with torch.inference_mode():
        assert torch.allclose(model(ids)[0, :8], model(changed)[0, :8], atol=1e-6)


def test_grouped_heads_equal_copied_keys():
    """Sharing keys inside a group must equal the textbook version, which copies them for every head."""
    cfg = Qwen3Config.tiny()
    torch.manual_seed(0)
    layer, x = GroupedQueryAttention(cfg), torch.randn(2, 6, cfg.emb_dim)
    cos, sin = (t[:6] for t in rope_tables(cfg.head_dim, cfg.rope_base, 6))
    hidden = torch.ones(6, 6, dtype=torch.bool).triu(1)[None, None]
    q = apply_rope(layer.q_norm(layer.W_query(x).view(2, 6, 4, 8).transpose(1, 2)), cos, sin)
    k = apply_rope(layer.k_norm(layer.W_key(x).view(2, 6, 2, 8).transpose(1, 2)), cos, sin).repeat_interleave(2, dim=1)
    v = layer.W_value(x).view(2, 6, 2, 8).transpose(1, 2).repeat_interleave(2, dim=1)
    weights = ((q @ k.transpose(2, 3)).masked_fill(hidden, -torch.inf) / 8 ** 0.5).softmax(-1)
    expected = layer.out_proj((weights @ v).transpose(1, 2).reshape(2, 6, -1))
    assert torch.allclose(layer(x, cos, sin, hidden, None, 0), expected, atol=1e-6)


def test_parameter_count_of_the_books_model():
    assert Qwen3Config().parameters == 751_632_384
    model = tiny_model()
    assert model.cfg.parameters == sum(p.numel() for p in model.parameters())
    assert not any("bias" in name for name, _ in model.named_parameters())


def test_shapes_and_last_only():
    model = tiny_model(vocab_size=33)
    with torch.inference_mode():
        full = model(torch.zeros(2, 5, dtype=torch.long))
        last = model(torch.zeros(2, 5, dtype=torch.long), last_only=True)
    assert full.shape == (2, 5, 33) and last.shape == (2, 1, 33)
    assert torch.allclose(last, full[:, -1:], atol=1e-6)          # some processors round one row and five rows differently


def test_impossible_configurations_are_refused():
    with pytest.raises(ValueError, match="multiple"):
        Qwen3Config.tiny(n_heads=4, n_kv_groups=3)
    with pytest.raises(ValueError, match="even"):
        Qwen3Config.tiny(head_dim=7)


def test_low_precision_keeps_norms_in_32_bits():
    model = Qwen3Model(Qwen3Config.tiny(dtype=torch.bfloat16))
    kinds = {name.rsplit(".", 1)[-1]: p.dtype for name, p in model.named_parameters()}
    assert kinds == {"weight": torch.bfloat16, "scale": torch.float32}


def test_upstream_model_gives_the_same_scores():
    """Runs only where the book's package is installed (see the header of qwen3_reference.py)."""
    theirs = pytest.importorskip("reasoning_from_scratch.qwen3", reason="the book's package is optional: "
                                 "pip install git+https://github.com/rasbt/reasoning-from-scratch@v1.0")
    cfg = Qwen3Config.tiny()
    model = theirs.Qwen3Model({**{k: getattr(cfg, k) for k in (
        "vocab_size", "context_length", "emb_dim", "n_heads", "n_layers", "hidden_dim", "head_dim", "n_kv_groups",
        "rope_base", "dtype")}, "qk_norm": True}).eval()
    ours = Qwen3Model(cfg).eval()
    ours.load_state_dict(model.state_dict())
    ids = torch.randint(0, 64, (2, 20))
    with torch.inference_mode():
        assert torch.allclose(ours(ids), model(ids), atol=1e-6)
