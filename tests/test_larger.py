"""The same code runs every dense Qwen3 size. Checked with the real names and shapes, and with a tiny model in the real format."""
import copy
import json
from pathlib import Path

import pytest
import torch

from discerning_llms.models.larger import (ONE_MATRIX, SIZES, load_official, official_name, our_name, read_config, read_header,
                                             read_safetensors, save_official, weights_size)
from discerning_llms.models.loading import set_precision
from discerning_llms.models.qwen3_reference import Qwen3Config, Qwen3Model
from discerning_llms.toy import tiny_model

OFFICIAL = json.loads((Path(__file__).parent / "fixtures" / "qwen3-official-shapes.json").read_text(encoding="utf-8"))["models"]


@pytest.mark.parametrize("name", OFFICIAL)
def test_every_official_tensor_has_its_place(name):
    size, model = name.split("-")[1], OFFICIAL[name]
    with torch.device("meta"):
        ours = {key: list(tensor.shape) for key, tensor in Qwen3Model(SIZES[size]).state_dict().items()}
    theirs = {our_name(key.replace("*", str(layer))): shape for key, shape in model["tensors"].items()
              for layer in (range(model["layers"]) if "*" in key else [0])}
    missing = ours.keys() - theirs.keys()
    assert missing <= {"out_head.weight"} and (not missing or size in ONE_MATRIX)
    assert theirs == {key: shape for key, shape in ours.items() if key not in missing}


def test_sizes_of_the_weights():
    assert {size: weights_size(size) // 2 for size in ("0.6B", "4B", "8B", "32B")} == {
        "0.6B": 596_049_920, "4B": OFFICIAL["Qwen3-4B"]["parameters"], "8B": OFFICIAL["Qwen3-8B"]["parameters"], "32B": OFFICIAL["Qwen3-32B"]["parameters"]}


@pytest.fixture
def folder(tmp_path):
    """A tiny model saved like an official one: two weight files, and no output matrix because it equals the input matrix."""
    model = tiny_model(seed=3)
    model.out_head.weight = model.tok_emb.weight
    save_official(set_precision(copy.deepcopy(model), torch.bfloat16), tmp_path, files=2)
    from tokenizers import AddedToken, Tokenizer, models
    tokenizer = Tokenizer(models.WordLevel({"a": 0}, unk_token="a"))
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in ("<|endoftext|>", "<|im_end|>")])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return tmp_path, model


def test_a_folder_in_the_official_format_gives_the_same_model(folder):
    path, original = folder
    model, tokenizer, _ = load_official(path, device="cpu", dtype=torch.float32)
    ids = torch.randint(0, original.cfg.vocab_size, (2, 9))
    rounded = tiny_model(seed=3)
    rounded.load_state_dict({name: tensor.to(torch.bfloat16).float() for name, tensor in original.state_dict().items()})
    torch.testing.assert_close(model(ids), rounded(ids))
    assert model.out_head.weight is model.tok_emb.weight
    assert tokenizer.stop_token == "<|endoftext|>" and load_official(path, "reasoning", device="cpu")[1].stop_token == "<|im_end|>"


def test_configuration_is_read_from_the_folder(folder):
    assert read_config(folder[0]) == Qwen3Config.tiny(folder[1].cfg.vocab_size, dtype=torch.bfloat16)


def test_other_architectures_are_refused(folder):
    path = folder[0] / "config.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"qwen3"', '"qwen3_moe"'), encoding="utf-8")
    with pytest.raises(ValueError, match="qwen3_moe"):
        load_official(folder[0], device="cpu")
    with pytest.raises(KeyError, match="not a dense Qwen3"):
        our_name("model.layers.0.mlp.experts.0.gate_proj.weight")


def test_an_interrupted_download_is_noticed(folder):
    path = folder[0] / "model-00002-of-00002.safetensors"
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="incomplete"):
        read_safetensors(path)


def test_names_lead_there_and_back():
    names = list(tiny_model().state_dict())
    assert [our_name(official_name(name)) for name in names] == names
    assert official_name("trf_blocks.1.att.q_norm.scale") == "model.layers.1.self_attn.q_norm.weight"


def test_a_trained_model_keeps_both_matrices(tmp_path):
    model = tiny_model(seed=3)                                # training changes the two copies separately
    save_official(model, tmp_path)
    header, begin = read_header(tmp_path / "model.safetensors")
    assert "lm_head.weight" in header and begin % 8 == 0
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))["tie_word_embeddings"] is False
    saved = {our_name(name): tensor for name, tensor in read_safetensors(tmp_path / "model.safetensors").items()}
    assert all(torch.equal(saved[name], tensor) for name, tensor in model.state_dict().items())
    assert read_config(tmp_path) == model.cfg


def test_a_model_in_32_bits_can_be_loaded_in_16(tmp_path, folder):
    save_official(tiny_model(seed=3), tmp_path / "exact")
    (tmp_path / "exact" / "tokenizer.json").write_bytes((folder[0] / "tokenizer.json").read_bytes())
    for dtype in (torch.float32, torch.bfloat16):
        model, _, _ = load_official(tmp_path / "exact", device="cpu", dtype=dtype)
        assert model.trf_blocks[0].ff.fc1.weight.dtype == dtype and model.cfg.dtype == dtype
        assert torch.isfinite(model(torch.tensor([[1, 2, 3]]))).all()


@pytest.mark.parametrize("shared", [True, False])
def test_the_transformers_library_calculates_the_same(tmp_path, shared):
    """An independent implementation reads our files and gets the same numbers, so format and architecture both fit.

    Checked with transformers 5.27.1. The project does not need this package.
    """
    try:
        from transformers import AutoModelForCausalLM, Qwen3ForCausalLM  # noqa: F401
    except Exception as error:                                # missing, or in conflict with another installed package
        pytest.skip(f"needs the optional package transformers in a version that fits the others ({type(error).__name__})")
    model = tiny_model(seed=3)
    if shared:
        model.out_head.weight = model.tok_emb.weight
    theirs = AutoModelForCausalLM.from_pretrained(save_official(model, tmp_path), dtype=torch.float32).eval()
    ids = torch.randint(0, model.cfg.vocab_size, (2, 23))
    with torch.inference_mode():
        torch.testing.assert_close(model(ids), theirs(ids).logits, atol=1e-5, rtol=1e-5)
